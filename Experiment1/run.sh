#!/usr/bin/env bash
# 云端一键运行脚本
#   bash run.sh check     检查 conda 环境缺库与 GPU
#   bash run.sh install   仅安装缺失依赖（不动 torch）
#   bash run.sh           在 tmux 会话 exp1 中跑完整流程（FORCE=1 强制重抽特征）
#   bash run.sh analyze   特征已缓存时，仅重跑检测/评估/画图
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
ROOT="$PWD"

ENV_NAME="${ENV_NAME:-py312}"
GPUS="${GPUS:-2,3,4,5}"
CONFIG="${CONFIG:-code/config.yaml}"
SESSION="${SESSION:-exp1}"
HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
FORCE="${FORCE:-0}"
MODE="${1:-run}"

if [[ ",$GPUS," == *",6,"* ]]; then
  echo "[run.sh] GPU 6 已损坏，请勿包含在 GPUS=$GPUS 中" >&2
  exit 1
fi
export CUDA_DEVICE_ORDER=PCI_BUS_ID HF_ENDPOINT

source "$(conda info --base)/etc/profile.d/conda.sh"

run_check() {
  echo "[run.sh] checking env '$ENV_NAME' (GPUs $GPUS) ..."
  conda run -n "$ENV_NAME" --no-capture-output \
    python code/check_env.py --config "$CONFIG" --gpus "$GPUS"
}

run_worker() {
  conda activate "$ENV_NAME"
  mkdir -p logs cache results report
  echo "[worker] $(date '+%F %T') env=$ENV_NAME gpus=$GPUS force=$FORCE"

  mapfile -t MODELS < <(python -c "import yaml,sys; [print(m) for m in yaml.safe_load(open(sys.argv[1]))['models']]" "$CONFIG")
  IFS=, read -ra GPU_LIST <<< "$GPUS"

  # 按可用卡轮询并行抽特征，超过卡数时分批等待，避免同卡显存冲突
  n_gpus="${#GPU_LIST[@]}"
  for ((start = 0; start < ${#MODELS[@]}; start += n_gpus)); do
    pids=(); tags=()
    for ((j = 0; j < n_gpus && start + j < ${#MODELS[@]}; j++)); do
      m="${MODELS[$((start + j))]}"
      g="${GPU_LIST[$j]}"
      if [[ -f "cache/$m/meta.json" && "$FORCE" != "1" ]]; then
        echo "[worker] skip $m (cached; FORCE=1 to re-extract)"
        continue
      fi
      echo "[worker] extract $m on GPU $g -> logs/extract_$m.log"
      CUDA_VISIBLE_DEVICES="$g" python code/extract.py \
        --config "$CONFIG" --model "$m" --device cuda --cache-dir cache \
        > "logs/extract_$m.log" 2>&1 &
      pids+=("$!"); tags+=("$m")
    done
    fail=0
    for k in "${!pids[@]}"; do
      if wait "${pids[$k]}"; then
        echo "[worker] done ${tags[$k]}"
      else
        echo "[worker] FAILED ${tags[$k]}:"
        tail -n 25 "logs/extract_${tags[$k]}.log"
        fail=1
      fi
    done
    [[ "$fail" == "0" ]] || exit 1
  done

  python code/detect.py   --config "$CONFIG" --cache-dir cache --out-dir results
  python code/evaluate.py --config "$CONFIG" --cache-dir cache --out-dir results
  python code/plot.py     --config "$CONFIG" --out-dir results
  echo "[worker] $(date '+%F %T') all done -> results/"
}

case "$MODE" in
  check)
    run_check
    ;;
  install)
    specs="$(conda run -n "$ENV_NAME" python code/check_env.py --print-missing)"
    if [[ -n "$specs" ]]; then
      echo "[run.sh] installing: $specs"
      # shellcheck disable=SC2086
      conda run -n "$ENV_NAME" --no-capture-output python -m pip install $specs
    else
      echo "[run.sh] nothing to install"
    fi
    run_check
    ;;
  run)
    run_check
    if tmux has-session -t "$SESSION" 2>/dev/null; then
      echo "[run.sh] tmux session '$SESSION' already exists" >&2
      exit 1
    fi
    mkdir -p logs
    log="logs/run_$(date +%Y%m%d_%H%M%S).log"
    tmux new-session -d -s "$SESSION" -c "$ROOT" \
      "ENV_NAME=$ENV_NAME GPUS=$GPUS CONFIG=$CONFIG FORCE=$FORCE HF_ENDPOINT=$HF_ENDPOINT CUDA_DEVICE_ORDER=PCI_BUS_ID \
       bash run.sh _worker 2>&1 | tee $log; echo \"[exit code: \${PIPESTATUS[0]}]\"; exec bash"
    echo "[run.sh] started in tmux '$SESSION' (attach: tmux a -t $SESSION)"
    ;;
  _worker)
    run_worker
    ;;
  analyze)
    conda activate "$ENV_NAME"
    python code/detect.py   --config "$CONFIG" --cache-dir cache --out-dir results
    python code/evaluate.py --config "$CONFIG" --cache-dir cache --out-dir results
    python code/plot.py     --config "$CONFIG" --out-dir results
    ;;
  *)
    echo "usage: bash run.sh [check|install|run|analyze]" >&2
    exit 1
    ;;
esac
