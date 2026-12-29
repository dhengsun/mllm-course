#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python=".venv/bin/python"
# 统一使用锁文件安装的项目环境，避免误用历史缓存中的旧版本。
if [[ ! -x "$python" ]]; then
  echo '先执行 uv sync --locked --python 3.12 --all-extras' >&2
  exit 1
fi
library="${PAPER_LIBRARY:-$PWD/cache/v2-full}"
exec "$python" ../main.py --library "$library" "$@"
