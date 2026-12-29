from time import perf_counter
import onnxruntime as ort
from .regions import samples, overlap
from paper.regions import detect, match, locate

if __name__ == "__main__":
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 4
    s = ort.InferenceSession(
        "cache/search_lab/layout.onnx", opt, providers=["CPUExecutionProvider"]
    )
    for q, p, b in samples():
        start = perf_counter()
        raw = detect(s, p)
        k, n = q["evidence"].split(":")
        a = match(p, k, n, raw)
        print(
            q["id"],
            *(round(overlap(z, b), 3) for z in (p.rect, locate(p, k, n), a)),
            int((perf_counter() - start) * 1000),
            flush=True,
        )
