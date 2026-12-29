"""Verify real workspace queries, image/PDF routing, crop delivery and year filters."""

from contextlib import closing
import io
from pathlib import Path
from PIL import Image
import torch
from paper.sdk import Library
from paper.web import html, serve_snapshot
from evaluation.run import table
from evaluation.compare_v23 import evaluate


class Sink:
    def __init__(self):
        self.wfile = io.BytesIO()

    def send_response(self, code):
        assert code == 200

    def send_header(self, *args):
        pass

    def end_headers(self):
        pass

    def send_error(self, code):
        raise ValueError(code)


def main():
    torch.set_num_threads(4)
    with closing(Library("cache/v2-full")) as lib:
        for q in (
            "白色花瓶里的红白花束",
            "帮我找2021年之后的视觉自监督论文前3篇",
            "MAE 论文和架构图",
        ):
            result = lib.retrieve(q)
            print(
                q,
                result["targets"],
                result["elapsed_ms"],
                [Path(r["path"]).stem for r in result["results"][:3]],
                flush=True,
            )
            assert result["results"]
            if "2021" in q:
                assert len(result["results"]) == 3 and all(
                    int(r["year"]) > 2021 for r in result["results"]
                )
        result = lib.retrieve("MAE", "all")
        assert set(x["target"] for x in result["results"]) == {
            "search",
            "image",
            "figure",
        }
        snap = lib.search_figures(
            "The Transformer model architecture encoder decoder", {"source": "figure"}
        )
        top = snap["results"][0]
        print(top["number"], top["crop"])
        assert top["crop"]
        doc, resources = html(lib, snap)
        dims = []
        for h in [-2, 0]:
            sink = Sink()
            serve_snapshot(sink, f"media/0/{top['page']}/1400/{h}", doc, resources)
            dims.append(Image.open(io.BytesIO(sink.wfile.getvalue())).size)
        assert dims[0] != dims[1]
        print("cropped and full page", dims)
        for kind in "IF":
            rows = [
                evaluate(lib, x, "hybrid", {})
                for x in table(Path("evaluation/v2.tsv"))
                if x["split"] == "test" and x["id"].startswith(kind)
            ]
            print(
                kind,
                len(rows),
                sum(r["hit1"] for r in rows),
                sum(r["hit5"] for r in rows),
            )


if __name__ == "__main__":
    main()
