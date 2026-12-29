"""COCO object queries from source annotations, excluding all previous target images."""

from pathlib import Path
from zipfile import ZipFile
import json
from contextlib import closing
import numpy as np
from paper import models
from paper.sdk import Library
from .run import table

# COCO128 uses contiguous zero-based YOLO IDs.
NAMES = """人 自行车 汽车 摩托车 飞机 公交车 火车 卡车 船 红绿灯 消防栓 停车标志 停车计时器 长椅 鸟 猫 狗 马 羊 牛 大象 熊 斑马 长颈鹿 背包 雨伞 手提包 领带 行李箱 飞盘 双板滑雪板 单板滑雪板 球 风筝 棒球棒 棒球手套 滑板 冲浪板 网球拍 瓶子 葡萄酒杯 杯子 叉子 刀 勺子 碗 香蕉 苹果 三明治 橙子 西兰花 胡萝卜 热狗 披萨 甜甜圈 蛋糕 椅子 沙发 盆栽 床 餐桌 马桶 电视 笔记本电脑 鼠标 遥控器 键盘 手机 微波炉 烤箱 烤面包机 水槽 冰箱 书 时钟 花瓶 剪刀 泰迪熊 吹风机 牙刷""".split()


ENGLISH = "person,bicycle,car,motorcycle,airplane,bus,train,truck,boat,traffic light,fire hydrant,stop sign,parking meter,bench,bird,cat,dog,horse,sheep,cow,elephant,bear,zebra,giraffe,backpack,umbrella,handbag,tie,suitcase,frisbee,skis,snowboard,sports ball,kite,baseball bat,baseball glove,skateboard,surfboard,tennis racket,bottle,wine glass,cup,fork,knife,spoon,bowl,banana,apple,sandwich,orange,broccoli,carrot,hot dog,pizza,donut,cake,chair,couch,potted plant,bed,dining table,toilet,tv,laptop,mouse,remote,keyboard,cell phone,microwave,oven,toaster,sink,refrigerator,book,clock,vase,scissors,teddy bear,hair dryer,toothbrush".split(
    ","
)


def candidates(root):
    excluded = {
        int(i)
        for path in ["v2.tsv", "questions.tsv"]
        for r in table(Path("evaluation") / path)
        if r["id"].startswith("I")
        for i in r["target"].split(",")
    }
    with closing(Library(root)) as lib, ZipFile("data/coco.zip") as z:
        rows = {}
        for path, blob, version in lib.db.execute(
            "SELECT path,vec,version FROM paths JOIN chunks ON paths.id=chunks.doc JOIN docs ON docs.id=chunks.doc WHERE kind='vision' AND chunks.id=docs.id || ':0' ORDER BY path"
        ):
            if version != models.version("vision"):
                raise ValueError("模型与评测库不一致")
            stem = Path(path).stem
            if int(stem) in excluded:
                continue
            file = f"coco128/labels/train2017/{stem}.txt"
            if file not in z.namelist():
                continue
            cats = {
                int(line.split()[0])
                for line in z.read(file).decode().splitlines()
                if line.strip()
            }
            rows[stem] = (np.frombuffer(blob, dtype=np.float32), cats)
    return rows


def evaluate(root, variant):
    rows = candidates(root)
    labels = sorted(set.union(*(v[1] for v in rows.values())))
    names = [NAMES[i] for i in labels]
    matrix = np.stack([v[0] for v in rows.values()])
    truth = [v[1] for v in rows.values()]
    if variant == "clip":
        names = ["a photo of a " + ENGLISH[i] for i in labels]
    if variant == "prompt":
        from paper.ranking import image_query

        vectors = np.stack([image_query(name) for name in names])
    else:
        vectors = models.encode(names, "caption")
    detail = []
    for label, scores in zip(labels, vectors @ matrix.T, strict=True):
        ids = np.argsort(-scores, kind="stable")[:5]
        hits = [int(label in truth[i]) for i in ids]
        detail.append(
            dict(
                category=label,
                query=ENGLISH[label] if variant == "clip" else NAMES[label],
                split="dev" if label % 5 == 0 else "test",
                hit1=hits[0],
                hit5=max(hits),
                top=[list(rows)[i] for i in ids],
            )
        )
    return dict(variant=variant, candidates=list(rows), detail=detail)


if __name__ == "__main__":
    import sys

    variant = sys.argv[1]
    root = "cache/alternative" if variant == "clip" else "cache/v2-full"
    assert (variant == "clip") == (models.BACKENDS["vision"] == "clip")
    print(json.dumps(evaluate(root, variant), ensure_ascii=False))
