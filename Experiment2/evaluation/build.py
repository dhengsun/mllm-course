import json
import sys
import time
from pathlib import Path

from paper.models import BACKENDS
from paper.store import connect, index

root = Path("cache") / sys.argv[1]
db = connect(root)
for kind, source in [
    ("text", "data/course"),
    ("vision", "data/coco128/images/train2017"),
]:
    start = time.monotonic()
    stats = index(db, Path(source).resolve(), kind, root.resolve())
    print(
        json.dumps(
            dict(
                kind=kind,
                model=BACKENDS[kind],
                seconds=time.monotonic() - start,
                **stats,
            )
        ),
        flush=True,
    )
