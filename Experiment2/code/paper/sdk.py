"""Read-only library API. Stable IDs, never caller-supplied file paths."""

import base64
import io
import json
import sqlite3
from pathlib import Path

import pymupdf
from PIL import Image, ImageOps

from .documents import digest, inside
from .search import search

DEFAULT = Path(__file__).resolve().parents[2] / "cache/library"


def identity(item):
    return item.get("document_id") or item["image_id"]


def render(path, page=1, bbox=None, size=1400, *, crop=None):
    size = max(128, min(int(size), 1800))
    if path.suffix.lower() == ".pdf":
        with pymupdf.open(path) as doc:
            if not 1 <= page <= len(doc):
                raise ValueError(f"页码范围 1–{len(doc)}")
            p = doc[page - 1]
            if crop:
                rect = pymupdf.Rect(crop) & p.rect
                if rect.is_empty or not rect.is_valid:
                    raise ValueError("Invalid crop")
                scale = min(4, size / max(rect.width, rect.height))
                return p.get_pixmap(
                    clip=rect, matrix=pymupdf.Matrix(scale, scale)
                ).tobytes("jpeg", jpg_quality=90)
            if bbox:
                p.add_highlight_annot(pymupdf.Rect(bbox))
            scale = size / max(p.rect.width, p.rect.height)
            return p.get_pixmap(matrix=pymupdf.Matrix(scale, scale)).tobytes(
                "jpeg", jpg_quality=86
            )
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((size, size))
        out = io.BytesIO()
        im.save(out, "JPEG", quality=86)
        return out.getvalue()


class Library:
    def __init__(self, root=DEFAULT):
        self.root = Path(root).expanduser().resolve()
        self.db = sqlite3.connect(
            (self.root / "paper.sqlite").as_uri() + "?mode=ro", uri=True
        )
        self.db.row_factory = sqlite3.Row

    def close(self):
        self.db.close()

    def path(self, uid, verify=True):
        for (name,) in self.db.execute(
            "SELECT path FROM paths WHERE id=? ORDER BY path", (uid,)
        ):
            p = Path(name)
            if self.root.name == ".papyra-agent" and not inside(self.root.parent, p):
                continue
            if p.is_file() and p.resolve() == p and (not verify or digest(p) == uid):
                return p
        raise ValueError("原件已移动、变化或不存在，请更新索引并重新搜索")

    def items(self):
        seen = set()
        for row in self.db.execute(
            "SELECT * FROM docs JOIN paths USING(id) ORDER BY path"
        ):
            p = Path(row["path"])
            uid = row["id"]
            if uid in seen or not p.is_file() or p.resolve() != p:
                continue
            if self.root.name == ".papyra-agent" and not inside(self.root.parent, p):
                continue
            seen.add(uid)
            info = json.loads(row["meta"])
            info.pop("abstract", None)
            if row["kind"] == "text":
                info.update(
                    document_id=uid,
                    title=info.get("title") or p.stem,
                    topic=row["topic"],
                    tags=list(json.loads(row["tags"] or "[]")),
                )
            else:
                info.update(image_id=uid, source="image")
            yield dict(info, path=str(p), rank=len(seen))

    def retrieve(self, query, scope="automatic", limit=10):
        from .retrieval import retrieve

        return retrieve(self, query, scope, limit)

    def search_papers(self, query, filters=None, limit=10, mode="hybrid", scope="both"):
        return search(self.db, query, "text", mode, limit, scope, **(filters or {}))

    def search_images(self, query, filters=None, limit=10):
        return search(self.db, query, "vision", limit=limit, **(filters or {}))

    def search_screenshot(self, blob: bytes, limit=10):
        """Search indexed figure and table regions using an image, never a path."""
        from .region_index import reverse

        return reverse(self, blob, limit)

    def search_figures(self, query, filters=None, limit=10):
        from .figures import find

        return find(self, query, filters or {}, limit)

    def get_evidence(self, evidence_id):
        if evidence_id.endswith(":summary"):
            uid = evidence_id.split(":")[0]
            path = self.path(uid)
            info = json.loads(
                self.db.execute("SELECT meta FROM docs WHERE id=?", (uid,)).fetchone()[
                    0
                ]
            )
            return dict(
                document_id=uid,
                version=uid,
                path=str(path),
                evidence_id=evidence_id,
                page=None,
                bbox=None,
                section="Abstract",
                method="summary",
                text=info["abstract"] or info["title"],
            )
        row = self.db.execute(
            "SELECT doc,data FROM chunks WHERE id=?", (evidence_id,)
        ).fetchone()
        if not row:
            raise ValueError("证据已失效，请重新搜索")
        path = self.path(row["doc"])
        data = json.loads(row["data"])
        if "text" not in data:
            raise ValueError("该 ID 不是文本证据")
        return dict(
            document_id=row["doc"],
            version=row["doc"],
            path=str(path),
            evidence_id=evidence_id,
            coordinates="top-left, pt, unrotated",
            **{"method": "native", **data},
        )

    def chunks(self, uid):
        for key, data in self.db.execute(
            "SELECT id,data FROM chunks WHERE doc=? ORDER BY rowid", (uid,)
        ):
            yield dict(evidence_id=key, **json.loads(data))

    def get_outline(self, document_id):
        self.path(document_id)
        sections = []
        for item in self.chunks(document_id):
            if "page" not in item:
                continue
            name = item["section"] or "Front matter"
            if not sections or sections[-1]["title"] != name:
                sections.append(
                    {
                        "section_id": str(len(sections) + 1),
                        "title": name,
                        "page": item["page"],
                        "first": item["evidence_id"],
                    }
                )
        return sections

    def read_section(self, document_id, section_id, cursor=0):
        outline = self.get_outline(document_id)
        matches = [
            i
            for i, x in enumerate(outline)
            if x["section_id"] == str(section_id)
            or str(section_id).casefold() in x["title"].casefold()
        ]
        if not matches or cursor < 0:
            raise ValueError("请先查看目录，再输入章节编号")
        n = next(
            (i for i in matches if outline[i]["section_id"] == str(section_id)),
            matches[0],
        )
        pieces = list(self.chunks(document_id))
        ids = [x["evidence_id"] for x in pieces]
        part = pieces[
            ids.index(outline[n]["first"]) : ids.index(outline[n + 1]["first"])
            if n + 1 < len(outline)
            else None
        ]
        return {
            "document_id": document_id,
            "section": outline[n],
            "chunks": part[cursor : cursor + 6],
            "next_cursor": cursor + 6 if cursor + 6 < len(part) else None,
        }

    def read_page(self, document_id, page, image=False, size=1200):
        path = self.path(document_id)
        if not self.db.execute(
            "SELECT 1 FROM pages WHERE doc=? AND page=?", (document_id, page)
        ).fetchone():
            raise ValueError("页码不存在，请按 PDF 物理页码输入")
        data = {
            "document_id": document_id,
            "page": page,
            "path": str(path),
            "chunks": [x for x in self.chunks(document_id) if x.get("page") == page],
        }
        if image:
            data["jpeg_base64"] = base64.b64encode(
                render(path, page, size=size)
            ).decode()
        return data

    def view_figure(self, figure_id, image=False, size=1200):
        from .figures import records

        uid = figure_id.split(":")[0]
        path = self.path(uid)
        for item in records(self, uid):
            if item["figure_id"] == figure_id:
                from .regions import attach

                hit = dict(item, path=str(path), matches=[{}])
                attach([hit])
                item.update(crop=hit["crop"], preview=hit["preview"])
                if image:
                    item["jpeg_base64"] = base64.b64encode(
                        render(path, item["page"], size=size, crop=item["crop"])
                    ).decode()
                return item
        raise ValueError("图表不存在")

    def similar(self, uid, limit=10):
        path = self.path(uid)
        if path.suffix.lower() != ".pdf":
            return self.search_images(
                "相似图片 · " + path.name, {"image_id": uid}, limit
            )
        meta = json.loads(
            self.db.execute("SELECT meta FROM docs WHERE id=?", (uid,)).fetchone()[0]
        )
        query = meta.get("abstract") or next(
            (x["text"] for x in self.chunks(uid) if len(x.get("text", "")) > 120), None
        )
        if not query:
            raise ValueError("没有可比较的文字")
        data = self.search_papers(query, limit=limit + 1, mode="dense")
        data["results"] = [
            dict(x, rank=i)
            for i, x in enumerate(
                [x for x in data["results"] if identity(x) != uid][:limit], 1
            )
        ]
        data.update(
            query="相似论文 · " + meta["title"], returned_documents=len(data["results"])
        )
        return data

    def read_paper(
        self, document_id, view="summary", section="", page=1, evidence_id="", cursor=0
    ):
        self.path(document_id)
        if cursor < 0:
            raise ValueError("游标必须非负")
        if view == "summary":
            return self.get_evidence(document_id + ":summary")
        if view == "outline":
            return {"sections": self.get_outline(document_id)}
        if view == "section":
            return self.read_section(document_id, section, cursor)
        if view == "page":
            result = self.read_page(document_id, page)
            rows = result["chunks"]
            return dict(
                result,
                chunks=rows[cursor : cursor + 6],
                next_cursor=cursor + 6 if cursor + 6 < len(rows) else None,
            )
        if view == "window":
            rows = list(self.chunks(document_id))
            for i, row in enumerate(rows):
                if row["evidence_id"] == evidence_id:
                    return {"chunks": rows[max(i - 1, 0) : i + 2]}
        raise ValueError("请核对 view 和证据编号")

    def view_image(self, image_id="", document_id="", page=1, size=1000):
        if ":" in image_id:
            return self.view_figure(image_id, True, size)
        if document_id:
            return self.read_page(document_id, page, True, size)
        path = self.path(image_id)
        if path.suffix.lower() == ".pdf":
            raise ValueError("论文需指定 document_id 和页码")
        return dict(
            image_id=image_id,
            jpeg_base64=base64.b64encode(render(path, size=size)).decode(),
        )

    def list_files(self, scope="all", filters=None, group_by="topic", cursor=0):
        if (
            cursor < 0
            or scope not in ("all", "papers", "images")
            or group_by not in ("path", "topic", "year", "author")
        ):
            raise ValueError("请核对范围、分组或游标")
        rows = [
            x
            for x in self.items()
            if (scope == "all" or ("document_id" in x) == (scope == "papers"))
            and all(x.get(k) == v for k, v in (filters or {}).items())
        ]
        groups = {}
        for row in rows:
            key = (
                str(Path(row["path"]).parent)
                if group_by == "path"
                else str(row.get(group_by) or "未标注")
            )
            groups[key] = groups.get(key, 0) + 1
        return dict(
            total=len(rows),
            groups=groups,
            items=rows[cursor : cursor + 20],
            next_cursor=cursor + 20 if cursor + 20 < len(rows) else None,
        )
