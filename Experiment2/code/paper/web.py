"""Local snapshot viewer and self-contained exports."""

import base64
import json
import re
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .documents import digest
from .sdk import identity, render


def snapshot(lib, items, query="文献库", elapsed_ms=0):
    return {
        "query": query,
        "elapsed_ms": elapsed_ms,
        "results": [dict(x, rank=x.get("rank", i)) for i, x in enumerate(items, 1)],
    }


def html(lib, snap, offline=False):
    resources = {}

    def decorate(x):
        uid = identity(x)
        path = lib.path(uid, False)
        key = str(len(resources))
        resources[key] = (path, uid, x.get("matches", []))
        pages = lib.db.execute(
            "SELECT count(*) FROM pages WHERE doc=?", (uid,)
        ).fetchone()[0]
        item = dict(x, key=key, name=path.name, folder=path.parent.name, pages=pages)
        item.pop("path", None)
        item.pop("thumbnail", None)
        if offline:
            path = lib.path(uid)
            n = x.get("page") or (x.get("matches") or [{}])[0].get("page") or 1
            item.update(
                link=path.as_uri(),
                thumb="data:image/jpeg;base64,"
                + base64.b64encode(
                    render(path, n, size=520, crop=x.get("crop"))
                ).decode(),
            )
        return item

    data = {
        "query": snap["query"],
        "elapsed_ms": snap.get("elapsed_ms", 0),
        "offline": offline,
        "results": [decorate(x) for x in snap["results"]],
        "library": [] if offline else [decorate(x) for x in lib.items()],
    }
    template = Path(__file__).with_name("preview.html").read_text()
    return template.replace(
        "__DATA__", json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    ), resources


def serve_snapshot(self, route, doc, resources, *, embedded=False):
    if not route:
        body = doc.encode()
        mime = "text/html; charset=utf-8"
    else:
        match = re.fullmatch(
            r"(file|media)/(\d+)(?:/(\d{1,5})/(320|1400)/(-?\d{1,3}))?",
            route,
        )
        if not match or match[2] not in resources:
            return self.send_error(404)
        path, uid, hits = resources[match[2]]
        if not path.is_file() or path.resolve() != path or digest(path) != uid:
            return self.send_error(410)
        if match[1] == "file" and path.suffix.lower() == ".pdf":
            body = path.read_bytes()
            mime = "application/pdf"
        else:
            i = int(match[5] or -1)
            n = int(match[3] or 1)
            bbox = (
                hits[i].get("bbox")
                if 0 <= i < len(hits) and hits[i]["page"] == n
                else None
            )
            try:
                crop = None
                if i == -2 and hits and hits[0].get("crop") and hits[0]["page"] == n:
                    from .regions import preview_box

                    crop = (
                        preview_box(path, uid, n, hits[0])
                        if match[4] == "1400"
                        else hits[0]["crop"]
                    )
                body = render(path, n, bbox, int(match[4] or 1800), crop=crop)
            except ValueError:
                return self.send_error(404)
            mime = "image/jpeg"
    self.send_response(200)
    self.send_header("Content-Type", mime)
    self.send_header("Content-Length", str(len(body)))
    self.send_header("Referrer-Policy", "no-referrer")
    self.send_header("Cache-Control", "no-store")
    self.send_header("X-Content-Type-Options", "nosniff")
    if mime.startswith("text"):
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src 'self' data:; frame-ancestors "
            + ("'self'" if embedded else "'none'"),
        )
    self.end_headers()
    try:
        self.wfile.write(body)
    except (BrokenPipeError, ConnectionResetError):
        return  # Previous page request cancelled by browser.


class Preview:
    def __init__(self, lib, snap):
        doc, resources = html(lib, snap)
        prefix = "/" + secrets.token_urlsafe(24) + "/"

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                if (
                    not self.path.startswith(prefix)
                    or self.headers.get("Host")
                    != f"127.0.0.1:{self.server.server_port}"
                ):
                    return self.send_error(404)
                route = self.path[len(prefix) :]
                serve_snapshot(self, route, doc, resources)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}" + prefix
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()


def export(lib, snap, fmt, path):
    fmt = {"md": "markdown", "bib": "bibtex"}.get(fmt, fmt)
    items = [dict(x, path=str(lib.path(identity(x)))) for x in snap["results"]]
    if fmt == "html":
        body = html(lib, dict(snap, results=items), True)[0]
    elif fmt == "json":
        body = json.dumps(
            dict(snap, results=items, returned_documents=len(items)),
            ensure_ascii=False,
            indent=2,
        )
    elif fmt == "markdown":
        from html import escape

        lines = ["# " + escape(snap["query"])]
        for x in items:
            lines.append(
                f"## {x['rank']} · " + escape(x.get("title") or Path(x["path"]).name)
            )
            lines.append(Path(x["path"]).as_uri())
            lines.extend(
                (f"> p.{m['page']}  " if m["page"] else "> 摘要  ") + escape(m["text"])
                for m in x.get("matches", [])
            )
        body = "\n\n".join(lines)
    elif fmt == "bibtex":
        lines = []
        for x in items:
            lines.append("@misc{paper" + identity(x)[:12] + "_" + str(x["rank"]) + ",")
            for k in ("title", "author", "year"):
                if x.get(k):
                    val = (
                        re.sub(r"[{}\\]", "", str(x[k]))
                        .replace("&", r"\&")
                        .replace("%", r"\%")
                    )
                    lines.append("  " + k + " = {" + val + "},")
                else:
                    lines.append("  % missing " + k)
            lines.append("}")
        body = "\n".join(lines)
    else:
        raise ValueError("格式可选 html、json、markdown、bibtex")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        f.write(body)
    return str(path)
