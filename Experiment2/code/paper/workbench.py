"""One loopback server per open library. A random capability scopes each browser tab."""

import json
from collections import OrderedDict
import secrets
import threading
import webbrowser
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import catalog, models
from .sdk import Library, identity
from .web import html, serve_snapshot, snapshot


def state(lib):
    rows = list(catalog.entries(lib))
    batches = [
        dict(x)
        for x in lib.db.execute("""
        SELECT batch, count(*) AS count FROM moves WHERE state='done' AND batch LIKE 'layout-%'
        GROUP BY batch ORDER BY max(rowid) DESC""")
    ]
    return dict(
        name=lib.root.parent.name,
        rows=rows,
        files=list(catalog.tree(lib.root.parent)),
        batches=batches,
        models={k: not v["missing"] for k, v in models.status().items()},
    )


class Workbench:
    def __init__(self, root):
        if root.name not in (".papyra-agent", ".paper"):
            raise ValueError("请先打开工作空间")
        self.root = root
        self.previews = OrderedDict()
        prefix = "/" + secrets.token_urlsafe(24) + "/"
        owner = self
        gate = threading.Lock()

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def valid(self):
                return self.headers.get("Host") == owner.host and self.path == prefix

            def respond(self, payload, status=200, mime="application/json"):
                body = (
                    payload
                    if isinstance(payload, bytes)
                    else json.dumps(payload).encode()
                )
                self.send_response(status)
                self.send_header("Content-Type", mime + "; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Referrer-Policy", "no-referrer")
                self.send_header("X-Frame-Options", "DENY")
                self.send_header(
                    "Content-Security-Policy",
                    "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; frame-src 'self'",
                )
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.headers.get("Host") == owner.host and self.path.startswith(
                    prefix + "view/"
                ):
                    key, sep, route = self.path[len(prefix + "view/") :].partition("/")
                    # Keep a file stable from hash verification through rendering.
                    # A concurrent apply/undo may otherwise move it in between.
                    with gate:
                        view = owner.previews.get(key)
                        if not view or not sep:
                            return self.send_error(404)
                        return serve_snapshot(self, route, *view, embedded=True)
                if not self.valid():
                    return self.send_error(404)
                self.respond(
                    Path(__file__).with_suffix(".html").read_bytes(), mime="text/html"
                )

            def do_POST(self):
                if (
                    not self.valid()
                    or self.headers.get("Origin") != "http://" + owner.host
                    or self.headers.get("Content-Type") != "application/json"
                ):
                    return self.send_error(403)
                try:
                    size = int(self.headers.get("Content-Length", "0"))
                    if not 0 < size <= 4_000_000:
                        return self.send_error(413)
                    data = json.loads(self.rfile.read(size))
                    with gate, closing(Library(root)) as lib:
                        result = owner.dispatch(lib, data)
                except (ValueError, KeyError, TypeError, RuntimeError, OSError) as exc:
                    return self.respond({"error": str(exc)}, 400)
                self.respond(result)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.host = "127.0.0.1:" + str(self.server.server_port)
        self.url = "http://" + self.host + prefix
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def dispatch(self, lib, data):
        op = data["op"]
        ids = data.get("ids", [])
        if op == "state":
            return state(lib)
        if op == "figures":
            from .figures import build

            return build(lib)
        if op == "refresh":
            return catalog.refresh(lib.root)
        if op == "label":
            return catalog.label(lib, ids, data["topic"], data.get("tags"))
        if op == "classify":
            return catalog.classify(lib, data["topics"], ids)
        if op == "plan":
            return catalog.plan(lib, ids, data["mode"])
        if op == "apply":
            return catalog.apply(lib, ids, data["mode"], data["approved"])
        if op == "undo":
            return catalog.undo(lib, data["batch"])
        if op == "preview":
            q = data["query"].strip()
            if data.get("screenshot"):
                import base64

                snap = lib.search_screenshot(
                    base64.b64decode(data["screenshot"], validate=True)
                )
            elif data.get("similar"):
                snap = lib.similar(ids[0])
            elif q:
                snap = {
                    "all": lambda query: lib.retrieve(query, "all"),
                    "auto": lib.retrieve,
                    "text": lambda query: lib.retrieve(query, "search"),
                    "vision": lib.search_images,
                    "figure": lambda query: lib.retrieve(query, "figure"),
                    "labels": lambda query: lib.search_figures(
                        query, {"mode": "labels"}
                    ),
                    "keyword": lambda query: lib.search_papers(query, mode="lexical"),
                }[data["kind"]](q)
            else:
                snap = snapshot(
                    lib, [x for x in lib.items() if not ids or identity(x) in ids]
                )
            if any(
                not catalog.inside(lib.root.parent, Path(x["path"]))
                for x in lib.items()
            ):
                raise ValueError("库中含外部文件，请使用 /preview 单独查看")
            key = secrets.token_urlsafe(16)
            self.previews[key] = html(lib, snap)
            if len(self.previews) > 6:
                self.previews.popitem(last=False)
            return "view/" + key + "/"
        raise ValueError("未知操作")

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        self.previews.clear()


def serve(root):
    with closing(Workbench(root)) as app:
        print(app.url, flush=True)
        webbrowser.open(app.url)
        try:
            app.thread.join()
        except KeyboardInterrupt:
            return
