"""Run via python main.py --library ... mcp. No filesystem arguments in tools."""

from typing import Any


def serve(root):
    from mcp.server.fastmcp import FastMCP

    from .sdk import Library

    server = FastMCP("papyra")

    def call(method, *args):
        lib = Library(root)
        try:
            if method == "search_papers":
                from .retrieval import tool_search

                return tool_search(lib, *args)
            return getattr(lib, method)(*args)
        finally:
            lib.close()

    def retrieve(method, query, filters, limit, *options):
        if not query.strip() or not 1 <= limit <= 30:
            raise ValueError("请输入查询及 1–30 的数量")
        if set(filters or {}) - {
            "author",
            "topic",
            "year",
            "paper_id",
            "source",
            "tag",
        }:
            raise ValueError("未知筛选项")
        result = call(method, query, filters, limit, *options)
        for row in result["results"]:
            for m in row.get("matches", []):
                m["text"] = m["text"][:400]
        return result

    @server.tool()
    def search_papers(
        query: str,
        filters: dict | None = None,
        limit: int = 10,
        mode: str = "hybrid",
        scope: str = "both",
    ) -> dict[str, Any]:
        """Search papers. Use scope automatic/all for mixed search without filters. Paper filters: year, author, topic, paper_id."""
        return retrieve("search_papers", query, filters, limit, mode, scope)

    @server.tool()
    def search_images(
        query: str,
        filters: dict | None = None,
        limit: int = 10,
        kind: str = "image",
        paper_id: str = "",
    ) -> dict[str, Any]:
        """Retrieve independent images by caption."""
        if kind in ("figure", "table"):
            opts = dict(filters or {}, source=kind)
            if paper_id:
                opts["paper_id"] = paper_id
            return retrieve("search_figures", query, opts, limit)
        return retrieve("search_images", query, filters, limit)

    @server.tool()
    def search_figures(
        query: str, filters: dict | None = None, limit: int = 10
    ) -> dict[str, Any]:
        """Retrieve captions and table or figure pages."""
        return retrieve("search_figures", query, filters, limit)

    @server.tool()
    def get_outline(document_id: str) -> list[dict[str, Any]]:
        return call("get_outline", document_id)

    @server.tool()
    def read_section(
        document_id: str, section_id: str, cursor: int = 0
    ) -> dict[str, Any]:
        return call("read_section", document_id, section_id, cursor)

    @server.tool()
    def read_page(
        document_id: str, page: int, image: bool = False, size: int = 1200
    ) -> dict[str, Any]:
        return call("read_page", document_id, page, image, size)

    @server.tool()
    def view_figure(
        figure_id: str, image: bool = False, size: int = 1200
    ) -> dict[str, Any]:
        return call("view_figure", figure_id, image, size)

    @server.tool()
    def get_evidence(evidence_id: str) -> dict[str, Any]:
        return call("get_evidence", evidence_id)

    @server.tool()
    def read_paper(
        document_id: str,
        view: str = "summary",
        section: str = "",
        page: int = 1,
        evidence_id: str = "",
        cursor: int = 0,
    ) -> dict[str, Any]:
        """Read summary, outline, section, page or window by stable ID."""
        return call("read_paper", document_id, view, section, page, evidence_id, cursor)

    @server.tool()
    def view_image(
        image_id: str = "", document_id: str = "", page: int = 1, size: int = 1000
    ) -> dict[str, Any]:
        return call("view_image", image_id, document_id, page, size)

    @server.tool()
    def list_files(
        scope: str = "all",
        filters: dict | None = None,
        group_by: str = "topic",
        cursor: int = 0,
    ) -> dict[str, Any]:
        return call("list_files", scope, filters, group_by, cursor)

    server.run(transport="stdio")
