"""Run the real stdio scenario separately from paid endpoint exercises."""

import asyncio
import json
import sys
from pathlib import Path
from time import perf_counter
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from .run import write


async def check(cfg):
    server = StdioServerParameters(
        command=sys.executable, args=["../main.py", "--library", cfg["library"], "mcp"]
    )
    trace = []
    async with stdio_client(server) as streams, ClientSession(*streams) as client:
        await client.initialize()
        tools = {x.name for x in (await client.list_tools()).tools}
        assert not {"index_files", "organize_files", "classify_papers"} & tools

        async def call(name, **kwargs):
            start = perf_counter()
            res = await client.call_tool(name, kwargs)
            assert not res.isError, res.content
            trace.append(dict(tool=name, ms=round(1000 * (perf_counter() - start), 2)))
            return res.structuredContent or json.loads(res.content[0].text)

        total = (await call("list_files", scope="papers"))["total"]
        rows = (await call("search_papers", query="只编码可见图像块再重建"))["results"]
        item = rows[0]
        uid = item["document_id"]
        hit = item["matches"][0]
        window = await call(
            "read_paper", document_id=uid, view="window", evidence_id=hit["evidence_id"]
        )
        assert any(
            x["evidence_id"] == hit["evidence_id"] and x["page"] == hit["page"]
            for x in window["chunks"]
        )
        image = await call("view_image", document_id=uid, page=hit["page"], size=320)
        assert image["jpeg_base64"] and image["page"] == hit["page"]
        return dict(
            status="通过",
            paper_count=total,
            document_id=uid,
            page=hit["page"],
            evidence_id=hit["evidence_id"],
            trace=trace,
            requests=0,
            tokens=0,
            cost=0,
        )


def run(cfg, out):
    data = {
        task: dict(status="受阻", reason="没有启用真实端点及费用授权")
        for task in ["模糊查找", "查图解释", "双文比较", "整理审批", "恢复追问"]
    }
    data["MCP"] = asyncio.run(check(cfg))
    write(out / "agent.json", data)


if __name__ == "__main__":
    cfg = json.loads(Path("evaluation/v2.json").read_text())
    run(cfg, Path(cfg["results"]))
