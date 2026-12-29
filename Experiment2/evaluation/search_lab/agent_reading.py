"""Offline Chat replay against the public corpus. No stored session or remote requests."""

import json
import shlex
from contextlib import closing
from types import SimpleNamespace

from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from paper import grounding, planner
from paper.sdk import Library
from paper.tui_reading import reading_command


def main():
    cfg = dict(
        env=dict(model_env="fixture"),
        cloud={},
        limits=dict(requests_per_task=3, tool_calls_per_task=2),
    )
    with closing(Library("cache/v2-full")) as lib:
        session = SimpleNamespace(
            lib=lib,
            turns=[],
            compacted=False,
            visible=[],
            record=lambda *_: None,
            emit=print,
        )

        def show(snap):
            session.visible = snap["results"]

        session.show = show

        def respond(messages, info):
            prompt = json.loads(messages[0].parts[0].content)
            rows = prompt["selected_evidence"]
            assert len(set(x["title"] for x in rows)) == 2
            assert not any("path" in x for x in rows)
            refs = [
                dict(evidence_id=x["evidence_id"], page=x["page"], quote=x["text"][:40])
                for x in rows[:2]
            ]
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        info.output_tools[0].name,
                        dict(answer="Replay [1] [2]", citations=refs),
                    )
                ]
            )

        for a, b in (("1706.03762", "1810.04805"), ("2111.06377", "2010.11929")):
            command = reading_command(session, f"/compare {a} {b} 对比两篇论文", "zh")
            assert shlex.split(command)[1:3] == ["@1", "@2"]
            selected = [item["document_id"] for item in session.visible]
            for task, query, ids, items in [
                ("compare", "对比两篇论文", selected, session.visible),
                ("ask", "继续解释它们的差异", [], []),
            ]:
                result = planner.execute(
                    session, task, query, ids, cfg, FunctionModel(respond), items=items
                )
                sources = grounding.sources(lib, result["citations"])
                assert [x["document_id"] for x in sources] == selected
                print(task, a, b, [x["page"] for x in sources])


if __name__ == "__main__":
    main()
