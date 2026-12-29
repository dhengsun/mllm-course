"""Explicitly approved, evidence-bound metadata. Never changes document labels."""

import json
from hashlib import sha256
from . import archive, workflows
from .documents import parse
from .sdk import identity


def provider(session):
    if session.local or session.mode == "search":
        return {}
    if session.mode == "api":
        return workflows.configuration(session.root)
    cfg = session.cfg
    env = cfg["env"]
    return dict(
        base_url=env["base_url_env"],
        text_model=env["model_env"],
        key_env=cfg.get("provider", {}).get("api_key_env", ""),
        allow_cloud=True,
        timeout=cfg["limits"]["timeout_seconds"],
    )


def annotated(session, item, question):
    cfg = provider(session)
    if not cfg:
        return dict(status="未授权外发", requests=0)
    evidence = workflows.select(session.lib, [item], "review")
    signature = [
        identity(item),
        question,
        cfg.get("base_url"),
        cfg.get("text_model"),
        evidence,
        (workflows.TEMPLATES / "review.md").read_text(),
    ]
    key = sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    journal = session.journal
    journal.execute(
        "CREATE TABLE IF NOT EXISTS generated(key TEXT PRIMARY KEY,doc TEXT,data TEXT)"
    )
    cached = journal.execute(
        "SELECT data FROM generated WHERE key=?", (key,)
    ).fetchone()
    if cached:
        return dict(json.loads(cached[0]), cached=True, requests=0, cost=0)

    def approve(plan):
        return bool(session.cfg.get("deepseek")) or session.confirm(
            json.dumps(plan, ensure_ascii=False) + " 最多一次请求，费用未知，发送？"
        )

    runtime = {}
    if session.mode == "agent" and session.cfg.get("deepseek"):
        from .provider import params

        runtime = dict(
            credential=session.cfg["env"]["api_key_env"],
            settings=params(session.cfg)["extra_body"],
        )
    result = workflows.execute(
        session.lib, "review", question, [item], approve, config=cfg, **runtime
    )
    if "answer" in result:
        result = dict(source="generated", **result)
        with journal:
            journal.execute(
                "INSERT OR IGNORE INTO generated VALUES(?,?,?)",
                (key, identity(item), json.dumps(result)),
            )
    return result


def classify(session, item, topics, strategy):
    if strategy not in ("local", "hybrid", "cloud"):
        raise ValueError("可选 local、hybrid 或 cloud")
    uid = identity(item)
    labels = archive.topics(topics)
    row = session.lib.db.execute(
        "SELECT topic,tags FROM docs WHERE id=?", (uid,)
    ).fetchone()
    if (
        session.lib.db.execute(
            "SELECT 1 FROM sqlite_master WHERE name='manual'"
        ).fetchone()
        and session.lib.db.execute(
            "SELECT 1 FROM manual WHERE doc=?", (uid,)
        ).fetchone()
    ):
        return dict(
            topic=row[0], tags=json.loads(row[1]), strategy="manual", requests=0
        )
    local = archive.classify(session.lib.db, parse(session.lib.path(uid)), labels, True)
    if (
        strategy == "local"
        or strategy == "hybrid"
        and not local["review"]
        and local["similarity"][local["topic"]] >= 0.8
    ):
        return dict(local, strategy="local", requests=0)
    response = annotated(
        session,
        item,
        "仅在 answer 中返回一个类别键名，引用支持证据。候选类别与说明 "
        + json.dumps(labels, ensure_ascii=False),
    )
    choice = response.get("answer", "").strip()
    if choice not in labels:
        return dict(
            local,
            strategy="local",
            fallback=response.get("status", "无有效类别"),
            requests=response["requests"],
        )
    return dict(strategy=strategy, topic=choice, local=local, verification=response)
