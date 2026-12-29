from .control import checkpoint
import json
import re
from collections import defaultdict
from pathlib import Path
from time import perf_counter

from . import models
from .documents import words
from .ranking import contribution, image_query


def dense(db, docs, q, kind, vec):
    import numpy as np

    cursor = db.execute(
        "SELECT c.id,c.doc,c.vec,c.data FROM chunks c JOIN docs d ON d.id=c.doc WHERE d.kind=? AND c.vec IS NOT NULL",
        (kind,),
    )
    fallback = {}
    prose = set()
    while rows := cursor.fetchmany(1024):
        checkpoint()
        batch = [r for r in rows if r["doc"] in docs]
        if batch:
            scores = (
                np.stack([np.frombuffer(r["vec"], dtype=np.float32) for r in batch])
                @ vec
            )
            for r, s in zip(batch, scores):
                hit = (-float(s), r["doc"], r["id"])
                if kind == "text":
                    text = json.loads(r["data"])["text"]
                    # Preserve short-only documents while avoiding isolated table cells.
                    if (
                        len(text) < 120
                        and len(words(text).split()) < 40
                        or text.startswith(("PROMPT ", "<think>"))
                        or not re.search(r"[。！？!?]|[.][ ”’)]|[.]$", text)
                        or re.search(r"[A-Za-z0-9+/=]{55,}", text)
                        or sum(c.isalpha() for c in text) < len(text) * 0.65
                    ):
                        fallback[r["doc"]] = min(hit, fallback.get(r["doc"], hit))
                        continue
                    prose.add(r["doc"])
                yield hit
    for uid in fallback.keys() - prose:
        yield fallback[uid]


def year_matches(value, filters):
    if "year_min" not in filters and "year_max" not in filters:
        return True
    return str(value).isdigit() and filters.get("year_min", 0) <= int(
        value
    ) <= filters.get("year_max", 9999)


def search(db, q, kind="text", mode="hybrid", limit=10, scope="both", **filters):
    if (
        mode not in ("hybrid", "dense", "lexical")
        or not q.strip()
        or not 1 <= limit <= 1000
    ):
        raise ValueError("查询非空，模式 lexical/dense/hybrid，结果数 1–1000")
    if kind == "text" and set(filters) - {
        "author",
        "topic",
        "year",
        "year_min",
        "year_max",
        "paper_id",
        "tag",
    }:
        raise ValueError("不支持该筛选条件")
    if scope not in ("abstract", "body", "both"):
        raise ValueError("无效向量范围")
    from .terms import expansion

    extra = expansion(q) if kind == "text" else ""
    if extra:
        extra = " ".join(
            dict.fromkeys([*re.findall(r"[a-zA-Z][a-zA-Z0-9-]*", q), *extra.split()])
        )
    tag = filters.pop("tag", None)
    start = perf_counter()
    from .documents import inside

    dbfile = Path(db.execute("PRAGMA database_list").fetchone()[2])
    docs = {}
    exact = set()
    if kind == "vision":
        mode = "dense"
    for r in db.execute(
        "SELECT * FROM docs JOIN paths USING(id) WHERE kind=? ORDER BY path", (kind,)
    ):
        uid = r["id"]
        path = Path(r["path"])
        if uid in docs or not path.is_file() or path.resolve() != path:
            continue
        if dbfile.parent.name == ".papyra-agent" and not inside(
            dbfile.parent.parent, path
        ):
            continue
        info = json.loads(r["meta"])
        if kind == "text":
            tags = json.loads(r["tags"] or "[]")
            if tag and tag not in tags:
                continue
            fields = {
                "year": info["year"],
                "author": info["author"],
                "topic": r["topic"],
                "paper_id": uid,
            }
            if not year_matches(info["year"], filters) or any(
                v
                and (
                    str(v).casefold() not in str(fields[k]).casefold()
                    if k == "author"
                    else v != fields[k]
                )
                for k, v in filters.items()
                if k in fields
            ):
                continue
            if q == uid or words(q) and words(q) == words(info["title"]):
                exact.add(uid)
            info = {
                "document_id": uid,
                "tags": list(tags),
                "title": info["title"] or path.stem,
                "author": info["author"],
                "year": info["year"],
                "topic": r["topic"],
            }
        else:
            info.update(image_id=uid, source="image")
        if mode != "lexical" and r["version"] != models.version(kind):
            raise ValueError("模型版本变化，请重新建库")
        docs[uid] = dict(path=str(path), **info)
    scores = defaultdict(float)
    evidence = defaultdict(dict)
    channels = {}
    if docs and mode != "dense" and words(q):
        terms = extra.split()
        for token in re.findall(r"[\u3400-\u9fff]+|[^\u3400-\u9fff]+", q):
            if re.match(r"[\u3400-\u9fff]", token) and len(token) > 1:
                terms.extend(words(token[i : i + 2]) for i in range(len(token) - 1))
            else:
                terms.extend(words(token).split())
        expr = " OR ".join(f'"{t}"' for t in dict.fromkeys(terms[:100]))
        channels["lexical"] = [
            (s, d, i)
            for s, d, i in db.execute(
                "SELECT bm25(terms),doc,id FROM terms WHERE terms MATCH ?", (expr,)
            )
            if d in docs
        ]
    if docs and mode != "lexical":
        import numpy as np

        if kind == "vision":
            source = filters.get("image_id")
            if source:
                if source not in docs:
                    raise ValueError("图片不在当前库中")
                ref = db.execute(
                    "SELECT vec FROM chunks WHERE doc=? AND id=?",
                    (source, source + ":0"),
                ).fetchone()
                if not ref or ref[0] is None:
                    raise ValueError("图片缺少向量，请重新索引")
                vec = np.frombuffer(ref[0], dtype=np.float32)
                docs.pop(source)
            else:
                vec = image_query(q)
        else:
            encoded = models.encode([q, extra] if extra else [q], "query")
            vec = 0.45 * encoded[0] + 0.55 * encoded[1] if extra else encoded[0]
        if kind == "vision" or scope != "abstract":
            channels["body" if kind == "text" else "dense"] = list(
                dense(db, docs, q, kind, vec)
            )
        if kind == "text" and scope != "body":
            if db.execute(
                "SELECT 1 FROM sqlite_master WHERE name='summaries'"
            ).fetchone():
                channels["abstract"] = [
                    (
                        -float(np.frombuffer(v, dtype=np.float32) @ vec),
                        d,
                        d + ":summary",
                    )
                    for d, v in db.execute(
                        "SELECT doc,vec FROM summaries WHERE signature=? AND vec IS NOT NULL",
                        (models.version(kind),),
                    )
                    if d in docs
                ]
            if scope == "abstract" and not channels.get("abstract"):
                raise ValueError("缺少摘要向量，请重新执行 index_papers")
    if (
        kind == "vision"
        and not filters.get("image_id")
        and words(q)
        and filters.get("ocr", True)
    ):
        expr = " OR ".join(f'"{t}"' for t in dict.fromkeys(words(q).split()[:100]))
        ocr_hits = [
            (s, d, i)
            for s, d, i in db.execute(
                "SELECT bm25(terms),doc,id FROM terms WHERE terms MATCH ?", (expr,)
            )
            if d in docs
        ]
        if ocr_hits:
            channels["ocr"] = ocr_hits
            mode = "hybrid"
    ranks = defaultdict(dict)
    for channel, hits in channels.items():
        seen = set()
        for cost, d, i in sorted(hits):
            if d not in seen:
                if kind == "text" and len(seen) >= 30:
                    continue
                seen.add(d)
                ranks[d][channel] = len(seen)
                scores[d] += (
                    (
                        contribution(len(seen), channel, q)
                        if kind == "text"
                        else 1 / (60 + len(seen))
                    )
                    if mode == "hybrid" or len(channels) > 1
                    else -cost
                )
            if (
                i in evidence[d]
                or len(evidence[d]) < 9
                or channel == "abstract"
                or not any(channel in sources for sources in evidence[d].values())
            ):
                evidence[d].setdefault(i, []).append(channel)
    for d in exact:
        scores[d] += 0
        for key, data in db.execute(
            "SELECT id,data FROM chunks WHERE doc=? ORDER BY rowid", (d,)
        ):
            if words(docs[d]["title"]) and words(docs[d]["title"]) in words(
                json.loads(data)["text"]
            ):
                evidence[d] = {key: ["exact", *evidence[d].pop(key, [])], **evidence[d]}
                break
    results = []
    for d in sorted(scores, key=lambda d: (d not in exact, -scores[d], d))[:limit]:
        item = dict(
            channel_ranks=ranks[d], rank=len(results) + 1, score=scores[d], **docs[d]
        )
        if kind == "text":
            item.update(exact=d in exact, matches=[])
            for i, via in evidence[d].items():
                if i.endswith(":summary"):
                    meta = json.loads(
                        db.execute("SELECT meta FROM docs WHERE id=?", (d,)).fetchone()[
                            0
                        ]
                    )
                    piece = dict(
                        page=None,
                        bbox=None,
                        section="Abstract",
                        text=meta["abstract"] or meta["title"],
                        method="summary",
                    )
                else:
                    piece = json.loads(
                        db.execute(
                            "SELECT data FROM chunks WHERE id=?", (i,)
                        ).fetchone()[0]
                    )
                item["matches"].append(
                    dict(
                        evidence_id=i,
                        via=via,
                        coordinates="top-left, pt, unrotated",
                        **piece,
                    )
                )
            hits = item["matches"]
            hits.sort(
                key=lambda m: (
                    0 if "exact" in m["via"] else 2 if m["page"] is None else 1,
                    # Within a paper, preserve BM25 order for matched passages.
                    # A weak match in two lists must not displace the best phrase.
                    0 if "lexical" in m["via"] else 1,
                )
            )
            chosen = {}
            for hit in hits:
                chosen.setdefault(hit["text"], hit)
            item["matches"] = list(chosen.values())[:3]
            if "abstract" in ranks[d] and len(hits) > 3 and hits[-1]["page"] is None:
                item["matches"][2:] = [hits[-1]]
        results.append(item)
    return {
        "query": q,
        "scope": scope,
        "expanded_terms": extra,
        "mode": mode,
        "scope_documents": len(docs),
        "candidate_documents": len(scores),
        "returned_documents": len(results),
        "elapsed_ms": round((perf_counter() - start) * 1000),
        "results": results,
    }
