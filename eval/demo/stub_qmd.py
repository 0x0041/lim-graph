"""A stand-in of qmd for the demonstration only: python3 stub_qmd.py search|vsearch <query> -c <collection> -n <n> --format json

``search`` is a plain word search, ``vsearch`` compares bags of words (``embed``: two texts are close when they share words, never
when they share a meaning). Both read the documents of a qmd index and print the JSON of ``qmd … --format json``. The word
functions are shared with stubs.py. Imports are few on purpose: the measurement starts this file hundreds of times.
"""
from __future__ import annotations

import json
import math
import os
import re
import sqlite3
import sys
import zlib

DIM = 256
STOP = set("""a an and are as at be been before by can did do does during for from had has have he her his how i in into is it its
last many may me must my never not of often on one only or our she should so than that the their them there they this to us was we
were what when where which who why will with without you your""".split())


def stem(word: str) -> str:
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3 and not word.endswith("ss"):
            return word[:-len(suffix)]
    return word[:-1] if word.endswith("e") and len(word) > 4 else word


def words(text: str) -> list:
    return [stem(w) for w in re.findall(r"[a-z0-9]+", (text or "").lower()) if w not in STOP]


def embed(text: str) -> list:
    v = [0.0] * DIM
    for w in words(text):
        v[zlib.crc32(w.encode()) % DIM] += 1.0
    norm = math.sqrt(sum(x * x for x in v))
    return [x / norm for x in v] if norm else [1.0 / math.sqrt(DIM)] * DIM


def overlap(query: str, document: str) -> float:
    asked = set(words(query))
    return len(asked & set(words(document))) / len(asked) if asked else 0.0


# ---------- the qmd command ----------
def _meets(term: str, prefix: bool, have: list) -> bool:
    return any(w.startswith(term) for w in have) if prefix else stem(term) in map(stem, have)


def word_search(expr: str, docs: list) -> list:
    """[(score, document)]: groups joined by OR, every term of a group is required; ``term*`` is a prefix."""
    groups = []
    for part in re.split(r"\s+OR\s+", expr):
        terms = [(a or b or c, bool(b)) for a, b, c in re.findall(r'"([^"]+)"|(\w+)\*|(\w+)', part) if (a or b or c) != "AND"]
        if terms:
            groups.append([(t.lower(), p) for t, p in terms])
    out = []
    for d in docs:
        have = re.findall(r"[a-z0-9]+", (d["title"] + " " + d["body"]).lower())
        met = [g for g in groups if all(_meets(t, p, have) for t, p in g)]
        if met:
            hits = sum(sum(_meets(t, p, [w]) for w in have) for g in met for t, p in g)
            out.append((round(hits / math.sqrt(len(have)), 3), d))
    return sorted(out, key=lambda x: (-x[0], x[1]["path"]))


def vector_search(query: str, docs: list) -> list:
    q = embed(query)
    scored = [(round(sum(a * b for a, b in zip(q, embed(d["title"] + "\n" + d["body"]))), 3), d) for d in docs]
    return sorted((x for x in scored if x[0] > 0.05), key=lambda x: (-x[0], x[1]["path"]))


def main(argv: list) -> int:
    if len(argv) < 2 or argv[0] not in ("search", "vsearch"):
        print("the stub knows only: search|vsearch <query> -c <collection> [-c …] -n <n> --format json", file=sys.stderr)
        return 2
    verb, query, rest = argv[0], argv[1], argv[2:]
    colls = [rest[i + 1] for i, a in enumerate(rest[:-1]) if a == "-c"]
    n = next((int(rest[i + 1]) for i, a in enumerate(rest[:-1]) if a == "-n"), 5)
    index = os.path.join(os.environ["XDG_CACHE_HOME"], "qmd", "index.sqlite")
    con = sqlite3.connect(f"file:{index}?mode=ro", uri=True)
    try:
        docs = [{"collection": c, "path": p, "title": t or "", "hash": h, "body": b} for c, p, t, h, b in con.execute(
            "select d.collection, d.path, d.title, d.hash, x.doc from documents d join content x on x.hash = d.hash where d.active = 1")]
    finally:
        con.close()
    missing = [c for c in colls if c not in {d["collection"] for d in docs}]
    if missing:
        print("Collection not found: " + missing[0])      # plain text and code 1, as qmd answers
        return 1
    docs = [d for d in docs if not colls or d["collection"] in colls]
    found = (word_search if verb == "search" else vector_search)(query, docs)[:n]
    print(json.dumps([{"docid": "#" + d["hash"][:6], "score": score, "file": f"qmd://{d['collection']}/{d['path']}", "line": 1,
                       "title": d["title"], "snippet": "@@ -1,4 @@ (0 before, 0 after)\n" + d["body"][:300]} for score, d in found]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
