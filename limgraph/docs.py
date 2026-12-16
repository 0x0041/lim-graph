"""Documents of the qmd index for the recall and for the measurement — one code for both (standard library only).

``texts``      what the reranker scores and where the status of a document is read from (relevance.doc_status):
               title + the first DOC_CHARS characters of the body, from the qmd index, read-only;
``candidates`` the BM25 pool of the qmd channel of the measurement: the FTS5 expression of core.py in every
               collection of ``doc_collections`` (the default), then one word at a time in the first one, in native
               order, at most POOL;
``search``     ``qmd search <expr> -c <collection> -n <n> --format json``: an error is not an empty result.
"""
from __future__ import annotations

import json
import sqlite3
import subprocess
from pathlib import Path

DOC_CHARS = 600      # the reranker reads title + this many characters of the document, as measured
POOL = 20            # BM25 candidates before the relevance floor, as measured
TEXT_COLS = ("content", "text", "doc", "body", "data")


class QmdUnavailable(Exception):
    """qmd did not answer: an error is not an empty result."""


class IndexUnavailable(Exception):
    """The qmd index did not open or does not read: nothing is dropped silently."""


def _core():
    from . import core      # lazy: core imports this module at load
    return core


def tokens(query: str) -> list[str]:
    """Search words of the query (core.query_tokens)."""
    return _core().query_tokens(query)


def expression(toks: list[str]) -> str:
    """All words together as an FTS5 query — the expression of core.py (exact terms, no stemming)."""
    return _core()._fts_expr(toks)


def term(tok: str) -> str:
    """One search term as an FTS5 query (core._fts_term)."""
    return _core()._fts_term(tok)


def path_of(hit: dict) -> str | None:
    """``qmd://<collection>/<path>`` → ``<collection>/<path>``; None for a hit without a file."""
    return str(hit.get("file", "")).replace("qmd://", "") or None


def search(cli: list, expr: str, coll: str, n: int) -> list[dict]:
    """The hits of ``qmd search`` as qmd prints them. Raises QmdUnavailable when qmd fails."""
    cmd = list(cli) + ["search", expr, "-c", coll, "-n", str(n), "--format", "json"]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as e:
        raise QmdUnavailable(f"qmd search failed ({coll}): {e}") from e
    if p.returncode != 0:
        raise QmdUnavailable(f"qmd search returned code {p.returncode} ({coll}): {(p.stderr or p.stdout).strip()[:160]}")
    try:
        data = json.loads(p.stdout or "[]")
    except ValueError:
        # qmd exits 0 even for a missing collection and prints a plain-text message
        raise QmdUnavailable(f"qmd did not return JSON ({coll}): {p.stdout.strip()[:160]}") from None
    if not isinstance(data, list) or any(not isinstance(h, dict) for h in data):
        raise QmdUnavailable(f"qmd did not return a list of hits ({coll}): {p.stdout.strip()[:160]}")
    return data


def candidates(cli: list, query: str, collections=None, pool: int = POOL) -> dict:
    """{path: title from the hit} in native order: the expression in every collection (default:
    ``doc_collections`` of core.DEFAULTS), then every word alone in the first one (qmd has no OR between terms),
    at most ``pool``. Without search words — the query as is."""
    if collections is None:
        collections = tuple(_core().DEFAULTS["doc_collections"])
    collections = tuple(collections)
    toks = tokens(query)
    hits: list[dict] = []
    for coll in collections:
        hits += search(cli, expression(toks) if toks else query, coll, pool)
    for tok in toks[:6]:
        hits += search(cli, term(tok), collections[0], 3)
    docs: dict = {}
    for h in hits:
        path = path_of(h)
        if path and path not in docs:
            docs[path] = str(h.get("title") or "")
    return dict(list(docs.items())[:pool])


def texts(docs: dict, index=None) -> dict:
    """{path: title + the first DOC_CHARS characters of the body} from the qmd index (read-only).
    ``docs``: {path: title of the hit} — a document the index does not know keeps that title.
    Raises IndexUnavailable: without the texts neither the floor nor the status can be applied."""
    index = Path(index) if index is not None else _core().default_paths()["qmd_index"]
    try:
        q = sqlite3.connect(f"file:{index}?mode=ro", uri=True, timeout=5)
    except sqlite3.Error as e:
        raise IndexUnavailable(f"the qmd index does not open ({index}): {e}") from None
    try:
        q.execute("pragma query_only=1")
        cols = [c[1] for c in q.execute("pragma table_info(content)")]
        textcol = next((c for c in TEXT_COLS if c in cols), None)
        out: dict = {}
        for path, title in docs.items():
            coll, _, name = path.partition("/")
            r = q.execute("select title, hash from documents where collection=? and path=? and active=1", (coll, name)).fetchone() \
                or q.execute("select title, hash from documents where collection=? and path=?", (coll, name)).fetchone()
            if not r:
                out[path] = title or path
                continue
            body = ""
            if textcol:
                x = q.execute(f"select {textcol} from content where hash=?", (r[1],)).fetchone()
                body = x[0] if x and isinstance(x[0], str) else ""
            out[path] = f"{r[0] or title}\n{body[:DOC_CHARS]}".strip()
        return out
    except sqlite3.Error as e:
        raise IndexUnavailable(f"the qmd index does not read: {e}") from None
    finally:
        q.close()
