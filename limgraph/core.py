"""lim-graph — associative layer over the memory stores of a Hermes Agent assistant.

Source of truth stays where it is: facts in the holographic fact store (memory_store.db), documents
in the qmd index (the collections of ``doc_groups``), transcripts in Hermes state.db. This module
derives a graph from them (entities, mentions, vector neighbours, sessions) plus a small table of
explicit typed links written by the agent, and answers associative queries with personalised
PageRank. Everything except ``links`` is rebuildable; nothing here writes to the source stores.
Standard library only (numpy is used when importable).
"""
from __future__ import annotations

import json
import math
import os
import re
import sqlite3
import struct
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from . import relevance
from . import docs as doclib

VERSION = "0.1.0"

RELATIONS = ("used_for", "depends_on", "part_of", "alternative_to", "caused_by", "learned_from", "same_as", "related_to")
REL_LABEL = {
    "used_for": "used for", "depends_on": "depends on", "part_of": "part of",
    "alternative_to": "alternative to", "caused_by": "caused by", "learned_from": "learned from",
    "same_as": "same as", "related_to": "related", "ent": "entity", "knn": "similar in meaning", "mention": "mention",
}
ORIGIN_LABEL = {"said": "stated by the user", "confirmed": "confirmed by the user", "inferred": "inferred by the assistant"}
KINDS = ("fact", "entity", "doc", "session")
SEEDS_SHOWN = 8      # direct hits in the output
RERANK_POOL = 20     # candidates per list the reranker scores before the cut: the floor works on the pool, then the cut
FLOOR_LABEL = {"seeds": "seeds", "graph": "graph", "qmd": "documents", "sessions": "sessions"}

DEFAULTS = {
    "embedding_url": "http://127.0.0.1:11434/v1/embeddings",
    "embedding_model": "embeddinggemma",
    "knn_top": 4, "knn_min_cos": 0.58,
    "doc_entities_top": 12, "session_entities_top": 12, "entity_doc_top": 12,
    "hub_degree": 40, "ppr_damping": 0.85, "ppr_iters": 30,
    "auto_rebuild": True, "rebuild_cooldown_sec": 300, "qmd_cli": "qmd",
    # The document channel: qmd collections in the order of priority — [collection, weight of the first hit,
    # weight of the last hit, how many hits to ask for]; short notes come before long journals.
    "doc_groups": [["notes", 0.6, 0.45, 5]],
    # The collections of the qmd channel of the measurement (limgraph.docs.candidates).
    "doc_collections": ["notes"],
    # The collection where ``note:<stem>`` expectations of the eval set live (a note is <collection>/<stem>.md).
    "note_collection": "notes",
    # Store paths. An empty value means the default of default_paths() under HERMES_HOME; a value replaces it.
    "graph_db": "", "facts_db": "", "state_db": "", "qmd_index": "", "qmd_config": "",
}
PATH_KEYS = ("graph_db", "facts_db", "state_db", "qmd_index", "qmd_config")

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS links (
  link_id    INTEGER PRIMARY KEY AUTOINCREMENT,
  src        TEXT NOT NULL, dst TEXT NOT NULL, relation TEXT NOT NULL,
  note       TEXT NOT NULL DEFAULT '', origin TEXT NOT NULL DEFAULT 'inferred',
  created_at TEXT NOT NULL DEFAULT (datetime('now','localtime')),
  UNIQUE (src, dst, relation));
CREATE TABLE IF NOT EXISTS nodes (id TEXT PRIMARY KEY, kind TEXT NOT NULL, label TEXT NOT NULL, meta TEXT NOT NULL DEFAULT '{}');
CREATE TABLE IF NOT EXISTS edges (src TEXT NOT NULL, dst TEXT NOT NULL, rel TEXT NOT NULL, w REAL NOT NULL,
  PRIMARY KEY (src, dst, rel));
CREATE INDEX IF NOT EXISTS idx_edges_dst ON edges(dst);
"""

_WORD = re.compile(r"[^\W\d_]{3,}|[A-Za-z][A-Za-z0-9_\-.]{2,}")
# Stop words of the query — English, a working default (not measured on a corpus). A stop word is not searched
# for; words are matched exactly, there is no stemming here.
_STOP = set("""hey the a an and or of to in on for with is are was were be been it its this that these
those i you he she we they my your his her our their what which who how when where why do does did have has had will would can
could should about into from by at as not no yes""".split())


def default_paths() -> dict:
    home = Path(os.environ.get("HERMES_HOME") or Path.home() / ".hermes")
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    conf = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return {
        "hermes_home": home,
        "graph_db": home / "lim-graph" / "graph.db",
        "facts_db": home / "memory_store.db",
        "state_db": home / "state.db",
        "qmd_index": cache / "qmd" / "index.sqlite",
        "qmd_config": conf / "qmd" / "index.yml",
    }


def _ro(path) -> sqlite3.Connection | None:
    try:
        c = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5)
        c.execute("pragma query_only=1")
        return c
    except sqlite3.Error:
        return None


def query_tokens(text: str) -> list[str]:
    seen, out = set(), []
    for t in _WORD.findall(text):
        t = t.strip(".-")
        low = t.lower()
        if low in _STOP or len(t) < 3 or low in seen:
            continue
        seen.add(low)
        out.append(t)
    return out[:12]


def _fts_term(t: str) -> str:
    """A search term as an FTS5 query: the term in double quotes with the inner quotes doubled, matched
    exactly — no stemming, a word matches its own spelling only."""
    return '"' + t.replace('"', '""') + '"'


def _fts_and(tokens: list[str]) -> str:
    return " AND ".join(_fts_term(t) for t in tokens[:5])


def _fts_or(tokens: list[str]) -> str:
    return " OR ".join(_fts_term(t) for t in tokens)


def _fts_expr(tokens: list[str]) -> str:
    return _fts_and(tokens) if len(tokens) >= 2 else _fts_or(tokens)


def _fts_hits(c: sqlite3.Connection, table: str, tokens: list[str], limit: int, where: str = "", join: str = "") -> list:
    """All words must match; any word only for a one-word query or when the strict query finds nothing
    and the query is at most two words (a longer query would otherwise match on generic words)."""
    fallback = [_fts_or(tokens)] if len(tokens) <= 2 else []
    for expr in ([_fts_expr(tokens)] if tokens else []) + fallback:
        try:
            rows = c.execute(f"select {where or table + '.rowid'} from {table} {join} where {table} match ? "
                             f"order by bm25({table}) limit {limit}", (expr,)).fetchall()
        except sqlite3.OperationalError:
            continue
        if rows or not fallback or expr == fallback[-1]:
            return rows
    return []


def _vec(blob):
    n = len(blob) // 4
    try:
        import numpy as np  # optional
        return np.frombuffer(blob[: n * 4], dtype="<f4").astype("float32")
    except Exception:  # noqa: BLE001
        return list(struct.unpack(f"<{n}f", blob[: n * 4]))


def _cos(a, b) -> float:
    if hasattr(a, "__array__") and hasattr(b, "__array__"):
        return float((a * b).sum()) / (float((a * a).sum()) ** 0.5 * float((b * b).sum()) ** 0.5 + 1e-9)
    return sum(x * y for x, y in zip(a, b)) / ((sum(x * x for x in a) ** 0.5) * (sum(x * x for x in b) ** 0.5) + 1e-9)


class Service:
    """One in-memory graph per process. ``_lock`` guards the swap of graph state and link writes."""

    def __init__(self, settings: dict | None = None, paths: dict | None = None):
        self.s = dict(DEFAULTS)
        self.s.update({k: v for k, v in (settings or {}).items() if v is not None})
        self.p = dict(paths) if paths else default_paths()
        for key in PATH_KEYS:          # a configured path replaces the default of default_paths()
            if self.s.get(key):
                self.p[key] = Path(str(self.s[key])).expanduser()
        self.p["graph_db"].parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._adj: dict[str, list[tuple[str, str, float]]] = {}
        self._nodes: dict[str, dict] = {}
        self._links: list[dict] = []
        self._meta: dict = {}
        self._rebuilding = False
        self._rel: relevance.RelevanceFilter | None = None
        c = sqlite3.connect(self.p["graph_db"], timeout=10)
        c.executescript(SCHEMA)
        c.commit()
        c.close()
        self._load()

    # ---------- persistence ----------
    def _load(self) -> None:
        c = sqlite3.connect(self.p["graph_db"], timeout=10)
        c.row_factory = sqlite3.Row
        try:
            self._links = [dict(r) for r in c.execute("select * from links order by link_id")]
            self._meta = {r["key"]: json.loads(r["value"]) for r in c.execute("select key, value from meta")}
            self._nodes = {r["id"]: {"kind": r["kind"], "label": r["label"], **json.loads(r["meta"])}
                           for r in c.execute("select * from nodes")}
            adj: dict[str, list] = {}
            for r in c.execute("select src, dst, rel, w from edges order by w desc"):
                adj.setdefault(r["src"], []).append((r["dst"], r["rel"], r["w"]))
            self._adj = adj
        finally:
            c.close()

    # ---------- fingerprints ----------
    def _fingerprints(self) -> list:
        out = [0, 0, 0, 0]
        f = _ro(self.p["facts_db"])
        if f:
            out[0] = f.execute("select count(*) from fact_versions where status='current'").fetchone()[0]
            f.close()
        q = _ro(self.p["qmd_index"])
        if q:
            out[1] = q.execute("select count(*) from documents where active=1").fetchone()[0]
            q.close()
        s = _ro(self.p["state_db"])
        if s:
            out[2] = s.execute("select count(*) from messages").fetchone()[0]
            out[3] = s.execute("select count(*) from sessions").fetchone()[0]
            s.close()
        return out + [len(self._links)]

    def stale(self) -> bool:
        try:
            return (self._meta.get("info") or {}).get("fingerprint") != self._fingerprints()
        except sqlite3.Error:
            return False

    # ---------- helpers ----------
    def _embed(self, text: str) -> list[float] | None:
        body = json.dumps({"model": self.s["embedding_model"], "input": text}).encode()
        try:
            req = urllib.request.Request(self.s["embedding_url"], data=body, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=6) as r:
                return json.loads(r.read())["data"][0]["embedding"]
        except (urllib.error.URLError, KeyError, IndexError, ValueError, OSError):
            return None

    @staticmethod
    def _mentions_regex(entities: dict[int, list[str]]):
        """One combined regex with named groups; longer alternatives first. Names of 4 characters or
        fewer must match a whole word (AWS, iOS); longer names match as a prefix (Docker, Postgres)."""
        alts = []
        for eid, names in entities.items():
            for n in {x.strip() for x in names if x and len(x.strip()) >= 3}:
                if len(n) <= 4:
                    pat = r"(?<![\w-])" + re.escape(n) + r"(?!\w)"
                else:
                    pat = r"(?<![\w-])" + re.escape(n)
                alts.append((pat, eid))
        if not alts:
            return None, {}
        alts.sort(key=lambda x: -len(x[0]))
        group_of, parts = {}, []
        for i, (pat, eid) in enumerate(alts):
            g = f"g{i}"
            group_of[g] = eid
            parts.append(f"(?P<{g}>{pat})")
        return re.compile("|".join(parts), re.I), group_of

    @staticmethod
    def _mentions(text: str | None, rx, group_of) -> dict[int, int]:
        counts: dict[int, int] = {}
        if not text or rx is None:
            return counts
        for m in rx.finditer(text):
            eid = group_of.get(m.lastgroup)
            if eid is not None:
                counts[eid] = counts.get(eid, 0) + 1
        return counts

    def _knn(self, vectors: dict[int, list]) -> dict[tuple[int, int], float]:
        top, mn = int(self.s["knn_top"]), float(self.s["knn_min_cos"])
        ids = list(vectors)
        sims: dict[tuple[int, int], float] = {}
        try:
            import numpy as np  # optional
            V = np.stack([vectors[i] for i in ids]).astype("float32")
            V /= (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9)
            S = V @ V.T
            for row, a in enumerate(ids):
                order = np.argsort(-S[row])
                kept = 0
                for j in order:
                    if j == row:
                        continue
                    if S[row, j] < mn or kept >= top:
                        break
                    b = ids[int(j)]
                    key = (min(a, b), max(a, b))
                    sims[key] = max(sims.get(key, 0.0), float(S[row, j]))
                    kept += 1
            return sims
        except Exception:  # noqa: BLE001 — pure python fallback
            best = {a: [] for a in ids}
            for i, a in enumerate(ids):
                for b in ids[i + 1:]:
                    c = _cos(vectors[a], vectors[b])
                    if c >= mn:
                        best[a].append((c, b))
                        best[b].append((c, a))
            for a, lst in best.items():
                for c, b in sorted(lst, reverse=True)[:top]:
                    key = (min(a, b), max(a, b))
                    sims[key] = max(sims.get(key, 0.0), c)
            return sims

    # ---------- build ----------
    def rebuild(self) -> dict:
        """Rebuild the derived graph. Builds outside the lock; swaps under it."""
        t0 = time.time()
        with self._lock:
            links = list(self._links)
            self._rebuilding = True
        try:
            nodes: dict[str, dict] = {}
            edges: dict[tuple, float] = {}

            def add_edge(a: str, b: str, rel: str, w: float) -> None:
                if a == b or w <= 0:
                    return
                for key in ((a, b, rel), (b, a, rel)):
                    edges[key] = max(edges.get(key, 0.0), w)

            fact_ids, vectors, entities = [], {}, {}
            f = _ro(self.p["facts_db"])
            if f:
                current = {r[0] for r in f.execute("select fact_id from fact_versions where status='current'")}
                for fid, content, created in f.execute("select fact_id, content, created_at from facts"):
                    if fid not in current:
                        continue  # ended or replaced: history, not something to recall as true
                    r = f.execute("select src_origin, valid_from from fact_versions where fact_id=? and status='current'", (fid,)).fetchone()
                    origin, vfrom = (r[0], r[1]) if r else (None, None)
                    nodes[f"fact:{fid}"] = {"kind": "fact", "label": content, "date": vfrom or (created or "")[:10],
                                            "origin": origin or "unknown"}
                    fact_ids.append(fid)
                for eid, name in f.execute("select entity_id, name from entities"):
                    entities[eid] = [name]
                for eid, alias in f.execute("select entity_id, alias from entity_aliases"):
                    entities.setdefault(eid, []).append(alias)
                for eid, names in entities.items():
                    nodes[f"ent:{eid}"] = {"kind": "entity", "label": names[0], "name": names[0]}
                for fid, eid in f.execute("select fact_id, entity_id from fact_entities"):
                    if f"fact:{fid}" in nodes:
                        add_edge(f"fact:{fid}", f"ent:{eid}", "ent", 1.0)
                for fid, blob in f.execute("select fact_id, vector from fact_embeddings"):
                    if f"fact:{fid}" in nodes:
                        vectors[fid] = _vec(blob)
                f.close()
            for (a, b), cos in self._knn(vectors).items():
                add_edge(f"fact:{a}", f"fact:{b}", "knn", 0.2 + 0.5 * cos)

            rx, group_of = self._mentions_regex(entities)

            doc_count = 0
            q = _ro(self.p["qmd_index"])
            if q:
                cols = [r[1] for r in q.execute("pragma table_info(content)")]
                textcol = next((c for c in ("content", "text", "doc", "body", "data") if c in cols), None)
                topn = int(self.s["doc_entities_top"])
                for coll, path, title, h in q.execute("select collection, path, title, hash from documents where active=1").fetchall():
                    nid = f"doc:{coll}/{path}"
                    nodes[nid] = {"kind": "doc", "label": title or path, "collection": coll, "path": path}
                    doc_count += 1
                    if textcol and rx is not None:
                        r = q.execute(f"select {textcol} from content where hash=?", (h,)).fetchone()
                        for eid, n in sorted(self._mentions(r[0] if r else None, rx, group_of).items(), key=lambda x: -x[1])[:topn]:
                            add_edge(nid, f"ent:{eid}", "mention", min(0.9, 0.25 + 0.12 * n))
                q.close()

            ses_count = 0
            s = _ro(self.p["state_db"])
            if s:
                topn = int(self.s["session_entities_top"])
                for sid, source, title, started in s.execute("select id, source, title, started_at from sessions").fetchall():
                    counts: dict[int, int] = {}
                    first_user = None
                    for role, content in s.execute(
                            "select role, content from messages where session_id=? and role in ('user','assistant') and content is not null", (sid,)):
                        c2 = self._mentions(content[:20000], rx, group_of)
                        if role == "user":
                            first_user = first_user or content.strip().split("\n")[0][:80]
                            for k, v in c2.items():
                                counts[k] = counts.get(k, 0) + 2 * v
                        else:
                            for k, v in c2.items():
                                counts[k] = counts.get(k, 0) + v
                    nodes[f"ses:{sid}"] = {"kind": "session", "label": (title or "").strip() or first_user or sid[:24],
                                           "source": source,
                                           "date": time.strftime("%Y-%m-%d", time.localtime(started)) if started else ""}
                    ses_count += 1
                    for eid, n in sorted(counts.items(), key=lambda x: -x[1])[:topn]:
                        add_edge(f"ses:{sid}", f"ent:{eid}", "mention", min(0.9, 0.25 + 0.12 * n))
                s.close()

            # hub-side cap: an entity keeps only its strongest documents and sessions, otherwise
            # every long journal that mentions a frequent entity once becomes a neighbour of everything
            per_kind = int(self.s["entity_doc_top"])
            by_key: dict[tuple, list] = {}
            for (a, b, rel), w in edges.items():
                if rel != "mention":
                    continue
                ent, other, fwd = (a, b, True) if a.startswith("ent:") else (b, a, False)
                by_key.setdefault((ent, "doc" if other.startswith("doc:") else "ses"), []).append((w, other, fwd))
            for (ent, _kind), lst in by_key.items():
                if len(lst) <= per_kind:
                    continue
                keep = {o for _, o, _ in sorted(lst, reverse=True)[:per_kind]}
                for w, other, fwd in lst:
                    if other not in keep:
                        edges.pop((ent, other, "mention") if fwd else (other, ent, "mention"), None)

            dangling = 0
            for l in links:
                if l["src"] in nodes and l["dst"] in nodes:
                    add_edge(l["src"], l["dst"], l["relation"], 1.0)
                else:
                    dangling += 1

            degree: dict[str, int] = {}
            for a, b, _ in edges:
                degree[a] = degree.get(a, 0) + 1
                degree[b] = degree.get(b, 0) + 1
            hub = float(self.s["hub_degree"])
            scale = {n: (hub / d) ** 1.5 for n, d in degree.items() if d > hub}
            adj: dict[str, list] = {}
            for (a, b, rel), w in edges.items():
                adj.setdefault(a, []).append((b, rel, w * scale.get(a, 1.0) * scale.get(b, 1.0)))

            info = {"built_at": time.strftime("%Y-%m-%d %H:%M:%S"), "facts": len(fact_ids), "entities": len(entities),
                    "docs": doc_count, "sessions": ses_count, "edges": len(edges) // 2, "links": len(links),
                    "dangling_links": dangling, "hubs": len(scale), "build_seconds": round(time.time() - t0, 1),
                    "version": VERSION}
            with self._lock:
                info["fingerprint"] = self._fingerprints()
                c = sqlite3.connect(self.p["graph_db"], timeout=10)
                try:
                    c.execute("begin")
                    c.execute("delete from nodes")
                    c.execute("delete from edges")
                    c.executemany("insert or replace into nodes values (?,?,?,?)",
                                  [(nid, n["kind"], n["label"],
                                    json.dumps({k: v for k, v in n.items() if k not in ("kind", "label")}, ensure_ascii=False))
                                   for nid, n in nodes.items()])
                    c.executemany("insert or replace into edges values (?,?,?,?)", [(a, b, rel, w) for (a, b, rel), w in edges.items()])
                    c.execute("insert or replace into meta values ('info', ?)", (json.dumps(info, ensure_ascii=False),))
                    c.commit()
                except sqlite3.Error:
                    c.rollback()
                    raise
                finally:
                    c.close()
                self._nodes, self._adj, self._meta = nodes, adj, {"info": info}
            return info
        finally:
            with self._lock:
                self._rebuilding = False

    def ensure_fresh(self) -> bool:
        """True when the graph was rebuilt before answering; False when it was fresh or a rebuild runs in background."""
        with self._lock:
            if self._nodes and not self.stale():
                return False
            first = not self._nodes
        if first or not self.s.get("auto_rebuild", True):
            self.rebuild()
            self._last_rebuild_at = time.time()
            return True
        # a live session changes its message count every turn: do not start an 18-second rebuild on every call
        due = time.time() - getattr(self, "_last_rebuild_at", 0.0) >= float(self.s.get("rebuild_cooldown_sec", 300))
        if not self._rebuilding and due:
            self._last_rebuild_at = time.time()
            threading.Thread(target=self.rebuild, daemon=True, name="lim-graph-rebuild").start()
        return False

    # ---------- query ----------
    _weights = {"facts_fts": (1.0, 0.8), "messages_fts": (0.5, 0.4)}

    def _lexical(self, c: sqlite3.Connection, table: str, id_of, tokens: list[str], limit: int, put, join: str = "", where: str = ""):
        """Seeds from words: all words together weigh 0.8-1.0 by rank; a hit on one word alone 0.3-0.45,
        so that a long question still reaches the facts that share its key word without generic matches leading."""
        if not tokens:
            return 0, 0
        strict = _fts_hits(c, table, tokens, limit, where=where, join=join)
        hi, lo = self._weights[table]
        for rank, row in enumerate(strict):
            put(id_of(row), hi - (hi - lo) * rank / max(limit, 1))
        seen = {id_of(r) for r in strict}
        loose = 0
        for tok in tokens[:6]:
            try:
                rows = c.execute(f"select {where or table + '.rowid'} from {table} {join} where {table} match ? "
                                 f"order by bm25({table}) limit {max(3, limit // 2)}", (_fts_term(tok),)).fetchall()
            except sqlite3.OperationalError:
                continue
            for rank, row in enumerate(rows):
                nid = id_of(row)
                if nid in seen:
                    continue
                seen.add(nid)
                loose += 1
                put(nid, lo - lo * 0.35 * rank / max(limit, 1))
        return len(strict), loose

    def _seeds(self, query: str) -> tuple[dict[str, float], list[str]]:
        seeds: dict[str, float] = {}
        notes: list[str] = []
        tokens = query_tokens(query)
        words = {t.lower() for t in tokens}

        def put(nid: str, w: float) -> None:
            if nid in self._nodes:
                seeds[nid] = max(seeds.get(nid, 0.0), w)

        f = _ro(self.p["facts_db"])
        if f:
            n_strict, n_loose = self._lexical(f, "facts_fts", lambda r: f"fact:{r[0]}", tokens, 8, put)
            if n_strict or n_loose:
                notes.append(f"words: {n_strict} exact, {n_loose} on a single word")
            names_by_ent: dict[int, list[str]] = {}
            for eid, name in f.execute("select entity_id, name from entities"):
                names_by_ent[eid] = [name]
            for eid, alias in f.execute("select entity_id, alias from entity_aliases"):
                names_by_ent.setdefault(eid, []).append(alias)
            for eid, names in names_by_ent.items():
                hit = next((x for x in names if x and len(x) >= 3 and re.search(
                    r"(?<![\w-])" + re.escape(x) + (r"(?!\w)" if len(x) <= 4 else ""), query, re.I)), None)
                if hit:
                    put(f"ent:{eid}", 0.7)
            f.close()

        qv = self._embed(query)
        f = _ro(self.p["facts_db"])
        if qv is not None and f:
            best = []
            for fid, blob in f.execute("select fact_id, vector from fact_embeddings"):
                c = _cos(qv, _vec(blob))
                if c >= 0.6:
                    best.append((c, fid))
            for c, fid in sorted(best, reverse=True)[:5]:
                put(f"fact:{fid}", 3 * (c - 0.55))
            if best:
                notes.append(f"meaning: {min(len(best), 5)} facts, best {max(best)[0]:.2f}")
        elif qv is None:
            notes.append("meaning search unavailable: the embedding endpoint did not answer")
        if f:
            f.close()

        # documents: qmd BM25 per collection group (doc_groups), so that short notes are not buried under long journals
        groups = self.s.get("doc_groups") or DEFAULTS["doc_groups"]
        try:
            n_docs = 0
            for coll, hi, lo, n in groups:
                seen_c = set()
                for expr, hi_, lo_ in ((_fts_expr(tokens) if tokens else "", float(hi), float(lo)),
                                       (_fts_or(tokens) if tokens else "", float(hi) * 0.6, float(lo) * 0.6)):
                    out = subprocess.run([self.s["qmd_cli"], "search", expr, "-c", coll, "-n", str(n), "--format", "json"],
                                         capture_output=True, text=True, timeout=20).stdout
                    hits = json.loads(out or "[]")
                    rank = 0
                    for hit in hits:
                        m = re.match(r"qmd://([^/]+)/(.+)$", str(hit.get("file", "")))
                        nid = f"doc:{m.group(1)}/{m.group(2)}" if m else None
                        if not nid or nid in seen_c:
                            continue
                        seen_c.add(nid)
                        put(nid, hi_ - (hi_ - lo_) * rank / max(n, 1))
                        rank += 1
                    if hits or not expr:
                        break
                n_docs += len(seen_c)
            notes.append(f"documents: qmd by collections, {n_docs} hits" if n_docs else "documents: qmd — 0 hits")
        except (OSError, ValueError, subprocess.SubprocessError):
            notes.append("documents: qmd unavailable")

        s = _ro(self.p["state_db"])
        if s and tokens:
            try:
                n_strict, n_loose = self._lexical(s, "messages_fts", lambda r: f"ses:{r[0]}", tokens, 6, put,
                                                  join="join messages m on m.id = messages_fts.rowid and m.role <> 'tool'", where="distinct m.session_id")
                if n_strict or n_loose:
                    notes.append(f"sessions: {n_strict} exact, {n_loose} on a word")
            except sqlite3.OperationalError:
                pass
            s.close()
        self._words = words
        return seeds, notes

    def _ppr(self, seeds: dict[str, float]) -> dict[str, float]:
        damping, iters = float(self.s["ppr_damping"]), int(self.s["ppr_iters"])
        total = sum(seeds.values()) or 1.0
        tele = {n: v / total for n, v in seeds.items()}
        out_norm: dict[str, list[tuple[str, float]]] = {}
        for n in self._nodes:
            outs = self._adj.get(n)
            if outs:
                # squared weights sharpen the walk: a strong edge (entity, explicit link) carries far more
                # of a node's outflow than the many weak mention and similarity edges around it
                sq = [(d, w * w) for d, _, w in outs]
                ssum = sum(x for _, x in sq) or 1.0
                out_norm[n] = [(d, x / ssum) for d, x in sq]
        rank = {n: tele.get(n, 0.0) for n in self._nodes}
        for _ in range(iters):
            new = {n: (1 - damping) * tele.get(n, 0.0) for n in self._nodes}
            dsum = sum(rank[n] for n in self._nodes if n not in out_norm)
            if dsum:
                share = damping * dsum
                for n, t in tele.items():
                    new[n] += share * t
            for n, outs in out_norm.items():
                r = damping * rank.get(n, 0.0)
                if r <= 1e-12:
                    continue
                for d, w in outs:
                    new[d] += r * w
            rank = new
        return rank

    def _paths(self, seeds: dict[str, float], targets: list[str], max_depth: int) -> dict[str, list[tuple[str, str]]]:
        parent: dict[str, tuple[str, str]] = {n: ("", "") for n in seeds}
        frontier = list(seeds)
        for _ in range(max_depth):
            nxt = []
            for n in frontier:
                for d, rel, _w in self._adj.get(n, ()):
                    if d in parent:
                        continue
                    parent[d] = (n, rel)
                    nxt.append(d)
            frontier = nxt
            if not frontier:
                break
        out = {}
        for t in targets:
            if t not in parent:
                continue
            path, cur = [], t
            while cur:
                prev, rel = parent[cur]
                path.append((cur, rel))
                cur = prev
            path.reverse()
            out[t] = path
        return out

    def _doc_root(self, collection: str) -> str:
        try:
            text = self.p["qmd_config"].read_text()
        except OSError:
            return ""
        m = re.search(r"^\s{2}" + re.escape(collection) + r":\s*\n((?:\s{4}.*\n?)+)", text, re.M)
        if not m:
            return ""
        p = re.search(r"^\s{4}path:\s*(.+?)\s*$", m.group(1), re.M)
        return p.group(1).strip().strip("'\"") if p else ""

    def describe(self, nid: str) -> str:
        n = self._nodes.get(nid)
        if not n:
            return nid
        k = n["kind"]
        if k == "fact":
            return f"fact #{nid.split(':')[1]} «{n['label'][:150]}» — {n.get('date') or 'date unknown'}, {ORIGIN_LABEL.get(n.get('origin'), 'origin unknown')}"
        if k == "entity":
            return f"entity «{n['label']}» — connections: {len(self._adj.get(nid, ()))}"
        if k == "doc":
            root = self._doc_root(n.get("collection", ""))
            where = f"{root.rstrip('/')}/{n.get('path')}" if root else f"{n.get('collection')}/{n.get('path')}"
            return f"document {where} — «{n['label'][:90]}»"
        if k == "session":
            return f"session {n.get('date')} ({n.get('source')}) — «{n['label'][:90]}»"
        return nid

    def short(self, nid: str) -> str:
        n = self._nodes.get(nid)
        if not n:
            return nid
        k = n["kind"]
        if k == "fact":
            return f"fact #{nid.split(':')[1]}"
        if k == "entity":
            return f"«{n['label']}»"
        if k == "doc":
            return f"document {n.get('collection')}/{Path(n.get('path', '')).name}"
        if k == "session":
            return f"session {n.get('date')}"
        return nid

    # ---------- relevance floor ----------
    def _relevance(self) -> relevance.RelevanceFilter:
        if self._rel is None:
            self._rel = relevance.RelevanceFilter()
        return self._rel

    def _recall_texts(self, nodes: list[str]) -> dict[str, str]:
        """The document the reranker scores, as measured: a fact — its content; a document — title + the first
        600 characters of the body (limgraph.docs.texts — the same code as the measurement, and the
        text the status of the document is read from); a session — title + the first user message. Sources are
        opened read-only. When the qmd index does not open or read, the documents keep their titles and the error
        is left in ``self._texts_error`` for a note of the recall: the relevance and the status are then by the
        title alone."""
        texts = {n: (self._nodes.get(n) or {}).get("label") or n for n in nodes}
        self._texts_error = None
        doc_nodes = [n for n in nodes if (self._nodes.get(n) or {}).get("kind") == "doc"]
        if doc_nodes:
            try:
                bodies = doclib.texts({n[4:]: (self._nodes.get(n) or {}).get("label") or n for n in doc_nodes}, self.p["qmd_index"])
            except doclib.IndexUnavailable as e:
                bodies = {}
                self._texts_error = str(e)
            texts.update({n: bodies[n[4:]] for n in doc_nodes if n[4:] in bodies})
        if any((self._nodes.get(n) or {}).get("kind") == "session" for n in nodes):
            s = _ro(self.p["state_db"])
            if s:
                try:
                    for n in nodes:
                        if (self._nodes.get(n) or {}).get("kind") != "session":
                            continue
                        sid = n.split(":", 1)[1]
                        t = s.execute("select title from sessions where id=?", (sid,)).fetchone()
                        m = s.execute("select content from messages where session_id=? and role='user' and content is not null "
                                      "order by id limit 1", (sid,)).fetchone()
                        texts[n] = f"{(t[0] if t and t[0] else '').strip()}\n{(m[0] if m else '').strip()[:600]}".strip() or texts[n]
                except sqlite3.Error:
                    pass
                finally:
                    s.close()
        return texts

    def recall(self, query: str, limit: int = 8, depth: int = 3, kinds: list[str] | None = None) -> dict:
        built = self.ensure_fresh()
        with self._lock:
            if not self._nodes:
                return {"error": "the graph is empty: check the sources (memory_store.db, qmd, state.db) and call assoc_rebuild"}
            seeds, notes = self._seeds(query)
            rel = self._relevance()
            if not seeds:
                on = rel.cfg.get("enabled", True)
                return {"query": query, "seeds": [], "results": [], "sessions": [], "retired": [], "statuses": {}, "relevance": {},
                        "nothing_found": True,
                        "relevance_filter": relevance.STATUS_ON if on else relevance.STATUS_OFF, "floors": rel.floors if on else {},
                        "notes": notes + ["no seeds found: try other words or narrow the question"]}
            rank = self._ppr(seeds)
            wanted = [k for k in (kinds or ["fact", "doc", "session"]) if k in KINDS]
            prior = {"fact": 1.3, "session": 1.0, "doc": 0.8, "entity": 0.5}
            words = getattr(self, "_words", set())

            def final(n: str) -> float:
                text = self._nodes[n]["label"].lower()
                overlap = sum(1 for w in words if w in text) / len(words) if words else 0.0
                return rank.get(n, 0.0) * prior.get(self._nodes[n]["kind"], 1.0) * (1.0 + overlap)

            scored = {n: final(n) for n, a in rank.items() if n not in seeds and a > 0 and self._nodes[n]["kind"] in wanted}
            # native order of both lists before any cut: the relevance floor works on the pool, then the cut
            # takes the survivors in this order (the next survivor takes a freed place)
            seed_order = [n for n, _ in sorted(seeds.items(), key=lambda x: -x[1])]
            result_order = [n for _, n in sorted(((v, n) for n, v in scored.items()), reverse=True)]
            pools = {"seeds": seed_order[:RERANK_POOL], "results": result_order[:RERANK_POOL]}
            texts = self._recall_texts([n for pool in pools.values() for n in pool if self._nodes[n]["kind"] != "entity"])
            if self._texts_error:      # the documents fell back to their titles: said aloud, the relevance and the status are by the title alone
                notes.append(f"document texts unavailable ({self._texts_error}) — relevance and status by the title alone")
            sel = rel.apply(query, pools, lambda n: self._nodes[n]["kind"], lambda n: texts[n],
                            {"seeds": SEEDS_SHOWN, "results": limit, "sessions": limit if "session" in wanted else 0})
            top_all, ses_nodes, rel_scores = sel["results"], sel["sessions"], sel["relevance"]
            paths = self._paths(seeds, top_all + [n for n in ses_nodes if n not in seeds], max_depth=max(1, min(depth + 1, 5)))
            themes = [n for a, n in sorted(((a, n) for n, a in rank.items() if n.startswith("ent:")), reverse=True)[:6]]
            info = self._meta.get("info", {})

            # the status of a document is not its relevance (relevance.doc_status): after the floor a retired record
            # leaves the seeds and the results for its own list and never makes a «found»; a candidate stays with a mark
            def node_path(n: str):
                return (self._nodes.get(n) or {}).get("path")

            seeds_kept, retired_seeds, st_seeds = relevance.split_status(sel["seeds"], texts.get, node_path, getattr(rel, "markers", None))
            top, retired_top, st_top = relevance.split_status(top_all, texts.get, node_path, getattr(rel, "markers", None))
            statuses = {**st_seeds, **st_top}
            retired = ([{"node": n, "score": round(seeds[n], 3), "kind": "doc", "via": "seeds", "path": paths.get(n, []),
                         "relevance": rel_scores.get(n)} for n in retired_seeds]
                       + [{"node": n, "score": round(scored[n], 4), "kind": "doc", "via": "graph", "path": paths.get(n, []),
                           "relevance": rel_scores.get(n)} for n in retired_top])
            found = any(self._nodes[n]["kind"] in ("fact", "doc") for n in seeds_kept + top)
            out = {
                "query": query, "rebuilt_now": built, "notes": notes,
                "nothing_found": not found, "relevance_filter": sel["status"], "floors": sel["floors"],
                "seeds": [(round(seeds[n], 3), n) for n in seeds_kept],
                "themes": [(round(rank[n], 4), n) for n in themes],
                "results": [{"node": n, "score": round(scored[n], 4), "kind": self._nodes[n]["kind"], "path": paths.get(n, []),
                             "relevance": rel_scores.get(n), **({"status": statuses[n]} if n in statuses else {})} for n in top],
                "retired": retired, "statuses": statuses,
                "sessions": [{"node": n, "score": round(seeds[n], 4) if n in seeds else round(scored[n], 4), "kind": "session",
                              "via": "seeds" if n in seeds else "graph", "path": paths.get(n, []),
                              "relevance": rel_scores.get(n)} for n in ses_nodes],
                "relevance": {n: rel_scores[n] for n in sel["seeds"] if n in rel_scores},
                "graph": {k: info.get(k) for k in ("facts", "entities", "docs", "sessions", "edges", "links", "built_at")},
            }
            if sel.get("warning"):
                out["warning"] = sel["warning"]
            return out

    def resolve(self, ref: str) -> str | None:
        """A node reference → a node id. Besides the ids themselves (fact:12, ent:<id>, doc:<coll>/<path>, ses:<id>)
        the short forms are accepted: ``fact 12`` / ``fact#12``, ``entity:Name`` / ``ent:Name`` (by label), a path."""
        r = (ref or "").strip()
        cands = [r]
        m = re.fullmatch(r"(?i)fact\s*#?\s*(\d+)", r)
        if m:
            cands.append(f"fact:{m.group(1)}")
        m = re.fullmatch(r"(?i)(?:ent|entity)\s*:\s*(.+)", r)
        if m:
            cands += [n for n in self._nodes if n.startswith("ent:") and self._nodes[n]["label"].lower() == m.group(1).lower()]
        if r:
            low = r.lower()
            cands += [n for n in self._nodes if n.lower() == low]
            if "/" in low:
                cands += [n for n in self._nodes if n.lower().startswith(low) or n.lower().endswith("/" + low)]
        return next((c for c in cands if c in self._nodes), None)

    def neighbors(self, node: str, limit: int = 20, relation: str | None = None) -> dict:
        self.ensure_fresh()
        with self._lock:
            nid = self.resolve(node)
            if not nid:
                return {"error": f"node not found: {node}"}
            rows = sorted(((d, rel, w) for d, rel, w in self._adj.get(nid, ()) if not relation or rel == relation), key=lambda x: -x[2])
            return {"node": nid, "description": self.describe(nid), "count": len(rows),
                    "neighbors": [{"node": d, "relation": rel, "weight": round(w, 3), "description": self.describe(d)} for d, rel, w in rows[:limit]]}

    def link(self, src: str, dst: str, relation: str, note: str = "", origin: str = "inferred") -> dict:
        self.ensure_fresh()
        relation = (relation or "").strip().lower()
        if relation not in RELATIONS:
            return {"error": f"relation must be one of: {', '.join(RELATIONS)}"}
        with self._lock:
            a, b = self.resolve(src), self.resolve(dst)
            if not a:
                return {"error": f"node not found: {src}"}
            if not b:
                return {"error": f"node not found: {dst}"}
            if a == b:
                return {"error": "a node cannot be linked to itself"}
            c = sqlite3.connect(self.p["graph_db"], timeout=10)
            try:
                cur = c.execute("insert or ignore into links (src, dst, relation, note, origin) values (?,?,?,?,?)",
                                (a, b, relation, note or "", origin if origin in ("said", "confirmed", "inferred") else "inferred"))
                c.commit()
                row = c.execute("select * from links where src=? and dst=? and relation=?", (a, b, relation)).fetchone()
            finally:
                c.close()
            self._load()
            return {"ok": True, "link_id": row[0], "src": a, "dst": b, "relation": relation, "duplicate": cur.rowcount == 0,
                    "src_description": self.describe(a), "dst_description": self.describe(b)}

    def unlink(self, link_id: int | None = None, src: str = "", dst: str = "", relation: str = "") -> dict:
        with self._lock:
            c = sqlite3.connect(self.p["graph_db"], timeout=10)
            try:
                if link_id is not None:
                    cur = c.execute("delete from links where link_id=?", (int(link_id),))
                else:
                    a, b = self.resolve(src), self.resolve(dst)
                    if not a or not b or not relation:
                        return {"error": "link_id or src, dst and relation are required"}
                    cur = c.execute("delete from links where src=? and dst=? and relation=?", (a, b, relation))
                c.commit()
                removed = cur.rowcount
            finally:
                c.close()
            self._load()
            return {"ok": True, "removed": removed}

    def stats(self) -> dict:
        with self._lock:
            info = dict(self._meta.get("info", {}))
            by_kind: dict[str, int] = {}
            rels: dict[str, int] = {}
            for n in self._nodes.values():
                by_kind[n["kind"]] = by_kind.get(n["kind"], 0) + 1
            for outs in self._adj.values():
                for _, rel, _w in outs:
                    rels[rel] = rels.get(rel, 0) + 1
            hubs = sorted(((len(v), n) for n, v in self._adj.items() if n.startswith("ent:")), reverse=True)[:8]
            return {**info, "stale": self.stale(), "rebuilding": self._rebuilding, "in_memory": by_kind,
                    "directed_edge_rows": rels, "explicit_links": self._links,
                    "top_entities": [(self._nodes[n]["label"], d // 2) for d, n in hubs if n in self._nodes], "version": VERSION}


# ---------- text rendering ----------
def render_recall(r: dict, svc: Service) -> str:
    if r.get("error"):
        return f"Error: {r['error']}"
    lines = [f"Associative search: «{r['query']}»" + (" — the graph was rebuilt before the answer" if r.get("rebuilt_now") else "")]
    g = r.get("graph") or {}
    if g:
        lines.append(f"Graph: facts {g.get('facts')}, entities {g.get('entities')}, documents {g.get('docs')}, "
                     f"sessions {g.get('sessions')}; edges {g.get('edges')}, explicit links {g.get('links')}; built {g.get('built_at')}")
    status = r.get("relevance_filter")
    if status == relevance.STATUS_ON:
        floors = ", ".join(f"{FLOOR_LABEL.get(k, k)} {float(v):.2f}" for k, v in (r.get("floors") or {}).items())
        lines.append("Relevance floor (reranker): on" + (f"; floors: {floors}" if floors else ""))
    elif status == relevance.STATUS_UNAVAILABLE:
        lines.append(f"Relevance floor (reranker): UNAVAILABLE — output unfiltered. {r.get('warning') or ''}".rstrip())
    elif status == relevance.STATUS_OFF:
        lines.append("Relevance floor (reranker): off (relevance.json: enabled=false)")
    if r.get("nothing_found"):
        lines.append("\nNOTHING FOUND: " + ("no fact or document passed the relevance floor." if status == relevance.STATUS_ON
                                            else "there is no fact or document on the question."))
    rel = r.get("relevance") or {}
    statuses = r.get("statuses") or {}
    lines.append(f"\nDirect hits ({len(r['seeds'])}):")
    if not r["seeds"]:
        lines.append("  none")
    for i, (s, n) in enumerate(r["seeds"], 1):
        v = rel.get(n)
        lines.append(f"  {i}. [{s:.2f}] {svc.describe(n)}" + (f" — relevance {v:.3f}" if v is not None else "")
                     + (" — candidate, unconfirmed" if n in statuses else ""))
    lines.append(f"\nRelated through the graph ({len(r['results'])}):")
    if not r["results"]:
        lines.append("  not found")
    for i, item in enumerate(r["results"], 1):
        v = item.get("relevance")
        lines.append(f"{i}. [{item['score']:.3f}] {svc.describe(item['node'])}" + (f" — relevance {v:.3f}" if v is not None else "")
                     + (" — candidate, unconfirmed" if item["node"] in statuses else ""))
        path = item.get("path") or []
        if len(path) > 1:
            hops = [svc.short(path[0][0])]
            for node, rel_name in path[1:]:
                if node.startswith("ent:") and node in svc._nodes:
                    hops.append(f"—[{svc._nodes[node]['label']}]→")
                else:
                    hops.append(f"—{REL_LABEL.get(rel_name, rel_name)}→")
            lines.append("   path: " + " ".join(hops))
    retired = r.get("retired") or []
    if retired:
        lines.append(f"\nRetired records ({len(retired)}) — not counted as a find:")
        for i, item in enumerate(retired, 1):
            v = item.get("relevance")
            lines.append(f"{i}. {svc.describe(item['node'])}" + (f" — relevance {v:.3f}" if v is not None else ""))
    sessions = r.get("sessions") or []
    if sessions:
        lines.append(f"\nSessions ({len(sessions)}) — for reference, not counted as a find:")
        for i, item in enumerate(sessions, 1):
            v = item.get("relevance")
            lines.append(f"{i}. [{item['score']:.3f}] {svc.describe(item['node'])}" + (f" — relevance {v:.3f}" if v is not None else ""))
    if r.get("themes"):
        lines.append("\nThemes: " + ", ".join(f"{svc._nodes[n]['label']} ({s:.3f})" for s, n in r["themes"]))
    if r.get("notes"):
        lines.append("Searched: " + ", ".join(r["notes"]))
    return "\n".join(lines)
