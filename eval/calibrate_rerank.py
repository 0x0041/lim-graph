#!/usr/bin/env python3
"""Calibration of the floors of the cloud reranker for the recall (read-only over the stores).

The cloud reranker (the block ``rerank`` of ~/.hermes/lim-graph/relevance.json) scores on another scale than the local
one, so its floors are a set apart — ``floors_cloud`` — and this script proposes them. The sets: eval/questions.tsv and
eval/negatives.tsv, loaded by eval.py (``load``: id, question, expectations, forbidden records).

Candidates are gathered exactly as the recall gathers them, by its own code: ``Service.recall`` (``_seeds`` → ``_ppr`` →
the pools seeds/results of RERANK_POOL → the texts of ``_recall_texts``, the variants [question, expanded question], the
section of a document) and the qmd channel of the measurement (``limgraph.docs.lookup``: BM25 ∪ vector candidates over the
route of the question) — both run with a collector in place of RelevanceFilter that writes down every pool the floor
would have seen and answers «off». Every pool is then scored through the class Reranker (the cloud; a fallback to the
local service is retried, then stops the run: the scales of the two rerankers are never mixed in one calibration).

The scores are saved into eval/calibration-cloud-<date>.json, a row per question:
    {id, kind: question | negative, expect, forbidden, n_tokens, route,
     assoc: {pools: {seeds, results}, kinds, sections, scores, status, variants}, qmd: {order, scores, status, variants},
     lists: {facts_seeds, facts_results, docs_seeds, docs_results, qmd, qmd_short, sessions:
             [{candidate, score, status, expected, forbidden, short_rule?}]}}}
— the texts of the memory are not written, the key never is. For every list the smallest threshold with zero false hits
on the negatives by the rule of ``false_hit`` of eval.py (a forbidden record in the top-5, or — without a forbidden list —
any fact or document there; a retired record never counts), then the proposed ``floors_cloud`` (seeds ← facts_seeds,
graph ← facts_results, qmd ← the strictest of docs_seeds / docs_results / qmd, qmd_short ← qmd_short; sessions is not
judged by the negatives and stays) and the tables «threshold → hit@5 / recall_all@5 / false» (hit@5 and recall_all@5 over
the questions without the known misses, as in eval.py; false — the negatives false in a channel, and in any channel)
into eval/calibration-cloud-<date>.md. The smallest threshold lies just above the highest negative score that must be cut;
the proposal is the next value on the grid of 0.001 (a candidate is kept at score >= floor).

Usage:
    calibrate_rerank.py [--dry-run] [--limit N] [--offset N] [--questions F] [--negatives F] [--out F.json] [--report F.md]
--dry-run gathers the candidates only: no call to the cloud, the scores are null, no report (the file is named
calibration-cloud-dry-<date>.json and the embeddings of the recall stay local). --limit N takes N rows from --offset
(questions first, then negatives); 0 — all the rest. The rows already in the JSON are not gathered again: the file grows
call by call (a gateway tool can work the same way through ``run``). When every row is scored, the analysis
runs and the report is written. A real run sends the questions and the candidates to the cloud, so it starts only with
LIM_GRAPH_CLOUD=1. Without that or without the key (OPENROUTER_API_KEY, the api_key_env of the block: os.environ, else the
environment file of Hermes) a real run does not start: «Failed», exit code 2. Exit codes: 0 — done; 2 — «Failed».
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import shlex
import sys
import threading
import time
import concurrent.futures
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from limgraph import core, relevance  # noqa: E402
from limgraph import docs as doclib  # noqa: E402

K = 5
LISTS = ("facts_seeds", "facts_results", "docs_seeds", "docs_results", "qmd", "qmd_short")
FLOOR_OF = {"facts_seeds": "seeds", "facts_results": "graph", "docs_seeds": "qmd", "docs_results": "qmd", "qmd": "qmd",
            "qmd_short": "qmd_short"}
LABEL = {"facts_seeds": "facts, seeds", "facts_results": "facts, results", "docs_seeds": "documents, seeds",
         "docs_results": "documents, results", "qmd": "qmd (lim-docs)", "qmd_short": "qmd_short (notes, a short question)"}
CHANNELS = ("assoc_seeds", "assoc_all", "qmd")
GRID = (0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0)   # the rows of the tables
ATTEMPTS = 3          # a failed cloud call (or a fallback) is retried so many times, then the run stops
MARGIN = 0.006        # the room the floor keeps above the cut: a model may score one and the same pair a little differently in two
                      # calls, and a floor right above the cut would let a negative through on the next run; when an expected
                      # record lies inside the margin, the floor is the middle between the cut and that record (``narrow_gap``)


class Fail(Exception):
    """«Failed»: the calibration stops; the message says why."""


def load_eval():
    """eval.py by explicit path, as its own replay.py is loaded: the sets, the route, the rules of a hit and of a false hit."""
    spec = importlib.util.spec_from_file_location("lim_eval_calibrate", HERE / "eval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Collector:
    """In place of RelevanceFilter inside the working recall (limgraph.core.Service.recall) and the qmd channel
    (limgraph.docs.lookup): writes down every pool the floor would have seen — the candidates in native order, their
    kind, their text, the section of a document, the variants of the question — and answers «off»: the native cut,
    nothing dropped. The calibrator scores these pools itself, through the class Reranker."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.floors: dict = {}
        self.markers = {k: list(v) for k, v in cfg["markers"].items()}
        self.synonyms = cfg["synonyms"]
        self.chunk_sections = list(cfg["chunk_sections"])
        self.sections = cfg.get("sections")
        self.own_words, self.gate = cfg.get("own_words") or [], cfg.get("gate", True)      # the gate of the recall and of lookup, as ever
        self.dry = False
        self.records: list[dict] = []

    def apply(self, query, pools, kind_of, text_of, caps, variants=None, **kw):
        nodes = [n for g in relevance.GROUPS for n in pools.get(g, ())]
        section = kw.get("section")

        def text(n):
            try:
                v = text_of(n)
            except Exception:  # noqa: BLE001 — a candidate without a text is simply not scored
                v = None
            return v if isinstance(v, str) and v.strip() else None

        self.records.append({"query": query, "variants": relevance.query_variants(query, variants), "n_tokens": kw.get("n_tokens"),
                             "seeds": list(pools.get("seeds", ())), "results": list(pools.get("results", ())),
                             "kinds": {n: kind_of(n) for n in nodes}, "texts": {n: text(n) for n in nodes},
                             "sections": {n: (section(n) if callable(section) else section) for n in nodes}})
        return {**relevance.select(pools, kind_of, None, {}, caps), "status": relevance.STATUS_OFF, "floors": {},
                "relevance": {}, "warning": None}


def service(cli: list, local_embeddings: bool, fresh: bool = True) -> core.Service:
    """The working Service, as eval.py builds it. The local pair of the embeddings — from the environment,
    LIM_EVAL_EMBEDDING_URL with LIM_EVAL_EMBEDDING_MODEL. ``local_embeddings`` — a dry run: the name of the key is emptied, so the
    cloud is not asked for embeddings either; without a local pair its candidates come from the words alone. ``fresh`` — False for a Service of a
    worker thread of the pool: it reads the graph the main Service has just made and never rebuilds it (one graph for the
    whole run, as the eval pins it)."""
    settings = {}
    url, model = (os.environ.get("LIM_EVAL_EMBEDDING_" + k) or "" for k in ("URL", "MODEL"))
    if bool(url) != bool(model):
        raise Fail("LIM_EVAL_EMBEDDING_URL and LIM_EVAL_EMBEDDING_MODEL are set together")
    if url:
        settings["embedding_url"], settings["embedding_model"] = url, model
    if local_embeddings:
        settings.update(cloud=False, api_key_env="")
    if len(cli) == 1:
        settings["qmd_cli"] = cli[0]
    svc = core.Service(settings=settings, init_db=fresh)
    if fresh:
        svc.ensure_fresh()                    # one graph for the whole run, as the eval pins it
    svc.ensure_fresh = lambda: False
    return svc


class _Crew:
    """One (Service, Collector, Reranker) per thread behind the main triple. A call of the recall keeps the state of that call
    on the Service (the expansion of the question, the last embedder and its pause, the note of a fallback) and the Collector
    writes down the pools of one call — one shared triple would mix the questions of parallel threads; the Reranker counts
    its calls and holds its own fallback, so every thread scores through its own. Every Service reads the graph the main one
    has made and stays on it; the cache of the question vectors is one dictionary for all of them: the same question meets
    one and the same vector in any thread."""

    def __init__(self, cli: list, dry_run: bool, cfg: dict, main: tuple, workers: int):
        self._local = threading.local()
        self._local.ctx = main                # the thread of the run: the triple run() has built itself
        self.cli, self.dry_run, self.cfg, self.workers = cli, dry_run, cfg, max(1, int(workers))
        self.qvec = core.QuestionVectors()    # the vectors of the questions: one cache for all the threads (see core.QuestionVectors)
        main[0]._qvec = self.qvec
        self.others: list = []                # the rerankers of the other threads: their calls and tokens are added at the end

    def get(self) -> tuple:
        ctx = getattr(self._local, "ctx", None)
        if ctx is None:
            svc = service(self.cli, self.dry_run, fresh=False)
            col = Collector(self.cfg)
            col.dry = self.dry_run
            svc._rel = col
            svc._qvec = self.qvec
            ctx = self._local.ctx = (svc, col, relevance.Reranker.from_config(self.cfg, cloud=not self.dry_run and relevance.secrets.cloud_allowed()))
            self.others.append(ctx[2])
        return ctx

    def one(self, ev, row, negative: bool) -> dict:
        svc, col, rr = self.get()
        assoc, qmd, route = gather(svc, self.cli, col, ev, row)
        return build_case(svc, row, negative, assoc, qmd, route, rr, ev, self.cfg, self.dry_run)

    def cases(self, window: list, ev):
        """(row, negative, the case) for every row of the window in its order; the Fail of the first failed row (by that
        order) ends the stream — the rows before it are built, those after it are not, as the loop did."""
        if self.workers <= 1:
            for row, negative in window:
                yield row, negative, self.one(ev, row, negative)
            return
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="lim-calibrate") as pool:
            futures = [pool.submit(self.one, ev, row, negative) for row, negative in window]
            try:
                for (row, negative), future in zip(window, futures):
                    yield row, negative, future.result()
            finally:
                for future in futures:
                    future.cancel()


def gather(svc, cli, col: Collector, ev, row) -> tuple:
    """The candidates of one question by the working code: the recall (its pools before the floor) and the qmd channel.
    Returns (the record of the recall or None when there were no seeds, the record of the qmd channel, the route)."""
    col.records.clear()
    r = svc.recall(row.q, limit=K, depth=3)
    if not isinstance(r, dict) or r.get("error"):
        raise Fail(f"{row.id}: assoc_recall returned an error: {r.get('error') if isinstance(r, dict) else repr(r)}")
    silent = [n for n in r.get("notes") or [] if "meaning search unavailable" in n or "qmd unavailable" in n]
    if getattr(col, "dry", False):                             # a dry run without a local embedder gathers by the words alone
        silent = [n for n in silent if "no embedder is configured" not in n]
    if silent:
        raise Fail(f"{row.id}: a channel did not answer: " + "; ".join(silent))
    n_after = len(col.records)
    route = ev.route_of(row.q)
    try:
        doclib.lookup(cli, row.q, sections=route[1], n=K, flt=col, vectors=True, cloud=False if getattr(col, "dry", False) else None)
    except doclib.QmdUnavailable as e:
        raise Fail(f"{row.id}: the qmd channel: {e}") from e
    return (col.records[0] if n_after else None), (col.records[-1] if len(col.records) > n_after else None), route


def score_pool(rr: relevance.Reranker, variants: list, texts: dict, label: str) -> dict:
    """The cloud scores of one pool: every variant against every text, the maximum per candidate — as
    RelevanceFilter.apply does. A fallback to the local reranker or a failure is retried, then the run stops."""
    need = [c for c, t in texts.items() if isinstance(t, str)]
    values_of = [texts[c] for c in need]
    last = None
    for attempt in range(1, ATTEMPTS + 1):
        rr.reset()
        try:
            scores: dict = {}
            for v in variants:
                values = rr.score(v, values_of)
                if len(values) != len(need) or any(
                        isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in values):
                    raise relevance.RerankUnavailable(f"scores {len(values)} of {len(need)}")
                for c, x in zip(need, values):
                    if c not in scores or x > scores[c]:
                        scores[c] = x
            if rr.used == relevance.CLOUD:
                return scores
            last = rr.note or "a fallback to the local reranker"
        except relevance.RerankUnavailable as e:
            last = str(e)
        time.sleep(2 * attempt)
    raise Fail(f"{label}: the cloud reranker did not answer in {ATTEMPTS} attempts ({last})")


def qmd_heads(paths: list) -> dict:
    """The heads of the documents of the qmd pool (the status is read from them): the index, read-only; {} when it does not read."""
    try:
        return doclib.texts(dict.fromkeys(paths, ""))
    except doclib.IndexUnavailable:
        return {}


def meets(ev, expect: list, cand: str, graph: bool) -> bool:
    """Does the candidate meet one of the expectations: a node of the graph (``_found`` with {node}) or a path of the qmd channel."""
    return any(ev._found(e, {cand} if graph else set(), [] if graph else [cand]) for e in expect)


def entry(cand, score, status, expected, forbidden, short_rule=False) -> dict:
    out = {"candidate": cand, "score": None if score is None else round(score, 6), "status": status,
           "expected": bool(expected), "forbidden": bool(forbidden)}
    if short_rule:
        out["short_rule"] = True
    return out


def build_case(svc, row, negative: bool, assoc, qmd, route, rr, ev, cfg: dict, dry: bool) -> dict:
    """One row of the JSON: the pools with the scores of the cloud and the six lists with the marks of the expectations."""
    markers, short_max = cfg["markers"], cfg["short_max_tokens"]
    notes_colls = set(note_collections(cfg.get("sections")))
    n_tokens = relevance.count_tokens(row.q)
    case = {"id": row.id, "q": row.q, "kind": "negative" if negative else "question", "type": row.qtype,
            "known_miss": ev.KNOWN_MARK in row.comment, "expect": list(row.expect), "forbidden": list(row.forbidden),
            "n_tokens": n_tokens, "route": [route[0], list(route[1])],
            "assoc": {"pools": {"seeds": [], "results": []}, "kinds": {}, "sections": {}, "scores": {}, "status": {}, "variants": []},
            "qmd": {"order": [], "scores": {}, "status": {}, "variants": []},
            "lists": {name: [] for name in LISTS + ("sessions",)}, "reranker": None}
    if assoc:
        A = case["assoc"]
        A["pools"], A["kinds"], A["variants"] = {"seeds": list(assoc["seeds"]), "results": list(assoc["results"])}, dict(assoc["kinds"]), list(assoc["variants"])
        A["sections"] = {n: s for n, s in assoc["sections"].items() if s}
        A["scores"] = {} if dry else score_pool(rr, A["variants"], assoc["texts"], row.id)
        for group in ("seeds", "results"):
            for n in assoc[group]:
                kind = assoc["kinds"].get(n)
                if kind == "entity":
                    continue                                   # never scored, passes as is
                path = (svc._nodes.get(n) or {}).get("path")
                status = relevance.doc_status(assoc["texts"].get(n), path, markers) if kind == "doc" else None
                A["status"][n] = status
                short_rule = kind == "doc" and n_tokens <= short_max and str(assoc["sections"].get(n) or "") in notes_colls
                e = entry(n, A["scores"].get(n), status, meets(ev, row.expect, n, True), meets(ev, row.forbidden, n, True), short_rule)
                case["lists"][{"fact": f"facts_{group}", "doc": f"docs_{group}", "session": "sessions"}.get(kind, "sessions")].append(e)
                if short_rule:
                    case["lists"]["qmd_short"].append(dict(e))
    if qmd:
        Q = case["qmd"]
        Q["order"], Q["variants"] = list(qmd["results"]), list(qmd["variants"])
        Q["scores"] = {} if dry else score_pool(rr, Q["variants"], qmd["texts"], row.id)
        heads = qmd_heads(Q["order"])
        for p in Q["order"]:
            status = relevance.doc_status(heads.get(p), p, markers)
            Q["status"][p] = status
            case["lists"]["qmd"].append(entry(p, Q["scores"].get(p), status, meets(ev, row.expect, p, False), meets(ev, row.forbidden, p, False)))
    case["reranker"] = None if dry else rr.used
    return case


# ---------- the analysis: the smallest thresholds, the proposed floors, the tables ----------

def false_in_list(case: dict, name: str, t: float) -> bool:
    """A negative is false in one list at the threshold ``t`` by the rule of false_hit: a forbidden record among the
    first K survivors by the score, or — without a forbidden list — any survivor at all (every list holds facts or documents)."""
    alive = [e for e in case["lists"][name] if e["status"] != "retired" and e["score"] >= t]
    cands = sorted(alive, key=lambda e: -e["score"])[:K]          # the order of the output; an equal score keeps the native order
    return any(e["forbidden"] for e in cands) if case["forbidden"] else bool(cands)


def minimal_threshold(cases: list, name: str) -> tuple:
    """The cut of one list: the highest score of the negatives that must fall below the floor for zero false hits by the
    rule of false_hit — the smallest threshold lies just above it (None — even 1.0 leaves a false hit); with the negatives
    false at the threshold 0 and those still false at 1.0. 0.0 — nothing is false even without a floor."""
    negs = [c for c in cases if c["kind"] == "negative"]
    values = sorted({e["score"] for c in negs for e in c["lists"][name] if e["status"] != "retired"})

    def zero_at(t: float) -> bool:
        return not any(false_in_list(c, name, t) for c in negs)

    at_zero = [c["id"] for c in negs if false_in_list(c, name, 0.0)]
    if zero_at(0.0):
        return 0.0, at_zero, []
    for i in range(1, len(values) + 1):      # the survivors {>= values[i]} for i < n, {== 1.0} for i == n: the first set without a false hit
        if zero_at(values[i] if i < len(values) else 1.0):
            return values[i - 1], at_zero, []
    return None, at_zero, [c["id"] for c in negs if false_in_list(c, name, 1.0)]


def above3(x: float) -> float:
    """The floor above the cut, on the grid of 0.001: a candidate at the cut is dropped (the floor keeps score >= floor)
    and the cut keeps MARGIN of room for the wander of the score between calls."""
    return round(math.floor(round(x, 6) * 1000 + 1e-6) / 1000 + MARGIN, 3)


def narrow_gap(cases: list, name: str, cut: float, floor: float) -> dict:
    """An expected record inside the margin above the cut of one list: the floor goes to the middle between the cut and the
    nearest such record (the grid of 0.001, upwards), so that neither side is closer than the other; empty — nothing is that
    close. Known misses do not count: they are lost with any floor."""
    near = [e["score"] for c in cases if c["kind"] == "question" and not c["known_miss"]
            for e in c["lists"].get(name, []) if e["status"] != "retired" and e["expected"] and e["score"] is not None
            and cut < e["score"] < floor]
    if not near:
        return {}
    return {"cut": cut, "nearest_expected": min(near), "floor": math.ceil(round((cut + min(near)) / 2, 6) * 1000 - 1e-6) / 1000}


def simulate(case: dict, floors: dict, per_folder, short_max: int) -> dict:
    """The top-k of the three channels under the floors, by relevance.select as the recall and lookup call it: the retired
    leave before the cut, the lists go out by the score. {seeds, results, docs} — the kept nodes."""
    A, Q = case["assoc"], case["qmd"]
    sel = relevance.select(A["pools"], A["kinds"].get, A["scores"], floors,
                           {"seeds": core.SEEDS_SHOWN, "results": K, "sessions": K}, per_folder=per_folder, path_of=lambda n: n,
                           n_tokens=case["n_tokens"], section=A["sections"].get, short_max_tokens=short_max,
                           skip=lambda n: A["status"].get(n) == "retired", by_score=True)
    qs = relevance.select({"seeds": [], "results": Q["order"]}, lambda _: "doc", Q["scores"], floors,
                          {"seeds": 0, "results": K, "sessions": 0}, skip=lambda p: Q["status"].get(p) == "retired", by_score=True)
    return {"seeds": sel["seeds"], "results": sel["results"], "docs": qs["results"]}


def false_channel(case: dict, channel: str, ch: dict) -> bool:
    """false_hit of eval.py over the simulated channels: qmd — a forbidden record among the documents, or any document
    without a forbidden list; the assoc channels — a forbidden record in seeds[:K] + results[:K], or any fact or document."""
    if channel == "qmd":
        docs = ch["docs"][:K]
        return any(relevance_found(e, set(), docs) for e in case["forbidden"]) if case["forbidden"] else bool(docs)
    top = set(ch["seeds"][:K] + ch["results"][:K])
    if case["forbidden"]:
        return any(relevance_found(e, top, []) for e in case["forbidden"])
    return any(case["assoc"]["kinds"].get(n) in ("fact", "doc") for n in top)


_TABLE: dict = {}      # {"sections": the key ``sections`` of relevance.json} of this run; empty — limgraph.docs.SECTIONS


def note_collections(table=None) -> tuple:
    """The qmd collections of the section notes in the table that acts."""
    table = table or doclib.SECTIONS
    return doclib.collections_for([s for s in (doclib.NOTES_SECTION,) if s in table], table)


def relevance_found(e: str, nodes: set, docs: list) -> bool:
    """_found of eval.py without the module: is one expectation met by the nodes / the documents."""
    if e.startswith("fact:"):
        return e in nodes
    if e.startswith("note:"):
        return any(f"doc:{c}/{e[5:]}.md" in nodes or f"{c}/{e[5:]}.md" in docs for c in note_collections(_TABLE.get("sections")))
    if e.startswith("doc:"):
        return e[4:] in docs or e in nodes or any(d.startswith(e[4:]) for d in docs)
    return False


def hit(expect: list, nodes: set, docs: list) -> bool:
    return any(relevance_found(e, nodes, docs) for e in expect)


def hit_all(expect: list, nodes: set, docs: list, channel: str | None = None) -> bool:
    want = [e for e in expect if channel not in ("qmd", "bm25") or not e.startswith("fact:")]
    return bool(want) and all(relevance_found(e, nodes, docs) for e in want)


def tally(cases: list, floors: dict, per_folder, short_max: int) -> dict:
    """hit@5 and recall_all@5 of the three channels over the questions without the known misses; the false negatives per
    channel and in any channel — as eval.py counts them."""
    t = {"of": 0, "negatives": 0, "hit": {c: 0 for c in CHANNELS}, "all": {c: 0 for c in CHANNELS},
         "false": {c: 0 for c in CHANNELS}, "false_any": 0}
    for case in cases:
        ch = simulate(case, floors, per_folder, short_max)
        if case["kind"] == "negative":
            t["negatives"] += 1
            bad = [c for c in CHANNELS if false_channel(case, c, ch)]
            for c in bad:
                t["false"][c] += 1
            t["false_any"] += int(bool(bad))
            continue
        if case["known_miss"]:
            continue
        t["of"] += 1
        seeds, both = set(ch["seeds"]), set(ch["seeds"]) | set(ch["results"])
        res = {"assoc_seeds": (hit(case["expect"], seeds, ch["docs"]), hit_all(case["expect"], seeds, ch["docs"], "assoc_seeds")),
               "assoc_all": (hit(case["expect"], both, ch["docs"]), hit_all(case["expect"], both, ch["docs"], "assoc_all")),
               "qmd": (hit(case["expect"], set(), ch["docs"]), hit_all(case["expect"], set(), ch["docs"], "qmd"))}
        for c in CHANNELS:
            t["hit"][c] += int(res[c][0])
            t["all"][c] += int(res[c][1])
    return t


def analyse(cases: list, cfg: dict, per_folder, short_max: int) -> dict:
    """The smallest threshold per list, the proposed floors_cloud, the failures («Failed») and the rows of the tables."""
    local = dict(cfg["floors"])
    before = dict(cfg["floors_cloud"])
    mins = {name: minimal_threshold(cases, name) for name in LISTS}
    failures = [f"the list «{LABEL[name]}»: even the threshold 1.0 leaves false hits — {', '.join(still)}" for name, (_, _, still) in mins.items() if still]
    proposed = dict(before)
    by = {name: (None if mins[name][0] is None else (0.0 if mins[name][0] == 0.0 else above3(mins[name][0]))) for name in LISTS}
    narrow = {}
    for name in LISTS:
        cut = mins[name][0]
        if cut is None or cut == 0.0 or by[name] is None:
            continue
        gap = narrow_gap(cases, name, cut, by[name])
        if gap:
            by[name] = gap["floor"]
            narrow[name] = gap
    if by["facts_seeds"] is not None:
        proposed["seeds"] = by["facts_seeds"]
    if by["facts_results"] is not None:
        proposed["graph"] = by["facts_results"]
    if all(by[n] is not None for n in ("docs_seeds", "docs_results", "qmd")):
        proposed["qmd"] = max(by["docs_seeds"], by["docs_results"], by["qmd"])
    if by["qmd_short"] is not None:
        proposed["qmd_short"] = by["qmd_short"]
    tables = {}
    for key in ("seeds", "graph", "qmd", "qmd_short"):
        rows = []
        for t in sorted(set(GRID) | {local[key], proposed[key]}):
            r = tally(cases, {**proposed, key: t}, per_folder, short_max)
            rows.append({"threshold": t, "proposed": abs(t - proposed[key]) < 1e-9, "local": abs(t - local[key]) < 1e-9, **r})
        tables[key] = rows
    makers = []
    for case in cases:
        if case["kind"] != "negative":
            continue
        for name in LISTS:
            for e in case["lists"][name][:K]:
                if e["status"] == "retired" or e["score"] is None:
                    continue
                if false_in_list(case, name, 0.0) and (e["forbidden"] or not case["forbidden"]):
                    makers.append({"id": case["id"], "list": name, "candidate": e["candidate"], "score": e["score"],
                                   "forbidden": e["forbidden"], "above_proposed": e["score"] >= proposed[FLOOR_OF[name]]})
    return {"minimal": {name: {"threshold": mins[name][0], "rounded": by[name], "false_at_zero": mins[name][1]} for name in LISTS},
            "proposed": proposed, "floors_local": local, "floors_cloud_before": before, "failures": failures,
            "tables": tables, "false_makers": makers, "narrow": narrow}


# ---------- the report ----------

def report_lines(meta: dict, cases: list, an: dict) -> list:
    negs = [c for c in cases if c["kind"] == "negative"]
    of = sum(1 for c in cases if c["kind"] == "question" and not c["known_miss"])
    md = [f"# Calibration of the floors of the cloud reranker {meta['model']}", "",
          f"Run: {meta['updated']}. Questions: {sum(1 for c in cases if c['kind'] == 'question')} (without the known misses {of}), "
          f"negative: {len(negs)}. Reranker: the cloud ({meta['endpoint']}); calls of the cloud in the run: {meta.get('cloud_calls')}, "
          f"tokens: {meta.get('tokens')}. The scores — {meta['json']}.", "",
          "The threshold is the smallest one with zero false hits on the negatives by the rule `false_hit` of eval.py (a forbidden record "
          "in the top-5, or — without a forbidden list — any fact or document; retired records do not count): «cut above» is the highest "
          f"score of a negative that must be dropped; the proposal is the grid of 0.001 at it plus the margin MARGIN = {MARGIN} for the wander "
          "of a score between calls; when an expected record lies inside the margin — the middle between the cut and that record "
          "(a candidate passes at score ≥ threshold).", "",
          "## Proposed floors_cloud", "", "```json", json.dumps(an["proposed"], ensure_ascii=False, indent=1), "```", "",
          "- `seeds` ← facts, seeds; `graph` ← facts, results; `qmd` ← the strictest of documents-seeds, documents-results "
          "and qmd (lim-docs); `qmd_short` ← notes of the section notes under a short question (acts in the recall only: "
          "lim-docs does not apply the floor qmd_short); `sessions` is not calibrated by the negatives — left as it was.", ""]
    if an["narrow"]:
        md += ["A narrow gap (an expected record is closer than the margin — the floor is put in the middle):", ""] + [
            f"- {LABEL[name]}: the cut {format(n['cut'], '.6g')}, the nearest expected {format(n['nearest_expected'], '.6g')} → the floor {format(n['floor'], '.6g')}"
            for name, n in an["narrow"].items()] + [""]
    if an["failures"]:
        md += ["## Failed", ""] + [f"- Failed: {x}" for x in an["failures"]] + [""]
    md += ["## The smallest thresholds by list", "",
           "| List | Key | Cut above | Proposal (grid 0.001) | False without a floor | False questions without a floor |",
           "|---|---|---|---|---|---|"]
    for name in LISTS:
        m = an["minimal"][name]
        md.append(f"| {LABEL[name]} | `{FLOOR_OF[name]}` | {'—' if m['threshold'] is None else ('nothing' if m['threshold'] == 0.0 else format(m['threshold'], '.6g'))} | "
                  f"{'—' if m['rounded'] is None else format(m['rounded'], '.3g')} | {len(m['false_at_zero'])} | {', '.join(m['false_at_zero']) or '—'} |")
    md += ["", "## Threshold → hits", "",
           "hit@5 — a question with any expectation in the top-5; recall_all@5 — with every expectation (for qmd without `fact:`); «direct» — "
           "the channel assoc_seeds, «with the graph» — assoc_all; false — the negative questions false in the channel (and in any channel); "
           "the other thresholds are the proposed ones.", ""]
    for key in ("seeds", "graph", "qmd", "qmd_short"):
        md += [f"### `{key}`", "",
               "| Threshold | hit@5 direct | recall_all@5 direct | hit@5 with the graph | recall_all@5 with the graph | hit@5 qmd | recall_all@5 qmd | false assoc | false qmd | false questions |",
               "|---|---|---|---|---|---|---|---|---|---|"]
        for r in an["tables"][key]:
            mark = " ← proposal" if r["proposed"] else (" (the local floor)" if r["local"] else "")
            md.append(f"| {r['threshold']:.3f}{mark} | {r['hit']['assoc_seeds']}/{r['of']} | {r['all']['assoc_seeds']}/{r['of']} | "
                      f"{r['hit']['assoc_all']}/{r['of']} | {r['all']['assoc_all']}/{r['of']} | {r['hit']['qmd']}/{r['of']} | "
                      f"{r['all']['qmd']}/{r['of']} | {r['false']['assoc_seeds']}/{r['negatives']} | {r['false']['qmd']}/{r['negatives']} | "
                      f"{r['false_any']}/{r['negatives']} |")
        md.append("")
    above = [m for m in an["false_makers"] if m["above_proposed"]]
    md += ["## False candidates on the negatives", "",
           f"The candidates that make a negative false at the threshold 0 (the first five survivors of a list): {len(an['false_makers'])}; of them "
           f"with a score above the proposed floor (there must be none): {len(above)}.", ""]
    for m in an["false_makers"]:
        md.append(f"- {m['id']} · {LABEL[m['list']]} · `{m['candidate']}` · {m['score']:.4f}"
                  + (" · a forbidden record" if m["forbidden"] else "") + (" · **above the proposed floor**" if m["above_proposed"] else ""))
    return md + [""]


# ---------- the run ----------

def load_sets(ev, questions: Path, negatives: Path) -> tuple:
    """The questions and the negatives of eval.py in its order: [(row, is_negative)], the count of questions, of negatives."""
    try:
        q = ev.load(Path(questions), False)
        n = ev.load(Path(negatives), True)
    except ev.Broken as e:
        raise Fail(f"the set cannot be read: {e}") from e
    return [(r, False) for r in q] + [(r, True) for r in n], len(q), len(n)


def run(limit: int = 0, offset: int = 0, *, dry_run: bool = False, questions=None, negatives=None, out=None, report=None) -> dict:
    """Gathers the candidates of ``limit`` rows from ``offset`` (0 — all the rest; questions first, then negatives; the rows
    already in the JSON are not gathered again), scores them through the cloud reranker (``dry_run`` — no call, the scores
    are null) and, when every row is scored, proposes floors_cloud and writes the report. Returns the counts: the lists
    processed, where the JSON is appended, the calls of the cloud and their tokens, completeness, the proposals."""
    today = time.strftime("%Y-%m-%d")
    out = Path(out) if out else HERE / (f"calibration-cloud-dry-{today}.json" if dry_run else f"calibration-cloud-{today}.json")
    report = Path(report) if report else out.with_suffix(".md")
    res = {"ok": True, "dry_run": dry_run, "json": str(out), "report": None, "lists": 0, "rows": 0, "done": 0, "of": 0,
           "offset": offset, "offset_next": offset, "cloud_calls": 0, "tokens": 0, "complete": False, "proposed": None}
    try:
        ev = load_eval()
        cfg = relevance.load_config()
        _TABLE["sections"] = cfg.get("sections")
        allowed = relevance.secrets.cloud_allowed()
        rr = relevance.Reranker.from_config(cfg, cloud=True)       # the cloud reranker of the file, whether it may be called or not: its name goes into the JSON
        rr.consent = allowed and not dry_run                       # without the consent it has no key and makes no call
        if not rr.cloud:
            raise Fail("relevance.json names no cloud reranker (the block rerank has no model)")
        if not dry_run and not allowed:
            raise Fail("the cloud is off: LIM_GRAPH_CLOUD=1 allows it, and the questions and the candidate texts are then sent to a third party")
        if not dry_run and not rr.has_key:
            raise Fail(f"no key {rr.api_key_env} — neither in the environment nor in the environment file of Hermes")
        rows_all, nq, nn = load_sets(ev, questions or HERE / "questions.tsv", negatives or HERE / "negatives.tsv")
        res["of"] = len(rows_all)
        data = None
        if out.exists():
            try:
                data = json.loads(out.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                data = None
        if not isinstance(data, dict) or not isinstance(data.get("rows"), dict) or data.get("dry_run") != dry_run \
                or data.get("order") != [r.id for r, _ in rows_all]:
            data = {"format": 1, "dry_run": dry_run, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "model": rr.model,
                    "endpoint": rr.endpoint, "api_key_env": rr.api_key_env, "questions": nq, "negatives": nn, "hit_at_k": K,
                    "per_folder": cfg["per_folder"], "short_max_tokens": cfg["short_max_tokens"],
                    "floors_local": dict(cfg["floors"]), "floors_cloud_before": dict(cfg["floors_cloud"]),
                    "order": [r.id for r, _ in rows_all], "rows": {}, "complete": False, "analysis": None}
        window = [x for x in rows_all[offset: offset + limit if limit and limit > 0 else None] if x[0].id not in data["rows"]]
        end = min(len(rows_all), offset + limit) if limit and limit > 0 else len(rows_all)
        if not window:
            data["complete"] = all(r.id in data["rows"] for r, _ in rows_all)
        else:
            cli = shlex.split(os.environ.get("LIM_QMD_CLI") or "qmd")
            svc = service(cli, dry_run)
            col = Collector(cfg)
            col.dry = dry_run
            svc._rel = col
            crew = _Crew(cli, dry_run, cfg, (svc, col, rr), ev.workers_count())   # the rows run through a pool of threads, a triple per thread
            calls0, tokens0 = rr.calls, rr.tokens
            for row, negative, case in crew.cases(window, ev):
                data["rows"][row.id] = case
                res["lists"] += sum(len(v) for v in case["lists"].values())
                data["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
                out.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
            res["cloud_calls"] = (rr.calls - calls0) + sum(x.calls for x in crew.others)
            res["tokens"] = (rr.tokens - tokens0) + sum(x.tokens for x in crew.others)
            data["complete"] = all(r.id in data["rows"] for r, _ in rows_all)
        res.update(rows=len(window), done=len(data["rows"]), complete=data["complete"], offset_next=end)
        if data["complete"] and not dry_run:
            cases = [data["rows"][r.id] for r, _ in rows_all]
            an = analyse(cases, cfg, cfg["per_folder"], cfg["short_max_tokens"])
            data["analysis"] = {k: an[k] for k in ("minimal", "proposed", "failures")}
            meta = {**data, "updated": data.get("updated", data["created"]), "json": out.name,
                    "cloud_calls": res["cloud_calls"], "tokens": res["tokens"]}
            report.write_text("\n".join(report_lines(meta, cases, an)), encoding="utf-8")
            res.update(report=str(report), proposed=an["proposed"], failed=an["failures"])
            if an["failures"]:
                res["ok"] = False
                res["error"] = "Failed: " + "; ".join(an["failures"])
        data["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
        out.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        return res
    except Fail as e:
        res.update(ok=False, error=f"Failed: {e}")
        return res
    except Exception as e:  # noqa: BLE001 — a tool answers, never a traceback
        res.update(ok=False, error=f"Failed: an unexpected crash: {type(e).__name__}: {e}")
        return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="calibrate_rerank.py", description="Calibration of the floors of the cloud reranker.")
    ap.add_argument("--dry-run", action="store_true", help="gather the candidates only, no calls to the cloud")
    ap.add_argument("--limit", type=int, default=0, metavar="N", help="N rows from --offset (0 — all the rest)")
    ap.add_argument("--offset", type=int, default=0, metavar="N", help="the first row of the set (questions, then negatives)")
    ap.add_argument("--questions", default=str(HERE / "questions.tsv"))
    ap.add_argument("--negatives", default=str(HERE / "negatives.tsv"))
    ap.add_argument("--out", default=None, help="where to write the JSON of the scores (default calibration-cloud-<date>.json)")
    ap.add_argument("--report", default=None, help="where to write the report (default: the same name with .md)")
    a = ap.parse_args(argv)
    r = run(a.limit, a.offset, dry_run=a.dry_run, questions=a.questions, negatives=a.negatives, out=a.out, report=a.report)
    if not r.get("ok"):
        print(r.get("error", "Failed"))
        return 2
    print(f"{'Dry run' if r['dry_run'] else 'Calibration'}: rows processed {r['rows']}, done {r['done']} of {r['of']}; "
          f"candidates listed {r['lists']}; calls of the cloud {r['cloud_calls']}, tokens {r['tokens']}; "
          f"{'the set is complete' if r['complete'] else 'continue with --offset ' + str(r['offset_next'])}.")
    print(f"JSON: {r['json']}")
    if r.get("report"):
        print(f"Report: {r['report']}")
        print("Proposed floors_cloud: " + json.dumps(r["proposed"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
