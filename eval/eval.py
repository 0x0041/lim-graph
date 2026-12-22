"""Recall measurement for the memory stack: exit code, negative questions, replay of real turns.

questions.tsv — one question per line:
    id <TAB> question <TAB> expected (;-separated) <TAB> comment <TAB> type
  expectation: ``note:<file stem without .md in the section notes>``, ``fact:<id>`` or ``doc:<collection>/<path>``;
  a comment containing «known miss» takes the question out of the tally (above a third of the set — exit 2);
  type: fact | temporal | updated | preference | decision | environment.
negatives.tsv — questions about what the memory does not hold:
    id <TAB> question <TAB> forbidden (;-separated, may be empty) <TAB> comment <TAB> no-answer
  with a forbidden list the question is false only when one of those records surfaces (a withdrawn record must
  not come back); with an empty list any fact or note in the top-k is false. Norm: false = 0.
baseline.json (only inside eval/) — the reference of the previous passing run: miss and false-positive sets,
  replay misses, known misses, sorted ids of questions and negatives, counts. A checksum over all of that makes
  a hand edit visible (exit code 2: «the reference was hand-edited — move the file aside»). The run history and
  free-form notes are kept beside it, outside the checksum. A reference written before the checksum existed
  is accepted and gets the checksum at the next save.
replay.py — real user turns replayed through the same code (``--replay N``), loaded by explicit path.
review-notes.md — when present, its text is embedded into eval-report.md (open review remarks).

Channels: assoc_seeds (direct hits of assoc_recall), assoc_all (seeds + graph results), qmd (the whole path of
lim-docs over the route of the question — limgraph.docs.lookup: the pool = BM25 ∪ vector candidates over the
collections of the route (core.route_of when the revision of core.py has it, else the route «unclear»:
notes, journal, tasks), scored by the reranker of limgraph.relevance — the question against title + the first
600 characters of the document, a longer one by its best chunk —, those below the document floor of
~/.hermes/lim-graph/relevance.json dropped, the top-5 of the survivors by that score). A retired document
(relevance.doc_status: a retired marker in the head of the document or a removed/ path) leaves before the
cut for the separate list, is counted in the report and is never a hit or a false hit; core.recall keeps such
documents in ``retired`` for the assoc channels as well — the report counts both.
bm25 — the baseline of the qmd channel: its word search alone, the BM25 pool over the collections of the same
route (doclib.candidates with the expression and the added words of doclib.expand — the pool doclib.lookup
starts from), without the vector pool and without the reranker; the top-5 in native order, the texts read for
those five only; a retired document of them leaves the top-5 as in qmd. A reference line: the retired are cut
from the top-5 and are not added to the report's retired counter (in qmd a retired document shows only when
the reranker let it through; here it is cut silently and counted nowhere). Tallied, timed and printed like the
other channels, but not judged by the negative questions and not stored in the reference — its misses never
make a regression. In --json it is the separate top-level object ``baseline`` of the same shape (hit, of,
recall_all, misses, by_type with intervals, timing); the objects of the evaluated channels — hits, recall_all,
recall_all_misses, misses, by_type, timing — stay three-channel; the path of baseline.json — baseline_path.
A question counts as hit when any expectation appears in the top-k of a channel; recall_all@5 — when every
expectation of the channel does (for qmd and bm25 without ``fact:`` — facts are outside qmd). ``note:<stem>``
is met by the document ``<collection>/<stem>.md`` of any collection of the section notes (``note_collections``).
The documentary line — «the document channel over the documentary questions» — is the qmd channel over the
documentary questions only: those with at least one ``note:``/``doc:`` expectation (a fact-only question is
outside qmd by definition); printed as «X of N» beside the qmd row over all questions, and every miss of
qmd is marked documentary or a fact question; the share with its interval is the next column. Every share
of the channel table and of the table «By type» carries the half-width of its 95% interval —
1.96·√(p·(1−p)/n) in percentage points, n the denominator of the line — as «±X pp» with one decimal; --json has
the same numbers in the field interval_pp and, for by_type, beside hit/of as interval_pp.
Known misses are reported separately so that a new miss stands out. The time of the answer is taken per
channel — seconds per question, mean and median — into the report and --json.

Usage: sh eval.sh [--replay N] [--json]
Exit code 0 — passed; 1 — regression: a new miss, a false positive, a replay failure, an added known miss;
2 — broken measurement: a channel fell (the bm25 baseline included) or the run crashed, qmd returned an error
or nothing at all (no BM25 candidate on any question), the reranker did not answer — on the qmd channel, or on
the batch of the recall
(the assoc channels came back unfiltered: «recall without the floor») —, a database did not open, the set is
truncated against the reference (a reference id disappeared, fewer negatives), the reference was hand-edited or
is not of the expected kind, known misses above a third of the set.
Nothing is saved into baseline.json on exit code 2.
The result sets of the reference are rewritten only by a passing run (or by the first run, which sets them),
so a regression does not dissolve by re-running. The known misses and the ids of the sets are refreshed by
every unbroken run; every added known-miss mark is reported once as a regression.

The working code is loaded in this process exactly as before: limgraph.core.Service and the qmd CLI.
Environment: LIM_EVAL_WORKERS (questions measured at once, default 6; 1 — one after another); LIM_EVAL_EMBEDDING_URL and
LIM_EVAL_EMBEDDING_MODEL — the local embedding pair of the plugin settings, which this process does not read (without them
the cloud pair is used when LIM_GRAPH_CLOUD=1 allows the cloud and its key is in the environment; the reranker likewise). For tests and the demo: HERMES_HOME (core), LIM_QMD_CLI (qmd command).
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import importlib.util
import json
import math
import os
import shlex
import sqlite3
import statistics
import subprocess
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
QMD_POOL = doclib.POOL       # BM25 candidates of the qmd channel before the relevance floor, as in lookup
DOC_CHARS = doclib.DOC_CHARS  # the reranker reads title + this many characters of a short document, as in lookup
CHANNELS = ("assoc_seeds", "assoc_all", "qmd")
BM25 = "bm25"                # the baseline of the qmd channel: its word search alone
REPORTED = CHANNELS + (BM25,)  # tallied, timed and printed; only CHANNELS are judged and stored in the reference
DOC_CHANNELS = ("qmd", BM25)   # document channels: a fact: expectation is never theirs
DOC_LINE = "the document channel over the documentary questions"   # the qmd channel over the documentary questions
Z = 1.96                     # half-width of the 95% interval of a share: Z·√(p·(1−p)/n)
DEFAULT_SECTIONS = ("notes", "journal", "tasks")   # the route «unclear» while core.py has no route_of
RECALL_ALL = "recall_all@%d" % K
TYPES = ("fact", "temporal", "updated", "preference", "decision", "environment")
MAX_KNOWN_MISS_SHARE = 0.34      # above it the set has burned out
HISTORY_MAX = 20
BASELINE_FORMAT = 2
DEFAULT_WORKERS = 6              # questions measured at once (LIM_EVAL_WORKERS; 1 — the sequential mode of one call after another)
MAX_WORKERS = 32
# What makes the reference: a checksum over these fields shows a hand edit.
HASHED = ("misses", "false_positives", "replay_misses", "known_misses", "question_ids", "negative_ids",
          "questions", "negatives")
SHAPES = {"misses": dict, "false_positives": list, "replay_misses": list, "known_misses": list,
          "question_ids": list, "negative_ids": list, "questions": int, "negatives": int, "notes": list}
KNOWN_MARK = "known miss"        # a comment with it takes the question out of the tally
EDITED = "the reference was hand-edited — move the file aside"
VERDICT = {0: "passed", 1: "regression", 2: "broken measurement"}
REVIEW_NOTES = HERE / "review-notes.md"
Row = collections.namedtuple("Row", "id q expect comment qtype forbidden")


class Broken(Exception):
    """The measurement cannot be trusted (exit code 2)."""


def load(path: Path, negatives: bool = False) -> list:
    rows = []
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as e:
        raise Broken(f"{path.name} cannot be read: {e}") from e
    allowed = ("no-answer",) if negatives else TYPES
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        p = line.split("\t")
        if len(p) < 2 or not p[0].strip() or not p[1].strip():
            raise Broken(f"{path.name}:{n}: an id and a question separated by a tab are required")
        rid, q = p[0].strip(), p[1].strip()
        third = [e.strip() for e in p[2].split(";") if e.strip()] if len(p) > 2 else []
        comment = p[3] if len(p) > 3 else ""
        qtype = p[4].strip() if len(p) > 4 else ""
        if qtype not in allowed:
            raise Broken(f"{path.name}:{n} ({rid}): the type \"{qtype}\" is not from the list {', '.join(allowed)}")
        if not negatives and not third:
            raise Broken(f"{path.name}:{n} ({rid}): an empty expectation — the negative questions live in negatives.tsv")
        for e in third:
            if not e.startswith(("fact:", "note:", "doc:")):
                raise Broken(f"{path.name}:{n} ({rid}): the expectation \"{e}\" is not fact:/note:/doc:")
        rows.append(Row(rid, q, [] if negatives else third, comment, qtype, third if negatives else []))
    if not rows:
        raise Broken(f"{path.name}: no questions")
    seen = set()
    for r in rows:
        if r.id in seen:
            raise Broken(f"{path.name}: a repeating id {r.id}")
        seen.add(r.id)
    return rows


def reference_digest(base: dict) -> str:
    data = {k: base.get(k) for k in HASHED}
    text = json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_baseline(path: Path):
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise Broken(f"baseline.json cannot be read; {EDITED}") from None
    if not isinstance(data, dict):
        raise Broken(f"baseline.json is not a JSON object; {EDITED}")
    history = data.get("history")
    if not isinstance(history, list) or any(not isinstance(h, dict) for h in history):
        raise Broken(f"baseline.json: history is not a list of runs; {EDITED}")
    for key, kind in SHAPES.items():
        if key in data and not isinstance(data[key], kind):
            raise Broken(f"baseline.json: the field {key} is of the wrong kind; {EDITED}")
    if isinstance(data.get("misses"), dict) and any(not isinstance(v, list) for v in data["misses"].values()):
        raise Broken(f"baseline.json: misses is not sets per channel; {EDITED}")
    if "checksum" in data:
        if data["checksum"] != reference_digest(data):
            raise Broken(f"the checksum of the reference does not match; {EDITED}")
    elif isinstance(data.get("format"), int) and data["format"] >= BASELINE_FORMAT:
        raise Broken(f"the reference has no checksum; {EDITED}")
    return data


def inside_eval(path: Path) -> bool:
    try:
        got = os.path.normcase(str(path.resolve()))
    except OSError:
        return False
    root = os.path.normcase(str(HERE)) + os.sep
    return got.startswith(root)


def embedding_pair() -> dict:
    """The local embedding pair of the run from the environment — LIM_EVAL_EMBEDDING_URL with LIM_EVAL_EMBEDDING_MODEL, as the
    settings of the Service; {} when neither is set (the cloud pair, when LIM_GRAPH_CLOUD=1 and its key are there). Half a pair is a mistake."""
    url, model = (os.environ.get("LIM_EVAL_EMBEDDING_" + k) or "" for k in ("URL", "MODEL"))
    if bool(url) != bool(model):
        raise Broken("LIM_EVAL_EMBEDDING_URL and LIM_EVAL_EMBEDDING_MODEL are set together: a vector belongs to its model")
    return {"embedding_url": url, "embedding_model": model} if url else {}


def sections_table() -> dict:
    """{section: qmd collections} that acts: the key ``sections`` of relevance.json, else limgraph.docs.SECTIONS."""
    return relevance.load_config().get("sections") or doclib.SECTIONS


def note_collections() -> tuple:
    """The qmd collections of the section notes — where a ``note:<stem>`` expectation is looked for."""
    table = sections_table()
    return doclib.collections_for([s for s in (doclib.NOTES_SECTION,) if s in table], table)


def route_of(q: str) -> tuple:
    """(type, sections) of the question: ``core.route_of`` when the revision of core.py has it, else the route
    «unclear» (DEFAULT_SECTIONS). Of the sections of core only those with qmd collections stay
    (``sections_table``): facts and sessions are outside qmd; when nothing stays — the default route.
    Raises Broken when route_of fails: a crashed router breaks the measurement, it is not a default route."""
    f = getattr(core, "route_of", None)
    if callable(f):
        try:
            qtype, sections = f(q)
            sections = tuple(sections or ())
        except Exception as e:  # noqa: BLE001 — the working code: any crash is a broken measurement
            raise Broken(f"route_of fell ({q[:40]}): {type(e).__name__}: {e}") from e
        table = sections_table()
        known = tuple(s for s in sections if s in table)
        if known:
            return str(qtype), known
    return "unclear", tuple(DEFAULT_SECTIONS)


def _qmd_filter() -> "relevance.RelevanceFilter":
    """The floor of the working recall (limgraph.relevance): the reranker client and the document floor of the
    shared configuration (~/.hermes/lim-graph/relevance.json). Tests substitute it."""
    return relevance.RelevanceFilter()


def qmd_lookup(q: str, k: int, cli: list, flt=None) -> tuple:
    """The qmd channel — the whole path of lim-docs over the route of the question (``route_of``), the same
    code as limgraph.docs.lookup: BM25 ∪ vector candidates over the collections of the route (the vector
    channel on) → the shared relevance floor (the question against title + the first DOC_CHARS characters; the
    expansion with synonyms when the configuration has them) → the status of every survivor → the top-k, the
    retired apart. Returns (route, the result of lookup: status, candidates before the floor, results, retired,
    collections, …). Raises Broken when qmd fails, the index does not read or the reranker does not answer:
    an error is not an empty result."""
    route = route_of(q)
    try:
        res = doclib.lookup(cli, q, sections=route[1], n=k, flt=flt if flt is not None else _qmd_filter(), vectors=True)
    except doclib.QmdUnavailable as e:
        raise Broken(str(e)) from e
    if res.get("status") == relevance.STATUS_UNAVAILABLE:     # the reranker or the index of the texts
        raise Broken(f"the qmd channel: {res.get('warning')}")
    return route, res


def qmd(q: str, k: int, cli: list, flt=None) -> tuple:
    """The top-k of the qmd channel for one query — ``qmd_lookup`` without the route: (the paths of the top-k
    of the survivors without the retired, candidates before the floor, the paths of the retired documents of
    the top-k). Raises Broken as ``qmd_lookup``."""
    _, res = qmd_lookup(q, k, cli, flt)
    return [r["path"] for r in res["results"]], res["candidates"], [r["path"] for r in res["retired"]]


def channels(svc, cli: list, q: str, label: str) -> dict:
    """Top-k of every channel for one query, with the route of the qmd channel and the seconds of the answer
    per channel (both assoc channels — one call of the recall). Raises Broken when a channel falls."""
    t0 = time.perf_counter()
    try:
        r = svc.recall(q, limit=K, depth=3)
    except Exception as e:  # noqa: BLE001 — any crash of the working code breaks the measurement
        raise Broken(f"assoc_recall fell ({label}): {type(e).__name__}: {e}") from e
    t_assoc = time.perf_counter() - t0
    if not isinstance(r, dict) or r.get("error"):
        detail = r.get("error") if isinstance(r, dict) else repr(r)
        raise Broken(f"assoc_recall returned an error ({label}): {detail}")
    notes = r.get("notes") or []
    silent = next((n for n in notes if "meaning search unavailable" in n), None)
    if silent:                              # no answer of the embedding endpoint, or none configured for this process
        raise Broken(f"{silent} ({label}): check the embedding endpoint, LIM_EVAL_EMBEDDING_URL and LIM_EVAL_EMBEDDING_MODEL")
    if any("qmd unavailable" in n for n in notes):
        raise Broken(f"assoc_recall without documents ({label}): qmd unavailable")
    if r.get("relevance_filter") == relevance.STATUS_UNAVAILABLE:   # only the batch of the recall may fail: the qmd channel below would still pass
        raise Broken(f"recall without the floor ({label}): {r.get('warning') or 'relevance not assessed'}")
    seeds = [n for _, n in r.get("seeds") or []]
    results = [x["node"] for x in r.get("results") or []]
    flt = _qmd_filter()                     # one floor for the qmd channel and its baseline: the same synonyms and markers
    t0 = time.perf_counter()
    route, res = qmd_lookup(q, K, cli, flt)        # the routed top-k under the shared relevance floor, retired apart
    t_qmd = time.perf_counter() - t0
    t0 = time.perf_counter()
    bm25, _ = bm25_top(route, q, cli, flt)         # the baseline: the word search alone — no vectors, no reranker
    t_bm25 = time.perf_counter() - t0
    return {"seeds": seeds, "results": results, "docs": [x["path"] for x in res["results"]], "docs_raw": res["candidates"],
            "docs_retired": [x["path"] for x in res["retired"]], "assoc_retired": r.get("retired") or [],
            "degraded": list(r.get("degraded") or []),      # the channels that answered partly on this question (another scale): counted apart in the report
            "route": route, "collections": list(res.get("collections") or []), "bm25": bm25,
            "times": {"assoc_seeds": t_assoc, "assoc_all": t_assoc, "qmd": t_qmd, BM25: t_bm25},
            "assoc_seeds": set(seeds), "assoc_all": set(seeds) | set(results)}


def bm25_top(route: tuple, q: str, cli: list, flt=None) -> tuple:
    """The bm25 baseline — the word search of the qmd channel alone: the BM25 pool over the collections of the
    route (``doclib.candidates`` with the expression and the added words of ``doclib.expand`` — the pool
    ``doclib.lookup`` starts from), no vector pool and no reranker; the first K paths in native order, the
    texts read for those K only (the status of the rest of the pool is not asked); a retired document of them
    (``relevance.split_status``: the status markers, a removed/ path) leaves the top-K as in the qmd channel —
    a reference line: the retired are cut from the top-K and are not added to the report's retired counter.
    Returns (the paths of the top-K without the retired, the paths of the retired). Raises Broken as
    ``qmd_lookup`` and when the index does not read: without the texts the status of a document is unknown."""
    own = getattr(flt, "cfg", None) or {}
    synonyms = own.get("synonyms") if isinstance(own.get("synonyms"), dict) else None
    _, expr = doclib.expand(q, None, synonyms)
    table = sections_table()
    colls = doclib.indexed(doclib.collections_for(route[1], table))     # as lookup: a section without a collection in the index is skipped
    if not colls:
        return [], []
    try:
        docs = doclib.candidates(cli, q, colls, pool=doclib.POOL, expr=expr,
                                 added=doclib.added_words(q, None, synonyms), table=table)
        top = dict(list(docs.items())[:K])     # the texts of the top-K only: the status of the rest of the pool is not asked
        bodies = doclib.texts(top)
    except (doclib.QmdUnavailable, doclib.IndexUnavailable) as e:
        raise Broken(f"the channel {BM25}: {e}") from e
    kept, retired, _ = relevance.split_status(list(top), bodies.get, lambda p: p, getattr(flt, "markers", None))
    return kept, retired


def _found(e: str, nodes: set, docs: list) -> bool:
    """Is one expectation met: ``fact:<id>`` — in the nodes of the graph; ``note:<stem>`` — the document
    ``<collection>/<stem>.md`` of any collection of the section notes (``note_collections``), as a graph node (``doc:``-id of the assoc
    channels) or in the top-k of the qmd channel; ``doc:<collection>/<path>`` — as is, or a document the path
    starts with (a folder of the qmd index)."""
    if e.startswith("fact:"):
        return e in nodes
    if e.startswith("note:"):
        return any(f"doc:{c}/{e[5:]}.md" in nodes or f"{c}/{e[5:]}.md" in docs
                   for c in note_collections())
    if e.startswith("doc:"):
        return e[4:] in docs or e in nodes or any(d.startswith(e[4:]) for d in docs)
    return False


def channel_expect(expect: list, channel: str | None) -> list:
    """The expectations a channel is judged by: for the document channels (``DOC_CHANNELS``) without ``fact:`` —
    the facts are outside the documents and those are never credited with them; otherwise as given."""
    return [e for e in expect if channel not in DOC_CHANNELS or not e.startswith("fact:")]


def hit(expect: list, nodes: set, docs: list, channel: str | None = None) -> bool:
    """A question is a hit when any expectation of the channel (``channel_expect``) is met."""
    return any(_found(e, nodes, docs) for e in channel_expect(expect, channel))


def hit_all(expect: list, nodes: set, docs: list, channel: str) -> bool:
    """recall_all@K: every expectation of the channel (``channel_expect``) is met in the top-k — not the first
    one only."""
    want = channel_expect(expect, channel)
    return bool(want) and all(_found(e, nodes, docs) for e in want)


def documentary(row: Row) -> bool:
    """Is the question documentary — has at least one expectation a document can meet (``note:`` or ``doc:``);
    a fact-only question (``fact:`` alone) is outside qmd by definition."""
    return any(e.startswith(("note:", "doc:")) for e in row.expect)


def false_hit(svc, row: Row, channel: str, ch: dict) -> bool:
    """A negative question is false when a forbidden record or — without a forbidden list — any fact or note is in the top-k."""
    if channel == "qmd":
        docs = ch["docs"][:K]
        return hit(row.forbidden, set(), docs) if row.forbidden else bool(docs)
    top = set(ch["seeds"][:K] + ch["results"][:K])
    if row.forbidden:
        return hit(row.forbidden, top, [])
    return any(svc._nodes.get(n, {}).get("kind") in ("fact", "doc") for n in top)


def pct(h: int, n: int) -> str:
    return "{:.0f}%".format(100 * h / n) if n else "—"


def half_width(h: int, n: int) -> float | None:
    """Half-width of the 95% interval of the share h/n in percentage points — Z·√(p·(1−p)/n), n the denominator of
    the line — rounded to one decimal as printed (0.0 at the edges: p of 0 or 1); None without a denominator."""
    if not n:
        return None
    p = h / n
    return round(100 * Z * math.sqrt(p * (1 - p) / n), 1)


def share(h: int, n: int) -> str:
    """«50% ±49.0 pp» — the share with the half-width of its 95% interval; «—» without a denominator."""
    hw = half_width(h, n)
    return pct(h, n) if hw is None else f"{pct(h, n)} ±{hw:.1f} pp"


def cell(text: str, width: int) -> str:
    return (text or "")[:width].replace("|", "/").replace("\n", " ")


def mark(ok: bool) -> str:
    return "✓" if ok else "✗"


def mark_all(ok: bool, ok_all: bool) -> str:
    """✓ — hit@K and every expectation of the question in the top-K; «✓, not all» — hit@K, but not every
    expectation; ✗ — a miss (recall_all@K is a miss then as well)."""
    return mark(ok) if (not ok or ok_all) else mark(ok) + ", not all"


def channel_table(tally: dict, tally_all: dict, doc: dict | None = None) -> list:
    """The channels: hit@K and RECALL_ALL — the questions with every expectation in the top-K, not the first
    only — every share with the half-width of its 95% interval. Under the qmd row over all questions — the
    documentary line (``documentary_tally``: «X of N», the qmd channel over the documentary questions — the
    share with its interval is the next column), then the bm25 baseline."""
    out = [f"| Channel | hit@{K} | Questions | Share | {RECALL_ALL} | Share |", "|---|---|---|---|---|---|"]
    out += [f"| {c} | {tally[c][0]} | {tally[c][1]} | {share(tally[c][0], tally[c][1])} | "
            f"{tally_all[c][0]} | {share(tally_all[c][0], tally_all[c][1])} |" for c in CHANNELS]
    if doc is not None:
        out.append(f"| {DOC_LINE} | {doc['hit']} of {doc['of']} | {doc['of']} | "
                   f"{share(doc['hit'], doc['of'])} | {doc['all']} | {share(doc['all'], doc['of'])} |")
    out.append(f"| {BM25} | {tally[BM25][0]} | {tally[BM25][1]} | {share(tally[BM25][0], tally[BM25][1])} | "
               f"{tally_all[BM25][0]} | {share(tally_all[BM25][0], tally_all[BM25][1])} |")
    return out


def channel_notes() -> list:
    """The lines under the channel table: how to read the interval, the documentary line and the bm25 row."""
    return [f"- «±X pp» — the half-width of the 95% interval of the share (the channel table and «By type»): 1.96·√(p·(1−p)/n), "
            f"n — the questions of the line; at the edges (0% or 100%) the formula gives 0, which is not certainty.",
            f"- «{DOC_LINE}» — the qmd channel over the questions with at least one note:/doc: expectation; fact questions "
            f"(fact: alone) are outside qmd by definition and are marked in the list of misses.",
            f"- `{BM25}` — the baseline of the qmd channel: the word search (BM25) over the same collections of the route, without "
            f"the vector pool and the reranker, the top-{K} in native order; a reference line: retired records are cut "
            f"from the top-{K} and are not added to the common counter of the retired; outside the regression and the reference."]


def documentary_tally(qrows: list) -> dict:
    """The documentary line — the qmd channel over the documentary questions only (``documentary``, without the
    known misses, as the tally of the channels): {ids, hit, of, all, misses, misses_all}."""
    rows = [(row, res, res_all) for row, res, res_all, is_known in qrows if not is_known and documentary(row)]
    return {"ids": [row.id for row, _, _ in rows],
            "hit": sum(int(res["qmd"]) for _, res, _ in rows), "of": len(rows),
            "all": sum(int(res_all["qmd"]) for _, _, res_all in rows),
            "misses": [row.id for row, res, _ in rows if not res["qmd"]],
            "misses_all": [row.id for row, _, res_all in rows if not res_all["qmd"]]}


def timing_stats(values: list) -> dict:
    """{mean, median, max, of} of the seconds per question, rounded to 3; without values — None and of 0."""
    if not values:
        return {"mean": None, "median": None, "max": None, "of": 0}
    return {"mean": round(sum(values) / len(values), 3), "median": round(statistics.median(values), 3),
            "max": round(max(values), 3), "of": len(values)}


def _sec(x) -> str:
    return "—" if x is None else "%.2f" % x


def timing_table(timing: dict) -> list:
    """The time of the answer per channel: seconds per question, mean, median, maximum. Both assoc channels are
    one call of the recall, so their time is the same; the qmd channel is the routed lookup with the vector search;
    bm25 — its word search alone."""
    stats = {c: timing_stats(v) for c, v in timing.items()}
    out = [f"Time of the answer (seconds per question; questions: {stats[CHANNELS[0]]['of']} — every question of the set, the "
           f"negative ones and the known misses included; both assoc channels are one call of the recall; {BM25} — the word "
           f"search of the route without vectors and the reranker):", "",
           "| Channel | Mean | Median | Maximum | Questions |", "|---|---|---|---|---|"]
    out += [f"| {c} | {_sec(stats[c]['mean'])} | {_sec(stats[c]['median'])} | {_sec(stats[c]['max'])} | {stats[c]['of']} |"
            for c in REPORTED]
    return out


def misses_lines(misses: dict, detail: dict, doc: dict | None = None) -> list:
    """«Misses» — the misses of every channel, then the documentary line (``documentary_tally``: «X of N (P% ±X pp)»
    of the qmd channel over the documentary questions, beside the qmd total) and the misses of the bm25 baseline (a
    reference — outside the regression); «by section» — every miss of the qmd channel with the route that was
    searched (the type and the sections), what the top-K returned and whether the question is documentary."""
    out = ["Misses (without the known misses): "
           + "; ".join(f"{c}: " + (", ".join(misses[c]) or "none") for c in CHANNELS) + "."]
    ids = set(doc["ids"]) if doc else set()
    if doc:
        out.append(f"{DOC_LINE[0].upper() + DOC_LINE[1:]} (the qmd channel over the questions with a note:/doc: expectation, "
                   f"without the fact questions): {doc['hit']} of {doc['of']} ({share(doc['hit'], doc['of'])}); misses: "
                   + (", ".join(doc["misses"]) or "none") + ".")
    out.append(f"Misses of the baseline {BM25} (the word search without vectors and the reranker; for reference, outside "
               f"the regression): " + (", ".join(misses[BM25]) or "none") + ".")
    out.append(f"Misses by section (the qmd channel: type → the sections searched; what came back in the top-{K}):")
    for rid in misses["qmd"]:
        d = detail.get(rid) or {}
        qtype, sections = d.get("route") or ["?", []]
        out.append(f"- {rid} — {qtype} → {', '.join(sections) or '—'}: "
                   + (", ".join(cell(p, 70) for p in d.get("docs") or []) or "empty")
                   + (" — a documentary question" if rid in ids else " — a fact question (not documentary: fact: alone)"))
    if not misses["qmd"]:
        out.append("- none")
    return out


def replay_summary(rep, limit: int) -> str:
    if rep is None:
        return "The turn replay was not run (without --replay N)." if not limit else "The turn replay was not completed."
    text = (f"Turn replay (--replay {rep['limit']}): facts with a source session {rep['facts_with_session']}, "
            f"fit for the replay {rep['turns']}; of {len(rep['rows'])} run, "
            f"{len(rep['rows']) - len(rep['misses'])} are recalled (direct hits: {rep['hit_seeds']}); "
            f"turns without a record {rep['alien_turns']}, on {rep['alien_with_fact']} of them a foreign fact surfaced "
            f"({rep['alien_fact_hits']} times)")
    if rep["skipped"]:
        text += "; skipped: " + ", ".join("%s — %s" % (k, v) for k, v in sorted(rep["skipped"].items()))
    return text + "."


def load_replay():
    """replay.py by explicit path: a call from another script must not depend on sys.path."""
    spec = importlib.util.spec_from_file_location("lim_eval_replay", HERE / "replay.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def workers_count() -> int:
    """LIM_EVAL_WORKERS — how many questions are measured at once; absent or crooked — DEFAULT_WORKERS, 1 — the sequential
    mode of one call after another, never more than MAX_WORKERS."""
    try:
        n = int(os.environ.get("LIM_EVAL_WORKERS") or DEFAULT_WORKERS)
    except ValueError:
        n = DEFAULT_WORKERS
    return max(1, min(n, MAX_WORKERS))


def mode_line(workers: int) -> str:
    """The line of the mode in the report: how many questions were measured at once; the times of the channels are
    those of the calls themselves in both modes."""
    return (f"mode: parallel, {workers} workers; the times are per call" if workers > 1
            else "mode: sequential; the times are per call")


class _Crew:
    """One Service per thread behind the main one. A call of the recall keeps the state of that call on the Service — the
    expansion of the question, the last embedder and its pause, the note of a fallback, the reranker with its own fallback
    — and one shared Service would mix the questions of parallel threads. Every Service reads the graph the main one has
    just rebuilt and stays on it (ensure_fresh is off, as the eval pins it); the cache of the question vectors is one
    dictionary for all of them: the same question meets one and the same vector in any thread."""

    def __init__(self, main: core.Service, settings: dict, workers: int):
        self._local = threading.local()
        self._local.svc = main                 # the thread of the run: the Service it has built itself
        self._make = lambda: core.Service(settings=dict(settings), init_db=False)   # no schema: the main one has made it
        self.workers = max(1, int(workers))
        self.qvec = core.QuestionVectors()    # the vectors of the questions: one cache for all the threads (see core.QuestionVectors)
        main._qvec = self.qvec

    def get(self) -> core.Service:
        svc = getattr(self._local, "svc", None)
        if svc is None:
            svc = self._local.svc = self._make()
            svc.ensure_fresh = lambda: False    # one graph for the whole run: never rebuilt from a worker
            svc._qvec = self.qvec
        return svc

    def one(self, cli: list, row: Row) -> dict:
        try:
            return channels(self.get(), cli, row.q, row.id)
        except Broken as e:
            raise Broken(f"{row.id}: {e}") from None

    def measure(self, items: list, cli: list):
        """(row, negative, the channels of the question) for every item, in the order of ``items``; the Broken of the first
        failed question (by that order) ends the stream — the questions before it are measured, those after it are not,
        as the sequential loop did. With one worker every call runs right here, in the former order."""
        if self.workers <= 1:
            for row, negative in items:
                yield row, negative, self.one(cli, row)
            return
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="lim-eval") as pool:
            futures = [pool.submit(self.one, cli, row) for row, _negative in items]
            try:
                for (row, negative), future in zip(items, futures):
                    yield row, negative, future.result()
            finally:
                for future in futures:         # a Broken ended the stream: what has not started is cancelled, what runs ends by itself
                    future.cancel()


def _state() -> dict:
    return {"broken": [], "regress": [], "rows": [], "negs": [], "qrows": [], "nrows": [], "known": set(), "workers": workers_count(),
            "tally": {c: [0, 0] for c in REPORTED},
            "tally_all": {c: [0, 0] for c in REPORTED},
            "by_type": {t: {c: [0, 0] for c in REPORTED} for t in TYPES},
            "misses": {c: [] for c in REPORTED}, "misses_all": {c: [] for c in REPORTED},
            "timing": {c: [] for c in REPORTED}, "detail": {},
            "false": [], "false_detail": {}, "rep": None, "degraded": {},
            "measured": False, "baseline_ok": True, "base": {}, "q_ids": [], "n_ids": [], "retired": 0,
            "has_ref": False, "has_replay_ref": False, "has_known_ref": False}


def _measure(a: argparse.Namespace) -> dict:
    """Steps 1–5 of the run. Anything unexpected propagates to the safety net of ``run``."""
    st = _state()
    broken, regress = st["broken"], st["regress"]
    rows, negs = st["rows"], st["negs"]
    tally, tally_all, by_type = st["tally"], st["tally_all"], st["by_type"]
    misses, misses_all, timing, detail = st["misses"], st["misses_all"], st["timing"], st["detail"]
    false, false_detail, qrows, nrows = st["false"], st["false_detail"], st["qrows"], st["nrows"]

    # 1. question sets and the reference of the previous run
    bpath = Path(a.baseline)
    if not inside_eval(bpath):
        broken.append(f"--baseline — only a path inside the eval/ directory, got: {a.baseline}")
        st["baseline_ok"] = False
    baseline = None
    if st["baseline_ok"]:
        try:
            baseline = load_baseline(bpath)
        except Broken as e:
            broken.append(str(e))
            st["baseline_ok"] = False
    for path, negative in ((Path(a.questions), False), (Path(a.negatives), True)):
        try:
            got = load(path, negative)
        except Broken as e:
            broken.append(str(e))
        else:
            if negative:
                negs.extend(got)
            else:
                rows.extend(got)
    known = {r.id for r in rows if KNOWN_MARK in r.comment}
    st["known"] = known
    base = dict(baseline) if (st["baseline_ok"] and baseline) else {}
    st["base"] = base
    st["has_ref"] = isinstance(base.get("misses"), dict)
    st["has_replay_ref"] = isinstance(base.get("replay_misses"), list)
    st["has_known_ref"] = isinstance(base.get("known_misses"), list)
    st["q_ids"], st["n_ids"] = sorted(r.id for r in rows), sorted(r.id for r in negs)
    # the sets against the reference: a disappeared id or fewer negatives is a truncated set
    if rows and isinstance(base.get("question_ids"), list):
        gone = [i for i in base["question_ids"] if i not in set(st["q_ids"])]
        if gone:
            broken.append("the set is truncated: the questions of the reference disappeared: " + ", ".join(map(str, gone)))
    elif rows and isinstance(base.get("questions"), int) and len(rows) < base["questions"]:
        broken.append(f"questions {len(rows)} — fewer than recorded in baseline.json ({base['questions']})")
    if negs and isinstance(base.get("negative_ids"), list):
        gone = [i for i in base["negative_ids"] if i not in set(st["n_ids"])]
        if gone:
            broken.append("the set is truncated: the negative questions of the reference disappeared: " + ", ".join(map(str, gone)))
    elif negs and isinstance(base.get("negatives"), int) and len(negs) < base["negatives"]:
        broken.append(f"negatives {len(negs)} — fewer than recorded in baseline.json ({base['negatives']})")
    if rows and len(known) > MAX_KNOWN_MISS_SHARE * len(rows):
        broken.append(f"the set has burned out: known misses {len(known)} of {len(rows)} "
                      f"({100 * len(known) / len(rows):.0f}%) more than {100 * MAX_KNOWN_MISS_SHARE:.0f}%")

    # 2–5. the working code, the measurement, the replay, the regressions
    if not broken:
        cli = shlex.split(os.environ.get("LIM_QMD_CLI") or "qmd")
        any_docs = False
        try:
            settings = embedding_pair()
            if len(cli) == 1:
                settings["qmd_cli"] = cli[0]     # the working code searches documents with the same qmd
            svc = core.Service(settings=settings)
            for key, label in (("facts_db", "memory_store.db"), ("state_db", "state.db")):
                c = core._ro(svc.p[key])
                try:      # a file that is not a database answers only on a real read
                    unreadable = c is None or c.execute("select count(*) from sqlite_master").fetchone() is None
                except Exception:  # noqa: BLE001
                    unreadable = True
                finally:
                    if c is not None:
                        c.close()
                if unreadable:
                    broken.append(f"the base did not open or does not read: {label} ({svc.p[key]})")
            if not broken:
                svc.rebuild()                        # one fresh graph for the whole run
                svc.ensure_fresh = lambda: False     # pin it: every question is measured on the same graph
                st["measured"] = True
                crew = _Crew(svc, settings, st["workers"])      # the questions run through a pool of threads, one Service per thread
                try:
                    for row, negative, ch in crew.measure([(r, False) for r in rows] + [(r, True) for r in negs], cli):
                        any_docs = any_docs or bool(ch["docs_raw"])     # before the floor: an empty top-k is a result, not a silent index
                        st["retired"] += len(ch["docs_retired"]) + len(ch["assoc_retired"])   # retired records of the qmd channel and of the assoc seeds/results: their own list
                        for c, t in ch["times"].items():
                            timing[c].append(t)
                        detail[row.id] = {"route": [ch["route"][0], list(ch["route"][1])], "collections": ch["collections"],
                                          "docs": ch["docs"], "times": {"assoc": round(ch["times"]["assoc_all"], 3),
                                                                        "qmd": round(ch["times"]["qmd"], 3)}}
                        if ch.get("degraded"):
                            st["degraded"][row.id] = list(ch["degraded"])    # a channel answered partly (another scale): said in the report, never a broken run
                        if negative:
                            bad = [c for c in CHANNELS if false_hit(svc, row, c, ch)]
                            if bad:
                                false.append(row.id)
                                false_detail[row.id] = bad
                            nrows.append((row, bad))
                            continue
                        res = {"assoc_seeds": hit(row.expect, ch["assoc_seeds"], ch["docs"]),
                               "assoc_all": hit(row.expect, ch["assoc_all"], ch["docs"]),
                               "qmd": hit(row.expect, set(), ch["docs"], "qmd"),
                               BM25: hit(row.expect, set(), ch["bm25"], BM25)}
                        res_all = {"assoc_seeds": hit_all(row.expect, ch["assoc_seeds"], ch["docs"], "assoc_seeds"),
                                   "assoc_all": hit_all(row.expect, ch["assoc_all"], ch["docs"], "assoc_all"),
                                   "qmd": hit_all(row.expect, set(), ch["docs"], "qmd"),
                                   BM25: hit_all(row.expect, set(), ch["bm25"], BM25)}
                        detail[row.id]["all"] = res_all
                        is_known = row.id in known
                        qrows.append((row, res, res_all, is_known))
                        if not is_known:
                            for c, ok in res.items():
                                tally[c][1] += 1
                                tally[c][0] += int(ok)
                                tally_all[c][1] += 1
                                tally_all[c][0] += int(res_all[c])
                                by_type[row.qtype][c][1] += 1
                                by_type[row.qtype][c][0] += int(ok)
                                if not ok:
                                    misses[c].append(row.id)
                                if not res_all[c]:
                                    misses_all[c].append(row.id)
                except Broken as e:
                    broken.append(str(e))           # the first failed question by the order of the set; the questions before it are measured
                if not broken and not any_docs and (rows or negs):
                    broken.append("qmd is empty on every question — the index is empty, the collections are gone or the search is silent")
                if not broken and a.replay and a.replay > 0:
                    replay = load_replay()
                    try:
                        st["rep"] = replay.run_replay(svc, cli, a.replay, channels, hit, K)
                    except (Broken, replay.ReplayError) as e:
                        broken.append(f"the turn replay: {e}")
            if st["measured"] and not broken:
                if false:
                    regress.append("false positives: " + "; ".join("%s (%s)" % (i, "+".join(false_detail[i])) for i in false))
                if st["has_ref"]:
                    for c in CHANNELS:
                        new = sorted(set(misses[c]) - set(base["misses"].get(c) or []))
                        if new:
                            regress.append(f"a new miss, {c}: {', '.join(new)}")
                if st["has_known_ref"]:
                    added = sorted(known - set(base["known_misses"]))
                    if added:
                        regress.append("an added known miss: " + ", ".join(added))
                if st["rep"] is not None and st["has_replay_ref"]:
                    new_replay = sorted(set(st["rep"]["misses"]) - set(base["replay_misses"]))
                    if new_replay:
                        regress.append("a replay failure: " + ", ".join("fact:%s" % x for x in new_replay))
        except Exception as e:  # noqa: BLE001 — a crash is a broken measurement, never a bare traceback
            broken.append(f"an unexpected crash: {type(e).__name__}: {e}")
            st["rep"] = None
    return st


def run(a: argparse.Namespace) -> int:
    started = time.strftime("%Y-%m-%d %H:%M:%S")
    try:
        st = _measure(a)
    except Exception as e:  # noqa: BLE001 — the safety net: whatever escaped, the measurement is broken
        st = _state()
        st["baseline_ok"] = False
        st["broken"].append(f"an unexpected crash: {type(e).__name__}: {e}")
    broken, regress = st["broken"], st["regress"]
    code = 2 if broken else (1 if regress else 0)
    ok = st["measured"] and not broken
    base = st["base"] if st["baseline_ok"] else {}
    rows, negs, known, rep = st["rows"], st["negs"], st["known"], st["rep"]
    tally, by_type, misses = st["tally"], st["by_type"], st["misses"]
    tally_all, misses_all, timing, detail = st["tally_all"], st["misses_all"], st["timing"], st["detail"]
    false, false_detail = st["false"], st["false_detail"]
    qrows, nrows = st["qrows"], st["nrows"]
    doc = documentary_tally(qrows)      # the documentary line: the qmd channel over the documentary questions

    # 6. history of runs and free-form notes: a hand-written note is not a run and stays outside the checksum
    hist, notes = [], [dict(n) for n in base.get("notes") or [] if isinstance(n, dict)]
    for h in base.get("history") or []:
        if isinstance(h.get("code"), int) and not isinstance(h.get("code"), bool):
            hist.append(h)
        else:
            notes.append({"at": str(h.get("at") or ""),
                          "text": "of %s: assoc %s/%s, qmd %s" % (h.get("questions"), h.get("assoc_seeds"), h.get("assoc_all"), h.get("qmd"))
                                   + (" — " + str(h["note"]) if h.get("note") else "")})
    hist.append({"at": started, "code": code, "questions": len(rows) if ok else None,
                 "assoc_seeds": tally["assoc_seeds"][0] if ok else None,
                 "assoc_all": tally["assoc_all"][0] if ok else None, "qmd": tally["qmd"][0] if ok else None,
                 "false": len(false) if ok else None,
                 "replay": "%d/%d" % (len(rep["rows"]) - len(rep["misses"]), len(rep["rows"])) if (ok and rep) else None})

    payload, bpath = None, Path(a.baseline)
    if st["baseline_ok"] and code != 2:
        base["known_misses"] = sorted(known)
        base.update({"questions": len(rows), "negatives": len(negs),
                     "question_ids": st["q_ids"], "negative_ids": st["n_ids"]})
        if code == 0 or not st["has_ref"]:
            base.update({"updated_at": started, "misses": {c: misses[c] for c in CHANNELS}, "false_positives": false})
        if rep is not None and (code == 0 or not st["has_replay_ref"]):
            base["replay_misses"] = sorted(rep["misses"])
        base.update({"format": BASELINE_FORMAT, "checksum": reference_digest(base),
                     "last": {"at": started, "code": code}, "history": hist[-HISTORY_MAX:], "notes": notes})
        try:
            payload = json.dumps(base, ensure_ascii=False, indent=1) + "\n"
        except (TypeError, ValueError) as e:
            broken.append(f"the reference does not serialize: {e}")
            code = 2
            payload = None

    # 7. report
    retired_line = (f"Retired records (left the top-{K} for a separate list — the document channel and the seeds/results of assoc; "
                    f"never a hit or a false hit): {st['retired']}.")
    degraded_line = (f"questions answered on the fallback scale (degraded): {len(st['degraded'])}"      # the questions a channel answered partly: counted apart, with their ids
                     + (": " + ", ".join(f"{i} ({'+'.join(str(m).partition(':')[0] for m in marks)})" for i, marks in sorted(st["degraded"].items()))
                        if st["degraded"] else "") + ".")

    def render() -> str:
        known_line = (f"Known misses: {len(known)} of {len(rows)} (the norm — not above {round(100 * MAX_KNOWN_MISS_SHARE)}%): "
                      + (", ".join(sorted(known)) or "none") + ".")
        false_line = (f"False positives: {len(false)} (the norm — 0)"
                      + (": " + "; ".join("%s (%s)" % (i, "+".join(false_detail[i])) for i in false) if false else "") + ".")
        md = ["# Recall measurement", "", f"Run: {started}. Exit code: **{code} — {VERDICT[code]}**.", mode_line(st["workers"]), ""]
        md += [f"- BROKEN MEASUREMENT: {s}" for s in broken] + [f"- REGRESSION: {s}" for s in regress]
        if ok:
            md += ["", f"Questions: {len(rows)}, negative: {len(negs)}; hit@{K} without the known misses and {RECALL_ALL} — "
                   f"every expectation of the question in the top-{K}, not any one (for qmd and {BM25} — without fact:, facts are outside qmd):", ""]
            md += channel_table(tally, tally_all, doc)
            md += [""] + channel_notes()
            md += ["", known_line, "", false_line, "", degraded_line, "", retired_line, "", replay_summary(rep, a.replay), ""]
            md += [f"By type (hit@{K}; the share ± the half-width of its 95% interval, as in the channel table):", "",
                   "| Type | Questions | assoc (direct) | assoc (all) | qmd |", "|---|---|---|---|---|"]
            md += [f"| {t} | {d['assoc_seeds'][1]} | {share(d['assoc_seeds'][0], d['assoc_seeds'][1])} | "
                   f"{share(d['assoc_all'][0], d['assoc_all'][1])} | {share(d['qmd'][0], d['qmd'][1])} |" for t, d in by_type.items()]
            md += [""] + misses_lines(misses, detail, doc) + [""] + timing_table(timing)
        if REVIEW_NOTES.is_file():
            extra = REVIEW_NOTES.read_text(encoding="utf-8").strip()
            if extra:
                md += ["", extra, ""]
        if hist:
            md += ["", "## Neighbouring runs", "",
                   "| Time | Code | Questions | assoc (direct) | assoc (all) | qmd | false | replay |", "|---|---|---|---|---|---|---|---|"]
            keys = ("at", "code", "questions", "assoc_seeds", "assoc_all", "qmd", "false", "replay")
            for h in reversed(hist[-8:]):
                md.append("| " + " | ".join("—" if h.get(k) is None else str(h.get(k)) for k in keys) + " |")
        if notes:
            md += ["", "Notes (not the reference, not covered by the checksum):", ""]
            md += [f"- {n.get('at')}: {n.get('text')}" for n in notes]
        if qrows:
            md += ["", "## Questions", "",
                   f"✓ — hit@{K} and every expectation; «✓, not all» — hit@{K}, but not every expectation is in the top-{K}; ✗ — a miss.", "",
                   "| id | type | question | expectation | assoc (direct) | assoc (all) | qmd | comment |", "|---|---|---|---|---|---|---|---|"]
            for row, res, res_all, is_known in qrows:
                md.append(f"| {row.id} | {row.qtype} | {cell(row.q, 60)} | {cell('; '.join(row.expect), 50)} | "
                          f"{mark_all(res['assoc_seeds'], res_all['assoc_seeds'])} | {mark_all(res['assoc_all'], res_all['assoc_all'])} | "
                          f"{mark_all(res['qmd'], res_all['qmd'])} | "
                          f"{'_known miss_ — ' if is_known else ''}{cell(row.comment, 60)} |")
        if nrows:
            md += ["", "## Negative questions (false — a fact or a note appeared in the top-5)", "",
                   "| id | question | assoc (direct) | assoc (all) | qmd | comment |", "|---|---|---|---|---|---|"]
            for row, bad in nrows:
                md.append(f"| {row.id} | {cell(row.q, 60)} | {'false' if 'assoc_seeds' in bad else '—'} | "
                          f"{'false' if 'assoc_all' in bad else '—'} | {'false' if 'qmd' in bad else '—'} | {cell(row.comment, 70)} |")
        if rep and (rep["rows"] or rep["alien_turns"]):
            md += ["", "## Turn replay", "", replay_summary(rep, a.replay), "",
                   "| fact | user turns before the record | assoc (direct) | assoc (all) |", "|---|---|---|---|"]
            md += [f"| fact:{r['fact_id']} | {r['msgs']} | {mark(r['assoc_seeds'])} | {mark(r['assoc_all'])} |" for r in rep["rows"]]
        return "\n".join(md) + "\n"

    def emit() -> None:
        nonlocal code
        try:
            Path(a.report).write_text(render(), encoding="utf-8")
        except OSError as e:
            broken.append(f"the report was not written ({a.report}): {e}")
            code = 2

    emit()
    if payload is not None:
        try:
            tmp = bpath.with_name(bpath.name + ".tmp")
            tmp.write_text(payload, encoding="utf-8")
            os.replace(tmp, bpath)
        except OSError as e:
            broken.append(f"baseline.json was not written: {e}")
            code = 2
            emit()

    head = []
    if ok:
        head.append(f"Questions: {len(rows)}, negative: {len(negs)}; hit@{K} without the known misses and {RECALL_ALL} (every expectation in the top-{K}):")
        head += channel_table(tally, tally_all, doc)
        head += [""] + channel_notes()
        head += ["", f"Known misses: {len(known)} of {len(rows)}; false positives: {len(false)} (the norm — 0).", ""]
        head += [retired_line, degraded_line, ""]
        head += misses_lines(misses, detail, doc)[:3] + [""]
        head += timing_table(timing) + [""]
        head.append(replay_summary(rep, a.replay))

    def type_entry(v: list) -> dict:
        """One line of by_type in --json: hit, of and the half-width of its 95% interval."""
        return {"hit": v[0], "of": v[1], "interval_pp": half_width(*v)}

    out = {"code": code, "at": started, "hit_at_k": K, "questions": len(rows), "negatives": len(negs),
           "known_misses": sorted(known), "question_ids": st["q_ids"], "negative_ids": st["n_ids"],
           "reference": st["has_ref"], "replay_reference": st["has_replay_ref"],
           "hits": {c: {"hit": tally[c][0], "of": tally[c][1]} for c in CHANNELS} if ok else None,
           "recall_all_at_k": K,
           "recall_all": {c: {"hit": tally_all[c][0], "of": tally_all[c][1]} for c in CHANNELS} if ok else None,
           "recall_all_misses": {c: misses_all[c] for c in CHANNELS} if ok else None,
           "interval_pp": {"hit": {c: half_width(*tally[c]) for c in CHANNELS},
                           "recall_all": {c: half_width(*tally_all[c]) for c in CHANNELS},
                           "documentary": {"hit": half_width(doc["hit"], doc["of"]),
                                           "recall_all": half_width(doc["all"], doc["of"])}} if ok else None,
           "documentary": {"ids": doc["ids"], "hit": doc["hit"], "of": doc["of"], "recall_all": doc["all"],
                           "misses": doc["misses"], "recall_all_misses": doc["misses_all"]} if ok else None,
           "by_type": {t: {c: type_entry(d[c]) for c in CHANNELS} for t, d in by_type.items()} if ok else None,
           "misses": {c: misses[c] for c in CHANNELS} if ok else None,
           "false_positives": false if ok else None, "false_channels": false_detail if ok else None,
           "retired": st["retired"] if ok else None,
           "degraded": st["degraded"] if ok else None,      # {id: [the marks of the channels that answered partly]}
           "routes": {rid: {"type": d["route"][0], "sections": d["route"][1], "collections": d["collections"]}
                      for rid, d in detail.items()} if ok else None,
           "timing": {"of": len(timing["qmd"]),
                      "channels": {c: timing_stats(timing[c]) for c in CHANNELS},
                      "per_question": {rid: d["times"] for rid, d in detail.items()}} if ok else None,
           # the bm25 baseline — a reference line: apart from the objects of the evaluated channels, of the same shape
           "baseline": {"channel": BM25, "hit": tally[BM25][0], "of": tally[BM25][1],
                        "recall_all": {"hit": tally_all[BM25][0], "of": tally_all[BM25][1]},
                        "misses": misses[BM25], "recall_all_misses": misses_all[BM25],
                        "interval_pp": {"hit": half_width(*tally[BM25]), "recall_all": half_width(*tally_all[BM25])},
                        "by_type": {t: type_entry(d[BM25]) for t, d in by_type.items()},
                        "timing": timing_stats(timing[BM25])} if ok else None,
           "replay": rep if (ok and rep) else None,
           "broken": broken, "regressions": regress, "notes": notes,
           "report": str(a.report), "baseline_path": str(a.baseline)}
    if a.json:
        print(json.dumps(out, ensure_ascii=False))
    else:
        print()
        for line in head:
            print(line)
        for s in broken:
            print(f"BROKEN MEASUREMENT: {s}")
        for s in regress:
            print(f"REGRESSION: {s}")
        print(f"Exit code {code} — {VERDICT[code]}. Report: {a.report}")
    return code


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="eval.sh", description="The recall measurement with an exit code.")
    ap.add_argument("--questions", default=str(HERE / "questions.tsv"))
    ap.add_argument("--negatives", default=str(HERE / "negatives.tsv"))
    ap.add_argument("--baseline", default=str(HERE / "baseline.json"))
    ap.add_argument("--report", default=str(HERE / "eval-report.md"))
    ap.add_argument("--replay", type=int, default=0, metavar="N",
                    help="replay at most N real turns and N turns without a record")
    ap.add_argument("--json", action="store_true", help="print the result as JSON instead of the table")
    a = ap.parse_args(argv)
    try:
        return run(a)
    except Exception as e:  # noqa: BLE001 — never a bare traceback: whatever escaped is a broken measurement
        print(f"BROKEN MEASUREMENT: an unexpected crash: {type(e).__name__}: {e}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
