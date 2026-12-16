"""Recall measurement for the memory stack: exit code, negative questions, replay of real turns.

questions.tsv — one question per line:
    id <TAB> question <TAB> expected (;-separated) <TAB> comment <TAB> type
  expectation: ``note:<notes collection file stem without .md>``, ``fact:<id>`` or ``doc:<collection>/<path>``;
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

Channels: assoc_seeds (direct hits of assoc_recall), assoc_all (seeds + graph results), qmd (qmd search top-k
under the shared relevance floor: up to 20 BM25 candidates, scored by the reranker of limgraph.relevance — the
question against title + the first 600 characters of the document —, those below the document floor of
~/.hermes/lim-graph/relevance.json (default 0.30) dropped, then the top-5 of the survivors in native order;
the expression, the pool and the texts are those of limgraph.docs — the same code as the document search).
A retired document of that top-5 (relevance.doc_status: a retired marker in the head of the document or a
removed/ path) leaves it for the separate list, is counted in the report and is never a hit or a false hit;
core.recall keeps such documents in ``retired`` for the assoc channels as well — the report counts both.
A question counts as hit when any expectation appears in the top-k of a channel. Known misses are reported
separately so that a new miss stands out.

Usage: sh eval.sh [--replay N] [--json]
Exit code 0 — passed; 1 — regression: a new miss, a false positive, a replay failure, an added known miss;
2 — broken measurement: a channel fell or the run crashed, qmd returned an error or nothing at all (no BM25
candidate on any question), the reranker did not answer — on the qmd channel, or on the batch of the recall
(the assoc channels came back unfiltered: «recall without the floor») —, a database did not open, the set is
truncated against the reference (a reference id disappeared, fewer negatives), the reference was hand-edited or
is not of the expected kind, known misses above a third of the set.
Nothing is saved into baseline.json on exit code 2.
The result sets of the reference are rewritten only by a passing run (or by the first run, which sets them),
so a regression does not dissolve by re-running. The known misses and the ids of the sets are refreshed by
every unbroken run; every added known-miss mark is reported once as a regression.

The working code is loaded in this process exactly as before: limgraph.core.Service and the qmd CLI.
Environment for tests: HERMES_HOME (core), LIM_QMD_CLI (qmd command), LIM_EVAL_EMBEDDING_URL.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import importlib.util
import json
import os
import shlex
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from limgraph import core, relevance  # noqa: E402
from limgraph import docs as doclib  # noqa: E402

K = 5
QMD_POOL = doclib.POOL       # BM25 candidates of the qmd channel before the relevance floor, as measured
DOC_CHARS = doclib.DOC_CHARS  # the reranker reads title + this many characters of the document, as measured
CHANNELS = ("assoc_seeds", "assoc_all", "qmd")
TYPES = ("fact", "temporal", "updated", "preference", "decision", "environment")
MAX_KNOWN_MISS_SHARE = 0.34      # above it the set has burned out
HISTORY_MAX = 20
BASELINE_FORMAT = 2
# What makes the reference: a checksum over these fields shows a hand edit.
HASHED = ("misses", "false_positives", "replay_misses", "known_misses", "question_ids", "negative_ids",
          "questions", "negatives")
SHAPES = {"misses": dict, "false_positives": list, "replay_misses": list, "known_misses": list,
          "question_ids": list, "negative_ids": list, "questions": int, "negatives": int, "notes": list}
KNOWN_MARK = "known miss"        # a comment with it takes the question out of the tally
NOTE_COLLECTION = core.DEFAULTS["note_collection"]   # a ``note:<stem>`` expectation is <collection>/<stem>.md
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


def qmd_hits(cli: list, expr: str, coll: str, n: int) -> list[dict]:
    """``qmd search --format json`` through the shared limgraph.docs.search: the hits as qmd prints them
    (file qmd://<collection>/<path>, title, …). Raises Broken when qmd fails: an error is not an empty result."""
    try:
        return doclib.search(cli, expr, coll, n)
    except doclib.QmdUnavailable as e:
        raise Broken(str(e)) from e


def doc_texts(docs: dict) -> dict:
    """The document the reranker scores — limgraph.docs.texts, the same code as core.Service._recall_texts and
    the document search: title + the first DOC_CHARS characters of the body, read from the qmd index (read-only); the status
    of the document is read from the same text. ``docs``: {path: title from the hit}; a document the index does
    not know keeps its title. Raises Broken when the index does not open: without the texts neither the floor
    nor the status can be applied."""
    try:
        return doclib.texts(docs)
    except doclib.IndexUnavailable as e:
        raise Broken(str(e)) from e


def _qmd_filter() -> "relevance.RelevanceFilter":
    """The floor of the working recall (limgraph.relevance): the reranker client and the document floor of the
    shared configuration (~/.hermes/lim-graph/relevance.json, default 0.30). Tests substitute it."""
    return relevance.RelevanceFilter()


def qmd(q: str, k: int, cli: list, flt=None, collections=None) -> tuple:
    """qmd BM25 the way assoc_recall uses it (the FTS5 expression of core.py in every collection of
    ``doc_collections`` — limgraph.docs.candidates, the same pool as the document search), then the shared
    relevance floor: the candidates in native order are scored by the reranker (query — the question; document —
    title + the first DOC_CHARS characters), those below the document floor of the shared configuration are dropped
    and the top-k is taken from the survivors in native order, so the next survivor takes a freed place. A retired
    document of that top-k (relevance.doc_status) leaves it for the separate list. Returns (top-k of the survivors
    without the retired, candidates before the floor, retired documents of the top-k).
    Raises Broken when qmd fails or the reranker does not answer: an error is not an empty result."""
    pool = doclib.candidates(cli, q, collections=collections)
    texts = doc_texts(pool)
    f = flt if flt is not None else _qmd_filter()
    res = f.apply(q, {"seeds": [], "results": list(pool)}, lambda n: "doc", texts.get, {"seeds": 0, "results": k, "sessions": 0})
    if res["status"] == relevance.STATUS_UNAVAILABLE:
        raise Broken(f"the qmd channel: {res['warning']}")
    kept, retired, _ = relevance.split_status(res["results"], texts.get, lambda p: p, getattr(f, "markers", None))
    return kept, len(pool), retired


def channels(svc, cli: list, q: str, label: str) -> dict:
    """Top-k of every channel for one query. Raises Broken when a channel falls."""
    try:
        r = svc.recall(q, limit=K, depth=3)
    except Exception as e:  # noqa: BLE001 — any crash of the working code breaks the measurement
        raise Broken(f"assoc_recall fell ({label}): {type(e).__name__}: {e}") from e
    if not isinstance(r, dict) or r.get("error"):
        detail = r.get("error") if isinstance(r, dict) else repr(r)
        raise Broken(f"assoc_recall returned an error ({label}): {detail}")
    notes = r.get("notes") or []
    if any("meaning search unavailable" in n for n in notes):
        raise Broken(f"the meaning search is unavailable ({label}): the embedding endpoint did not answer")
    if any("qmd unavailable" in n for n in notes):
        raise Broken(f"assoc_recall without documents ({label}): qmd unavailable")
    if r.get("relevance_filter") == relevance.STATUS_UNAVAILABLE:   # only the batch of the recall may fail: the qmd channel below would still pass
        raise Broken(f"recall without the floor ({label}): {r.get('warning') or 'relevance not assessed'}")
    seeds = [n for _, n in r.get("seeds") or []]
    results = [x["node"] for x in r.get("results") or []]
    docs, docs_raw, docs_retired = qmd(q, K, cli, collections=svc.s.get("doc_collections"))  # the BM25 top-k under the shared relevance floor, retired apart
    return {"seeds": seeds, "results": results, "docs": docs, "docs_raw": docs_raw, "docs_retired": docs_retired,
            "assoc_retired": r.get("retired") or [], "assoc_seeds": set(seeds), "assoc_all": set(seeds) | set(results)}


def hit(expect: list, nodes: set, docs: list) -> bool:
    for e in expect:
        if e.startswith("fact:") and e in nodes:
            return True
        if e.startswith("note:") and (f"doc:{NOTE_COLLECTION}/{e[5:]}.md" in nodes or f"{NOTE_COLLECTION}/{e[5:]}.md" in docs):
            return True
        if e.startswith("doc:") and (e[4:] in docs or e in nodes or any(d.startswith(e[4:]) for d in docs)):
            return True
    return False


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


def cell(text: str, width: int) -> str:
    return (text or "")[:width].replace("|", "/").replace("\n", " ")


def mark(ok: bool) -> str:
    return "✓" if ok else "✗"


def replay_summary(rep, limit: int) -> str:
    if rep is None:
        return "The turn replay was not run (without --replay N)." if not limit else "The turn replay was not completed."
    text = (f"Turn replay (--replay {rep['limit']}): facts with a source session {rep['facts_with_session']}, "
            f"fit for the replay {rep['turns']}; of {len(rep['rows'])} run, {len(rep['rows']) - len(rep['misses'])} are recalled "
            f"(direct hits: {rep['hit_seeds']}); "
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


def _state() -> dict:
    return {"broken": [], "regress": [], "rows": [], "negs": [], "qrows": [], "nrows": [], "known": set(),
            "tally": {c: [0, 0] for c in CHANNELS},
            "by_type": {t: {c: [0, 0] for c in CHANNELS} for t in TYPES},
            "misses": {c: [] for c in CHANNELS}, "false": [], "false_detail": {}, "rep": None,
            "measured": False, "baseline_ok": True, "base": {}, "q_ids": [], "n_ids": [], "retired": 0,
            "has_ref": False, "has_replay_ref": False, "has_known_ref": False}


def _measure(a: argparse.Namespace) -> dict:
    """Steps 1–5 of the run. Anything unexpected propagates to the safety net of ``run``."""
    st = _state()
    broken, regress = st["broken"], st["regress"]
    rows, negs = st["rows"], st["negs"]
    tally, by_type, misses = st["tally"], st["by_type"], st["misses"]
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
            settings = {"embedding_url": os.environ["LIM_EVAL_EMBEDDING_URL"]} if os.environ.get("LIM_EVAL_EMBEDDING_URL") else {}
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
                for row, negative in [(r, False) for r in rows] + [(r, True) for r in negs]:
                    try:
                        ch = channels(svc, cli, row.q, row.id)
                    except Broken as e:
                        broken.append(f"{row.id}: {e}")
                        break
                    any_docs = any_docs or bool(ch["docs_raw"])     # before the floor: an empty top-k is a result, not a silent index
                    st["retired"] += len(ch["docs_retired"]) + len(ch["assoc_retired"])   # retired records of the qmd channel and of the assoc seeds/results: their own list
                    if negative:
                        bad = [c for c in CHANNELS if false_hit(svc, row, c, ch)]
                        if bad:
                            false.append(row.id)
                            false_detail[row.id] = bad
                        nrows.append((row, bad))
                        continue
                    res = {"assoc_seeds": hit(row.expect, ch["assoc_seeds"], ch["docs"]),
                           "assoc_all": hit(row.expect, ch["assoc_all"], ch["docs"]),
                           "qmd": hit(row.expect, set(), ch["docs"])}
                    is_known = row.id in known
                    qrows.append((row, res, is_known))
                    if not is_known:
                        for c, ok in res.items():
                            tally[c][1] += 1
                            tally[c][0] += int(ok)
                            by_type[row.qtype][c][1] += 1
                            by_type[row.qtype][c][0] += int(ok)
                            if not ok:
                                misses[c].append(row.id)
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
    false, false_detail = st["false"], st["false_detail"]
    qrows, nrows = st["qrows"], st["nrows"]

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
            base.update({"updated_at": started, "misses": misses, "false_positives": false})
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

    def render() -> str:
        known_line = (f"Known misses: {len(known)} of {len(rows)} (the norm — not above {round(100 * MAX_KNOWN_MISS_SHARE)}%): "
                      + (", ".join(sorted(known)) or "none") + ".")
        false_line = (f"False positives: {len(false)} (the norm — 0)"
                      + (": " + "; ".join("%s (%s)" % (i, "+".join(false_detail[i])) for i in false) if false else "") + ".")
        md = ["# Recall measurement", "", f"Run: {started}. Exit code: **{code} — {VERDICT[code]}**.", ""]
        md += [f"- BROKEN MEASUREMENT: {s}" for s in broken] + [f"- REGRESSION: {s}" for s in regress]
        if ok:
            md += ["", f"Questions: {len(rows)}, negative: {len(negs)}; hit@{K} without the known misses:", "",
                   "| Channel | Hits | Questions | Share |", "|---|---|---|---|"]
            md += [f"| {c} | {tally[c][0]} | {tally[c][1]} | {pct(tally[c][0], tally[c][1])} |" for c in CHANNELS]
            md += ["", known_line, "", false_line, "", retired_line, "", replay_summary(rep, a.replay), ""]
            md += [f"By type (hit@{K}):", "", "| Type | Questions | assoc (direct) | assoc (all) | qmd |", "|---|---|---|---|---|"]
            md += [f"| {t} | {d['assoc_seeds'][1]} | {pct(d['assoc_seeds'][0], d['assoc_seeds'][1])} | "
                   f"{pct(d['assoc_all'][0], d['assoc_all'][1])} | {pct(d['qmd'][0], d['qmd'][1])} |" for t, d in by_type.items()]
        if REVIEW_NOTES.is_file():
            extra = REVIEW_NOTES.read_text(encoding="utf-8").strip()
            if extra:
                md += ["", extra, ""]
        if hist:
            md += ["## Neighbouring runs", "",
                   "| Time | Code | Questions | assoc (direct) | assoc (all) | qmd | false | replay |", "|---|---|---|---|---|---|---|---|"]
            keys = ("at", "code", "questions", "assoc_seeds", "assoc_all", "qmd", "false", "replay")
            for h in reversed(hist[-8:]):
                md.append("| " + " | ".join("—" if h.get(k) is None else str(h.get(k)) for k in keys) + " |")
        if notes:
            md += ["", "Notes (not the reference, not covered by the checksum):", ""]
            md += [f"- {n.get('at')}: {n.get('text')}" for n in notes]
        if qrows:
            md += ["", "## Questions", "",
                   "| id | type | question | expectation | assoc (direct) | assoc (all) | qmd | comment |", "|---|---|---|---|---|---|---|---|"]
            for row, res, is_known in qrows:
                md.append(f"| {row.id} | {row.qtype} | {cell(row.q, 60)} | {cell('; '.join(row.expect), 50)} | "
                          f"{mark(res['assoc_seeds'])} | {mark(res['assoc_all'])} | {mark(res['qmd'])} | "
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
        head.append(f"Questions: {len(rows)}, negative: {len(negs)}; hit@{K} without the known misses:")
        head += ["| Channel | Hits | Questions | Share |", "|---|---|---|---|"]
        head += [f"| {c} | {tally[c][0]} | {tally[c][1]} | {pct(tally[c][0], tally[c][1])} |" for c in CHANNELS]
        head += ["", f"Known misses: {len(known)} of {len(rows)}; false positives: {len(false)} (the norm — 0).", ""]
        head += [retired_line, ""]
        head.append(replay_summary(rep, a.replay))
    out = {"code": code, "at": started, "hit_at_k": K, "questions": len(rows), "negatives": len(negs),
           "known_misses": sorted(known), "question_ids": st["q_ids"], "negative_ids": st["n_ids"],
           "reference": st["has_ref"], "replay_reference": st["has_replay_ref"],
           "hits": {c: {"hit": tally[c][0], "of": tally[c][1]} for c in CHANNELS} if ok else None,
           "by_type": {t: {c: {"hit": v[0], "of": v[1]} for c, v in d.items()} for t, d in by_type.items()} if ok else None,
           "misses": misses if ok else None, "false_positives": false if ok else None,
           "false_channels": false_detail if ok else None, "retired": st["retired"] if ok else None,
           "replay": rep if (ok and rep) else None,
           "broken": broken, "regressions": regress, "notes": notes,
           "report": str(a.report), "baseline": str(a.baseline)}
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
