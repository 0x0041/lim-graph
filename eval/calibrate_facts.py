#!/usr/bin/env python3
"""Calibration of the floor of the paraphrase channel of the facts — ``knn_para_min_cos`` — for the embedder that is active.

A floor belongs to one embedder and one memory: under another model the cosines lie elsewhere. The default is a starting
point; calibrate on your own data. Read-only: the questions of ``questions.tsv`` with
an expectation ``fact:<id>`` and the negatives of ``negatives.tsv`` are embedded through the plugin's Service (the active pair,
the fallback as in recall); the vectors of the facts come from the plugin's set of the model that answered
(``Service._fact_vectors``). Nothing is written and no threshold is changed: the table «threshold → hits / false» and a
suggestion are printed, the owner sets the value.

A hit at the threshold t: the expected fact is among the best ``knn_para_top`` facts by cosine to the question and its cosine
is ≥ t — as ``Service._seeds`` takes them. A false one: a negative — a question about what the memory does not hold — whose
best fact reaches t: the channel would add a fact to it.

The cloud is asked only with LIM_GRAPH_CLOUD=1 and its key (limgraph.secrets): the questions are then sent to it. Without
either the local pair alone is measured, and ``--dry-run`` makes no call at all. The measurement of the cloud set runs where the key is — inside the gateway, through ``run(limit, offset)``
— the same function a gateway tool can call; the key never appears in the output.

  python3 eval/calibrate_facts.py --dry-run --limit 5       # no call: the model, the set, the plan, the empty table
  python3 eval/calibrate_facts.py --model <local model>      # the local set through the local embedding endpoint
  python3 eval/calibrate_facts.py --json                     # the same as a dict
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sqlite3
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))          # the plugin's package: limgraph.core
from limgraph import core  # noqa: E402
from limgraph.secrets import cloud_allowed  # noqa: E402

QUESTIONS, NEGATIVES = HERE / "questions.tsv", HERE / "negatives.tsv"
GRID = (0.10, 0.90)                            # the thresholds of the table, by --step
CURRENT = "knn_para_min_cos"


def rows(path: Path) -> list:
    """The rows of a set file: the lines that are not comments."""
    with open(path, encoding="utf-8") as fh:
        return [r for r in csv.reader(fh, delimiter="\t") if r and not r[0].startswith("#") and len(r) > 1]


def expected_fact(expectation: str) -> int | None:
    """The ``fact:<id>`` of the expectation (the first of them, «;» separates several); None when the question expects no fact."""
    for part in re.split(r"[;,]", expectation or ""):
        m = re.fullmatch(r"\s*fact[:#](\d+)\s*", part)
        if m:
            return int(m.group(1))
    return None


def service(model: str | None = None) -> core.Service:
    """The Service of the plugin as a reader: the schema is not made, nothing is written. ``model`` names the set to measure:
    the local pair of the environment (LIM_EVAL_EMBEDDING_URL with LIM_EVAL_EMBEDDING_MODEL) or the cloud one; None — the local
    pair when it is set, else the cloud when it is allowed (LIM_GRAPH_CLOUD=1) and its key is there."""
    url, local = (os.environ.get("LIM_EVAL_EMBEDDING_" + k) or "" for k in ("URL", "MODEL"))
    if bool(url) != bool(local):
        raise ValueError("LIM_EVAL_EMBEDDING_URL and LIM_EVAL_EMBEDDING_MODEL are set together")
    cloud = core.DEFAULTS["cloud_embedding_model"]
    if model and model not in (cloud, local):
        raise ValueError(f"unknown model: {model} (known: {', '.join(m for m in (local, cloud) if m)})")
    if model == cloud and not cloud_allowed():
        raise ValueError("the cloud is off: LIM_GRAPH_CLOUD=1 allows it, and the questions are then sent to a third party")
    settings = {"embedding_url": url, "embedding_model": local} if url and model in (None, local) else {}
    return core.Service(settings=settings, init_db=False)


def _numpy():
    try:
        import numpy  # optional: the cosines of 4096 dimensions over a hundred facts
        return numpy
    except Exception:  # noqa: BLE001
        return None


def grid(step: float) -> list:
    n = int(round((GRID[1] - GRID[0]) / step))
    return [round(GRID[0] + i * step, 2) for i in range(n + 1)]


def run(limit: int | None = None, offset: int = 0, model: str | None = None, step: float = 0.05, dry_run: bool = False,
        questions: Path | None = None, negatives: Path | None = None) -> dict:
    """The measurement (or, with ``dry_run``, the plan without a single call) as a dict: the active model, its set of the
    facts' vectors, the table «threshold → hits / false», the suggestion and the rows behind them. Questions are taken from
    ``offset``, ``limit`` of them (None — all); every negative is measured each time, the table needs all of them."""
    svc = service(model)
    all_questions = [(r[0], r[1], expected_fact(r[2])) for r in rows(questions or QUESTIONS)]
    questions = [(qid, q, fid) for qid, q, fid in all_questions if fid is not None]
    negatives = [(r[0], r[1]) for r in rows(negatives or NEGATIVES)]
    window = questions[offset:] if limit is None else questions[offset:offset + max(0, int(limit))]
    active = str(svc._cfg("embedding_model"))
    f = core._ro(svc.p["facts_db"])
    try:
        have = svc._fact_vectors(f, active) if f is not None else {}
    finally:
        if f is not None:
            f.close()
    sizes = sorted({len(v) for v in have.values()})
    thresholds = grid(step)
    out: dict = {
        "model": active, "declared_dim": svc._number("embedding_dim", 0, None, whole=True),
        "set": {"vectors": len(have), "sizes": sizes, "current_facts": len(svc._current_facts())},
        "knn_para_top": svc._number("knn_para_top", core.DEFAULTS["knn_para_top"], None, whole=True),
        CURRENT: svc._number(CURRENT, core.DEFAULTS[CURRENT], None),
        "questions": {"with_fact": len(questions), "total": len(all_questions), "measured": len(window), "offset": offset, "limit": limit},
        "negatives": {"total": len(negatives)}, "dry_run": bool(dry_run), "error": None,
        "table": [[t, None, None, None] for t in thresholds], "suggestion": None,
        "rows": [], "negative_rows": [],
    }
    if dry_run:
        return out
    if not active:
        out["error"] = "no embedder: name a local one (LIM_EVAL_EMBEDDING_URL, LIM_EVAL_EMBEDDING_MODEL), or allow the cloud (LIM_GRAPH_CLOUD=1) with its key"
        return out
    if not have:
        out["error"] = f"the vectors of the facts ({active}) are not built — run reembed"
        return out
    np = _numpy()
    f = core._ro(svc.p["facts_db"])
    sets: dict[tuple, dict] = {}
    unanswered, other = 0, 0
    try:
        for qid, q, fid in window:
            qv = svc._embed(q)
            if qv is None:
                unanswered += 1
                out["rows"].append({"id": qid, "expected": fid, "cos_expected": None, "cos_best_other": None, "top": [], "note": "no answer"})
                continue
            made = getattr(svc, "_last_embed", None) or (None, 0)
            if made[0] != active:
                other += 1
                out["rows"].append({"id": qid, "expected": fid, "cos_expected": None, "cos_best_other": None, "top": [],
                                    "note": f"another model answered ({made[0]}): not counted"})
                continue
            vectors = sets.get(made) or sets.setdefault(made, svc._fact_vectors(f, made[0], made[1]))
            q = np.asarray(qv, dtype="float32") if np is not None else qv
            sims = sorted(((core._cos(q, v), fid2) for fid2, v in vectors.items()), reverse=True)
            top_k = int(out["knn_para_top"])
            out["rows"].append({"id": qid, "expected": fid,
                                "cos_expected": next((round(float(c), 4) for c, fid2 in sims if fid2 == fid), None),
                                "cos_best_other": round(float(next((c for c, fid2 in sims if fid2 != fid), 0.0)), 4),
                                "top": [fid2 for _c, fid2 in sims[:top_k]]})
        for xid, q in negatives:
            qv = svc._embed(q)
            if qv is None:
                unanswered += 1
                out["negative_rows"].append({"id": xid, "cos_best": None, "best": None, "note": "no answer"})
                continue
            made = getattr(svc, "_last_embed", None) or (None, 0)
            vectors = sets.get(made) or sets.setdefault(made, svc._fact_vectors(f, made[0], made[1]))
            qv = np.asarray(qv, dtype="float32") if np is not None else qv
            best = max(((core._cos(qv, v), fid2) for fid2, v in vectors.items()), default=(0.0, None))
            out["negative_rows"].append({"id": xid, "cos_best": round(float(best[0]), 4), "best": best[1]})
    finally:
        if f is not None:
            f.close()
    out["unanswered"], out["other_model"] = unanswered, other

    def tally(t: float) -> tuple:
        top_k = int(out["knn_para_top"])
        hits = sum(1 for r in out["rows"] if r["expected"] in r["top"][:top_k] and (r["cos_expected"] or -1.0) >= t)
        false = sum(1 for r in out["negative_rows"] if (r["cos_best"] or 0.0) >= t)
        return hits, false

    n_q, n_x = len(window), len(negatives)
    out["table"] = [[t, hits, false, round(100 * hits / n_q, 1) if n_q else None] for t in thresholds for hits, false in [tally(t)]]
    zero = [row for row in out["table"] if row[2] == 0]
    best_hits = max((row[1] for row in zero), default=0)
    if zero and n_q and best_hits:
        t = min(row[0] for row in zero if row[1] == best_hits)
        top_k = int(out["knn_para_top"])
        weakest = min((r["cos_expected"] for r in out["rows"] if r["expected"] in r["top"][:top_k] and (r["cos_expected"] or -1.0) >= t), default=None)
        strongest = max((r["cos_best"] for r in out["negative_rows"] if r["cos_best"] is not None), default=None)
        out["suggestion"] = {CURRENT: t, "hits": best_hits, "of": n_q, "false": 0, "of_negatives": n_x,
                             "weakest_hit": weakest, "strongest_false": strongest,
                             "margin": round(t - (strongest or 0.0), 4) if strongest is not None else None}
    elif n_q:
        least = min(row[2] for row in out["table"])
        out["suggestion"] = {CURRENT: None, "reason": (
            f"no threshold without false hits in the grid: the least is {least} of {n_x} at "
            + ", ".join(f"{row[0]:.2f}" for row in out["table"] if row[2] == least)) if least
            else "no threshold without false hits keeps a single hit: no expected fact reaches above the strongest false one"}
    if unanswered == n_q + n_x and (n_q or n_x):
        out["error"] = "no embedder answered"
    return out


def render(out: dict) -> str:
    """The measurement as text: the model, the set, the table, the suggestion, the rows."""
    q, x = out["questions"], out["negatives"]
    lines = ["Calibration of the floor of the paraphrase channel of the facts (knn_para_min_cos)" + (" — a plan without calls" if out["dry_run"] else ""),
             f"Model: {out['model']} (declared {out['declared_dim']}); vectors of facts in the set: {out['set']['vectors']} "
             f"(sizes {', '.join(str(s) for s in out['set']['sizes']) or '—'}; current facts {out['set']['current_facts']})",
             f"Questions with a fact:<id> expectation: {q['with_fact']} of {q['total']} (skipped without a fact: {q['total'] - q['with_fact']}); "
             f"negatives: {x['total']}; measured: {q['measured']} questions from {q['offset']}" + (f", limit {q['limit']}" if q["limit"] is not None else ""),
             f"Now: knn_para_top {out['knn_para_top']}, {CURRENT} {out[CURRENT]}"]
    if out["dry_run"]:
        lines.append("No call is made: the table is empty, no threshold is suggested.")
    lines += ["threshold  hits        false"]
    for t, hits, false, share in out["table"]:
        lines.append(f"{t:.2f}    " + ("—" if hits is None else f"{hits}/{q['measured']}  {share}%") + f"       " + ("—" if false is None else str(false)))
    s = out.get("suggestion")
    if s and s.get(CURRENT) is not None:
        lines.append(f"Suggestion: {CURRENT} = {s[CURRENT]:.2f} — hits {s['hits']} of {s['of']}, false 0 of {s['of_negatives']}; "
                     f"the weakest hit {s['weakest_hit']}, the strongest false one {s['strongest_false']}, the margin {s['margin']}")
    elif s:
        lines.append("Suggestion: " + s["reason"])
    if out.get("error"):
        lines.append("Failed: " + out["error"])
    if not out["dry_run"] and out["rows"]:
        lines += ["", "question  expectation  cos(expected)  cos(best other)  top"]
        lines += [f"{r['id']}  fact:{r['expected']}  {r['cos_expected']}  {r['cos_best_other']}  {r['top']}"
                  + (f"  — {r['note']}" if r.get("note") else "") for r in out["rows"]]
    if not out["dry_run"] and out["negative_rows"]:
        lines += ["", "negative  cos(best fact)  best fact"]
        lines += [f"{r['id']}  {r['cos_best']}  {r['best']}" + (f"  — {r['note']}" if r.get("note") else "") for r in out["negative_rows"]]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Calibration of the floor of the paraphrase channel of the facts (read-only).")
    ap.add_argument("--dry-run", action="store_true", help="no call: the model, the set, the plan, the empty table")
    ap.add_argument("--limit", type=int, default=None, help="how many questions with a fact expectation to measure (default: all)")
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--model", default=None, help="the set to measure: the model of LIM_EVAL_EMBEDDING_MODEL or the cloud one (default: the first that is set)")
    ap.add_argument("--step", type=float, default=0.05, help="the step of the threshold table")
    ap.add_argument("--questions", type=Path, default=None, help="the question set (default: questions.tsv beside the script)")
    ap.add_argument("--negatives", type=Path, default=None, help="the negative questions (default: negatives.tsv beside the script)")
    ap.add_argument("--json", action="store_true", help="the whole measurement as a dict")
    a = ap.parse_args(argv)
    try:
        out = run(limit=a.limit, offset=a.offset, model=a.model, step=a.step, dry_run=a.dry_run,
                  questions=a.questions, negatives=a.negatives)
    except (ValueError, OSError, sqlite3.Error) as e:
        print(f"Failed: {e}")
        return 2
    print(json.dumps(out, ensure_ascii=False, indent=1) if a.json else render(out))
    return 2 if out.get("error") else 0


if __name__ == "__main__":
    raise SystemExit(main())
