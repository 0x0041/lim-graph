"""Builds eval/questions.tsv so that the source reproduces the file: the old recall set (expectations that still
exist) + new questions.

Columns: id, question, expectation (note:<stem> | fact:<id> | doc:<coll/path>;), comment, type.
- ``old-recall-questions.tsv`` next to this script is the source: an older set with a plain header line
  (id, type, question, expect, comment, status). Its ``no-answer`` rows are skipped: negatives are written by hand
  in ``negatives.tsv``. Comments come from the source (column 5). The file is not shipped: it is the data of the
  set it was built from.
- «known miss» is not carried over from the old set: those labels describe the memory they were set on.
  A known miss is marked by hand in questions.tsv and is kept by id at every rebuild;
  eval.py reports every added mark as a regression.
- The rebuild never changes a ``fact:N`` expectation silently: when the existing file and the new build
  disagree, it stops, lists the differences and leaves the file alone.
- ``NEW`` holds the questions that exist in no older set: (id, question, expectation, comment, type). Empty here —
  a set adds its own.

The notes directory (where ``note:<stem>`` expectations live and the ``Fact: …`` line of a note names its fact)
is given by ``--notes`` or LIM_EVAL_NOTES_DIR: the path is a local one and is not part of the code.

Usage: build_questions.py --notes <dir> [--old <file>] [--out <file>]   (defaults: old-recall-questions.tsv and
questions.tsv next to the script; needs the working graph)
"""
from __future__ import annotations

import argparse
import os
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from limgraph import core  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
HEADER = "# id\tquestion\texpectation (note:<stem> | fact:<id> | doc:<coll/path>;)\tcomment\ttype\n"
KNOWN = "known miss"
NEW: list = []


def words(s: str) -> set:
    """The words of 4+ letters, lower case: the overlap of a note with a fact is counted on them (exact words)."""
    return set(re.findall(r"[^\W\d_]{4,}", s.lower()))


def fact_for(note_text: str, facts: list):
    w = words(note_text)
    best = max(((len(w.intersection(fs)), n) for n, fs in facts), default=(0, None))
    return best[1] if best[0] >= 3 else None


def read_tsv(path: pathlib.Path) -> list:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        rows.append(line.split("\t"))
    return rows


def build(svc, notes_dir: pathlib.Path, old_path: pathlib.Path, existing: pathlib.Path | None) -> tuple:
    """Rows of the new questions.tsv: (id, question, expectation, comment, type). Hand marks are kept by id."""
    facts = [(n, words(v["label"])) for n, v in svc._nodes.items() if v["kind"] == "fact"]
    marked = {p[0]: p[3] for p in (read_tsv(existing) if existing else []) if len(p) > 3 and KNOWN in p[3]}
    out, skipped, no_answer = [], 0, 0
    for p in read_tsv(old_path)[1:]:              # the old set opens with a plain header line
        if len(p) < 4:
            continue
        qid, qtype, q, expect = p[0], p[1], p[2], [e for e in p[3].split(";") if e]
        if qtype == "no-answer":
            no_answer += 1          # negatives live in negatives.tsv, written by hand
            continue
        exp = []
        for e in expect:
            f = notes_dir / e
            if f.exists():
                exp.append("note:" + e[:-3])
                m = re.search(r"^Fact: (.+)$", f.read_text(errors="replace"), re.M)
                fid = fact_for(m.group(1), facts) if m else None
                if fid:
                    exp.append(fid)
        if not exp:
            skipped += 1
            continue
        note = p[4] if len(p) > 4 else ""
        out.append((qid, q, ";".join(exp), marked.get(qid) or note[:80], qtype))
    for qid, q, e, c, qtype in NEW:
        out.append((qid, q, e, marked.get(qid) or c, qtype))
    return out, {"questions": len(out), "skipped": skipped, "no_answer": no_answer, "marks": len(marked)}


def facts_of(row) -> list:
    return sorted(e for e in row[2].split(";") if e.startswith("fact:"))


def fact_drift(existing: list, new: list) -> list:
    """fact:N expectations that differ by id between the existing file and the new build."""
    was = {r[0]: facts_of(r) for r in existing if len(r) > 2}
    out = []
    for r in new:
        if r[0] in was and was[r[0]] != facts_of(r):
            out.append("%s: was %s, became %s" % (r[0], ";".join(was[r[0]]) or "—", ";".join(facts_of(r)) or "—"))
    return out


def render(rows: list) -> str:
    return HEADER + "".join("\t".join(r) + "\n" for r in rows)


def rebuild(svc, notes_dir: pathlib.Path, old_path: pathlib.Path, target: pathlib.Path) -> int:
    """Writes the target unless a fact:N expectation would change. Returns 0 written, 1 stopped."""
    existing = read_tsv(target) if target.exists() else []
    rows, stats = build(svc, notes_dir, old_path, target if target.exists() else None)
    drift = fact_drift(existing, rows)
    if drift:
        print("the fact:N expectations differ from the current file — the set is not rewritten:")
        for d in drift:
            print("  " + d)
        return 1
    gone = sorted({r[0] for r in existing} - {r[0] for r in rows})
    target.write_text(render(rows), encoding="utf-8")
    print("questions: %d | skipped (the expected note is gone): %d | no-answer rows left to negatives.tsv: %d | "
          "hand marks kept: %d" % (stats["questions"], stats["skipped"], stats["no_answer"], stats["marks"]))
    if gone:
        print("attention: ids that were in the file and disappeared from the build: " + ", ".join(gone))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Builds eval/questions.tsv from the old recall set and the new questions.")
    ap.add_argument("--notes", default=os.environ.get("LIM_EVAL_NOTES_DIR"), help="the notes directory (or LIM_EVAL_NOTES_DIR)")
    ap.add_argument("--old", default=str(HERE / "old-recall-questions.tsv"))
    ap.add_argument("--out", default=str(HERE / "questions.tsv"))
    a = ap.parse_args(argv)
    if not a.notes:
        ap.error("--notes <dir> (or LIM_EVAL_NOTES_DIR) is required")
    return rebuild(core.Service(), pathlib.Path(a.notes).expanduser(), pathlib.Path(a.old), pathlib.Path(a.out))


if __name__ == "__main__":
    raise SystemExit(main())
