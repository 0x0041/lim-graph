"""Review gate for edits of the memory core: begin → diff → done --expect.

The memory core is a list in code (CORE_DIRS, CORE_FILES): by default this plugin's own directory plus the
gate and the doctor by name. A companion stack extends the list with its own directories and entry points.
A plugin of another vendor is not in the list: it is guarded by its own integrity manifest.
An edit is accepted only when a reviewer who did not author it saw exactly this text: ``done --expect`` compares
the hashes with the disk now and refuses anything that changed after the diff was taken.

  <review> begin                                copies and hashes of the core before the edit
  <review> diff [--out <file>]                  only the changed files: unified diff + sha256 of each;
                                                configs, keys and other non-text files are shown by hash only
  <review> done --expect <sha256>[,…] --reviewer <id>
                                                accepts the edit and writes the registry
  <review> adopt --expect <sha256>[,…] --reviewer <id>
                                                loads a state into the registry: only the files whose hash on disk
                                                equals a claimed one
  <review> adopt --note <text>                  the same without a review (reviewer bootstrap, «loading without a review»),
                                                only while the registry is empty
  <review> status [--json]                      edits not reviewed by hash: changed, new, or a core file deleted outside
                                                begin → diff (a changed eval/baseline.json is a warning apart)

State (it is not rebuilt from sources and has to reach the backup):
  <home>/lim-graph/reviewed.json          [{path, sha256, reviewed_at, reviewer, verdict}], append-only
  <home>/lim-graph/baseline/<time>/       manifest.json, files/ (copies of the files a diff may show),
                                         review.diff and changes.json (after a diff that was built to the end)
  <home>/lim-graph/reviewed-bootstrap-<time>.txt   the act of loading: accepted files with their hashes
Both forms of ``adopt`` refuse when a baseline with an unaccepted diff is active. ``changes.json`` is what
``done --expect`` trusts, so it is written only after the diff text exists: a diff that exits with code 2 leaves
nothing to accept.
The registry does not replace an integrity manifest of the guarded tree.
Exit codes: 0 done; 1 refused (the edit is not accepted) or, for status, there are unreviewed edits;
2 the tool itself cannot work. Standard library only. ``--home`` points at another home (tests).
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

CORE_DIRS = ("plugins/lim-graph",)
# The gate and the doctor are listed by name as well: they stay in the core even if CORE_DIRS shrinks.
# A companion stack (a journal plugin, a conveyor discipline hook, an outbound gate, backup and jobs scripts,
# a document search) adds its directories and wrappers here: wrappers are entry points, so an edit of one
# passes the gate like any other file of the core.
CORE_FILES = ("plugins/lim-graph/limgraph/review.py", "plugins/lim-graph/limgraph/doctor.py")
SKIP_DIRS = {"__pycache__", ".git"}
# Written by every measurement run; judged through the code that writes it.
SKIP_FILES = {"plugins/lim-graph/eval/eval-report.md"}
# Data of the measurement, not code: tracked by hash like everything else, but a changed copy is a warning in
# ``status`` and ``diff`` shows only the movement of the reference sets, not the whole file.
DATA_FILES = {"plugins/lim-graph/eval/baseline.json"}
REFERENCE_SETS = ("misses", "false_positives", "replay_misses", "known_misses")
# Only these are copied into the baseline and shown as text; everything else (configs, keys, data) is tracked by hash.
TEXT_SUFFIX = (".py", ".sh", ".md", ".tsv", ".txt", ".csv", ".js", ".mjs", ".ts")
MAX_STDOUT_CHARS = 20000
_HEX = re.compile(r"^[0-9a-f]{64}$")
_NAME = re.compile(r"^[\w.-]+$")


class ReviewError(Exception):
    """The tool itself cannot work (exit code 2)."""


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def home_root(home: str | None = None) -> Path:
    p = home or os.environ.get("HERMES_HOME") or (Path.home() / ".hermes")
    return Path(p).expanduser().resolve()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def core_files(home: Path) -> dict:
    """Files of the memory core: path relative to the home (posix) → {sha256, size, text}."""
    out: dict = {}

    def add(rel: str, p: Path) -> None:
        try:
            if p.is_symlink() or not p.is_file():
                return
            with p.open("rb") as f:
                head = f.read(8192)
            out[rel] = {"sha256": sha256_file(p), "size": p.stat().st_size,
                        "text": rel.endswith(TEXT_SUFFIX) and b"\x00" not in head}
        except OSError:
            return

    for rel in CORE_FILES:
        add(rel, home / rel)
    for d in CORE_DIRS:
        root = home / d
        if not root.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(x for x in dirnames if x not in SKIP_DIRS)
            base = Path(dirpath)
            for name in sorted(filenames):
                rel = (base / name).relative_to(home).as_posix()
                if rel not in SKIP_FILES:
                    add(rel, base / name)
    return out


def state_dir(home: Path) -> Path:
    return home / "lim-graph"


def registry_path(home: Path) -> Path:
    return state_dir(home) / "reviewed.json"


def baseline_root(home: Path) -> Path:
    return state_dir(home) / "baseline"


def _write_json(path: Path, data, mode: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    if mode is not None:
        os.chmod(tmp, mode)
    os.replace(tmp, path)


def load_registry(home: Path) -> list:
    path = registry_path(home)
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ReviewError(f"the registry cannot be read ({path}): {e}") from e
    if not isinstance(data, list):
        raise ReviewError(f"the registry is not a list ({path})")
    return [e for e in data if isinstance(e, dict) and e.get("path") and e.get("sha256")]


def current_baseline(home: Path) -> Path | None:
    root = baseline_root(home)
    cur = root / "current.json"
    if not cur.is_file():
        return None
    try:
        name = json.loads(cur.read_text(encoding="utf-8"))["dir"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if not isinstance(name, str) or not _NAME.match(name):
        return None
    d = root / name
    return d if (d / "manifest.json").is_file() else None


def in_core(rel: str) -> bool:
    """Whether a path belongs to the memory core by its name, whatever is on the disk."""
    return rel in CORE_FILES or rel.startswith(tuple(d + "/" for d in CORE_DIRS))


def _changes(home: Path, base: Path) -> tuple:
    """(changed rel → sha256 now, files now, deleted rels, baseline manifest)."""
    try:
        man = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
        files_now = core_files(home)
    except (OSError, ValueError) as e:
        raise ReviewError(f"the baseline cannot be read ({base}): {e}") from e
    before = man.get("files") if isinstance(man, dict) else None
    if not isinstance(before, dict):
        raise ReviewError(f"the baseline has no file list ({base})")
    changed = {rel: v["sha256"] for rel, v in files_now.items()
               if rel not in before or before[rel].get("sha256") != v["sha256"]}
    # A file that merely left the core list (the list shrank) is not a deletion: only a path that belongs to the
    # core by its name and is gone from the disk is.
    deleted = sorted(rel for rel in before if rel not in files_now and in_core(rel))
    return changed, files_now, deleted, man


def cmd_begin(home: Path) -> int:
    files = core_files(home)
    if not files:
        print("error: not a single file of the memory core found — a wrong home? (--home)")
        return 2
    root = baseline_root(home)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    dest, n = root / stamp, 1
    while dest.exists():
        n += 1
        dest = root / f"{stamp}-{n}"
    copies = 0
    try:
        dest.mkdir(parents=True, mode=0o700)
        for rel, info in sorted(files.items()):
            if not info["text"] and rel not in DATA_FILES:
                continue
            target = dest / "files" / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(home / rel, target)
            os.chmod(target, 0o600)
            copies += 1
            if sha256_file(target) != info["sha256"]:
                print(f"error: {rel} changed during the snapshot — repeat begin")
                return 2
        _write_json(dest / "manifest.json",
                    {"created_at": now(), "home": str(home),
                     "files": {rel: {k: v[k] for k in ("sha256", "size", "text")} for rel, v in files.items()}}, 0o600)
        _write_json(root / "current.json", {"dir": dest.name, "created_at": now()})
    except OSError as e:
        print(f"error: the baseline was not taken: {e}")
        return 2
    print(f"baseline taken: {len(files)} files in the core, {copies} text copies → {dest}")
    return 0


def _set(v) -> list:
    return sorted({str(x) for x in v}) if isinstance(v, list) else []


def data_diff(old: str, new: str) -> str:
    """A data file as data: what moved in the reference sets and in the number of questions — not the whole file."""
    try:
        a, b = json.loads(old or "{}"), json.loads(new or "{}")
    except ValueError as e:
        return f"JSON cannot be read ({e}) — only the hash is shown."
    if not isinstance(a, dict) or not isinstance(b, dict):
        return "not a JSON object — only the hash is shown."
    lines = []

    def move(label: str, was: list, now: list) -> None:
        if was != now:
            lines.append(f"- {label}: {was} → {now} (added {sorted(set(now) - set(was))}, "
                         f"gone {sorted(set(was) - set(now))})")

    for key in REFERENCE_SETS:
        va, vb = a.get(key), b.get(key)
        if isinstance(va, dict) or isinstance(vb, dict):          # misses per channel
            da = va if isinstance(va, dict) else {}
            db = vb if isinstance(vb, dict) else {}
            for ch in sorted(set(da) | set(db)):
                move(f"{key}.{ch}", _set(da.get(ch)), _set(db.get(ch)))
        else:
            move(key, _set(va), _set(vb))
    if a.get("questions") != b.get("questions"):
        lines.append(f"- questions: {a.get('questions')} → {b.get('questions')}")
    return "\n".join(lines) if lines else (
        "the reference sets (misses, false_positives, replay_misses, known_misses) and the number of questions did not change — "
        "only the service fields (time, run history) did.")


def cmd_diff(home: Path, out: Path | None) -> int:
    base = current_baseline(home)
    if base is None:
        print("error: no baseline — begin first")
        return 2
    changed, files_now, deleted, manifest = _changes(home, base)
    stamp = now()
    pieces = ["# Memory core edits — for review", "",
              f"Home: {home}; baseline: {base.name}; diff: {stamp}", "",
              "Only the changed files are shown; configs and non-text files — by hash only.", ""]
    for rel in sorted(changed):
        info = files_now[rel]
        pieces.append(f"\n## {rel}\n\nsha256 `{info['sha256']}` — {info['size']} bytes\n")
        if not info["text"] and rel not in DATA_FILES:
            pieces.append("A non-text file or a config: the content is not shown, only the hash.\n")
            continue
        copy = base / "files" / rel
        was = manifest.get("files", {}).get(rel)
        if was is None:
            old = ""
        elif not copy.is_file() or sha256_file(copy) != was["sha256"]:
            print(f"error: the baseline copy does not match the recorded hash: {rel} — "
                  "the baseline was substituted or is incomplete; take it again (begin) and repeat the edit")
            return 2
        else:
            old = copy.read_text(encoding="utf-8", errors="replace")
        new = (home / rel).read_text(encoding="utf-8", errors="replace")
        if rel in DATA_FILES:
            pieces.append("Data of the measurement, not code: only the changes of the reference sets and of the number of questions are shown.\n")
            pieces.append(data_diff(old, new) + "\n")
            continue
        diff = "".join(difflib.unified_diff(old.splitlines(keepends=True), new.splitlines(keepends=True),
                                            fromfile=f"a/{rel}", tofile=f"b/{rel}"))
        if diff:
            pieces.append(diff if diff.endswith("\n") else diff + "\n")
        else:
            pieces.append("(the text does not visibly differ — only line endings or bytes outside UTF-8 changed)\n")
    for rel in deleted:
        pieces.append(f"\n## {rel}\n\nDELETED against the baseline: not accepted through done, the decision is the user's.\n")
    left = sorted(rel for rel in manifest.get("files", {}) if rel not in files_now and not in_core(rel))
    if left:
        pieces.append(f"\nOutside the current core list — not shown: {len(left)} files of the previous baseline "
                      f"(for example, {left[0]}); they are not deleted and do not block done.\n")
    text = "\n".join(pieces)
    # changes.json is what done --expect trusts: it appears only after the diff text was built to the end and
    # handed over. A diff that exits with code 2 leaves nothing to accept.
    try:
        full = base / "review.diff"
        full.write_text(text, encoding="utf-8")
        os.chmod(full, 0o600)
        if out is not None:
            out = out.expanduser()
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(text, encoding="utf-8")
            os.chmod(out, 0o600)
        _write_json(base / "changes.json", {"at": stamp, "files": changed, "deleted": deleted})
    except OSError as e:
        print(f"error: the diff was not written: {e}")
        return 2
    if not changed and not deleted:
        print(f"no changes against the baseline ({base.name})"
              + (f"; outside the current core list — {len(left)} files of the previous baseline (not deleted)" if left else "") + ".")
        return 0
    if out is not None:
        print(f"diff for the reviewer: {out}")
    elif len(text) <= MAX_STDOUT_CHARS:
        print(text)
    else:
        print(f"diff of {len(text)} characters — not printed; the full one: {full}; hand it to the reviewer through diff --out <file>")
    print("\nsha256 of the changed files (for done --expect):")
    for rel in sorted(changed):
        print(f"  {changed[rel]}  {rel}")
    for rel in deleted:
        print(f"  {'deleted':<64}  {rel}")
    return 0


def cmd_done(home: Path, expect: str, reviewer: str) -> int:
    base = current_baseline(home)
    if base is None:
        print("error: no baseline — begin first")
        return 2
    hashes = [x.strip().lower() for x in re.split(r"[,\s]+", expect or "") if x.strip()]
    reviewer = (reviewer or "").strip()
    problems = []
    if not hashes:
        problems.append("without --expect the command does not run: a claimed check without hashes is impossible")
    elif any(not _HEX.match(h) for h in hashes):
        problems.append("--expect must list sha256 values (64 hexadecimal digits) separated by commas")
    if not reviewer:
        problems.append("--reviewer <id> is required — who looked at the diff")
    changed, _now, deleted, _man = _changes(home, base)
    rec = None
    try:
        rec = json.loads((base / "changes.json").read_text(encoding="utf-8"))
    except OSError:
        problems.append("no diff for the review — first the diff and a review of it")
    except ValueError:
        print(f"error: changes.json cannot be read ({base}) — take the diff again")
        return 2
    if deleted:
        problems.append("files deleted against the baseline: " + ", ".join(deleted))
    if not changed:
        problems.append("nothing changed against the baseline — nothing to accept")
    seen_at_diff = (rec.get("files") if isinstance(rec, dict) and isinstance(rec.get("files"), dict) else {}) or {}
    if hashes and not problems:
        if set(seen_at_diff) != set(changed):
            plus = sorted(set(changed) - set(seen_at_diff))
            minus = sorted(set(seen_at_diff) - set(changed))
            parts = (["added: " + ", ".join(plus)] if plus else []) + (["gone: " + ", ".join(minus)] if minus else [])
            problems.append("the set of changed files changed after the diff: " + "; ".join(parts))
        moved = sorted(rel for rel in changed if rel in seen_at_diff and str(seen_at_diff[rel]) != changed[rel])
        if moved:
            problems.append("changed after the diff — the reviewer saw another text: " + ", ".join(moved))
        unknown = sorted(set(hashes) - {str(v) for v in seen_at_diff.values()})
        if unknown:
            problems.append("--expect has hashes that were not in the diff: " + ", ".join(unknown))
        missing = sorted(rel for rel, sha in changed.items() if sha not in hashes)
        if missing:
            problems.append("the hash on disk now does not match --expect: " + ", ".join(missing))
    if problems:
        for p in problems:
            print(f"refused: {p}")
        print("the registry is not written.")
        return 1
    reg = load_registry(home)
    stamp = now()
    reg.extend({"path": rel, "sha256": sha, "reviewed_at": stamp, "reviewer": reviewer, "verdict": "accepted"}
               for rel, sha in sorted(changed.items()))
    try:
        _write_json(registry_path(home), reg, 0o600)
    except OSError as e:
        print(f"error: the registry was not written: {e}")
        return 2
    print(f"accepted: {len(changed)} files, reviewer {reviewer}; registry: {registry_path(home)}")
    return 0


def _unaccepted(home: Path) -> list:
    """Edits made after the last begin that no record covers: changed or deleted against the current baseline."""
    base = current_baseline(home)
    if base is None:
        return []
    changed, files, deleted, _man = _changes(home, base)
    latest = {e["path"]: e for e in load_registry(home)}
    return sorted(rel for rel in set(changed) | set(deleted)
                  if rel not in latest or latest[rel].get("sha256") != files.get(rel, {}).get("sha256"))


def cmd_adopt(home: Path, note: str | None, expect: str | None, reviewer: str) -> int:
    """Loading a state of the core into the registry. The strict form (``--expect`` + ``--reviewer``) records only
    the files whose hash on disk equals a claimed one. ``--note`` records the whole core without a review (reviewer
    bootstrap, «loading without a review») and is allowed only while the registry is empty. Both refuse when a baseline
    with an unaccepted diff is active: an edit made after begin is accepted by ``done`` only."""
    problems = []
    if note is None and expect is None:
        problems.append("one form is required: adopt --expect <sha256>[,…] --reviewer <id> or adopt --note <text>")
    if note is not None and expect is not None:
        problems.append("the forms are not mixed: either --expect <sha256>[,…] --reviewer <id>, or --note <text>")
    text = " ".join((note or "").split())
    who = (reviewer or "").strip()
    hashes = [x.strip().lower() for x in re.split(r"[,\s]+", expect or "") if x.strip()]
    if note is not None:
        if not text:
            problems.append("the --note form needs a note --note <text> — why the state is accepted without a review")
        if who:
            problems.append("--reviewer belongs to the --expect form")
    if expect is not None:
        if not hashes or any(not _HEX.match(h) for h in hashes):
            problems.append("--expect must list sha256 values (64 hexadecimal digits) separated by commas")
        if not who:
            problems.append("--reviewer <id> is required — who checked the hashes")
    try:
        files = core_files(home)
        reg = load_registry(home)
        pending = _unaccepted(home)
    except ReviewError as e:
        print(f"error: {e}")
        return 2
    if not files:
        problems.append("not a single file of the memory core found — a wrong home? (--home)")
    if pending:
        shown = ", ".join(pending[:8]) + (f" and {len(pending) - 8} more" if len(pending) > 8 else "")
        problems.append(f"a baseline with an unaccepted diff is active ({len(pending)} files: {shown}) — adopt does not accept "
                        "edits made after begin; first diff and done --expect")
    if note is not None and reg:
        problems.append(f"the registry is not empty ({len(reg)} records) — the --note form is allowed only while there is no registry "
                        "or it is empty; further on adopt --expect <sha256>[,…] --reviewer <id>")
    latest = {e["path"]: e for e in reg}
    take: list = []
    if note is not None:
        take = sorted(files)
    elif hashes and not any(not _HEX.match(h) for h in hashes):
        lost = [h for h in hashes if h not in {v["sha256"] for v in files.values()}]
        if lost:
            problems.append("the claimed hashes matched no file of the core on disk: " + ", ".join(lost))
        take = sorted(rel for rel, v in files.items()
                      if v["sha256"] in hashes and latest.get(rel, {}).get("sha256") != v["sha256"])
    if problems:
        for p in problems:
            print(f"refused: {p}")
        print("the registry is not written.")
        return 1
    if not take:
        print("nothing to accept: the claimed files are already recorded in the registry with the same hashes.")
        return 0
    stamp = now()
    entries = [{"path": rel, "sha256": files[rel]["sha256"], "reviewed_at": stamp, "reviewer": who or "bootstrap",
                "verdict": "accepted" if expect is not None else "loading without a review: " + text}
               for rel in take]
    act = state_dir(home) / f"reviewed-bootstrap-{time.strftime('%Y%m%d-%H%M%S')}.txt"
    n = 1
    while act.exists():
        n += 1
        act = state_dir(home) / f"reviewed-bootstrap-{time.strftime('%Y%m%d-%H%M%S')}-{n}.txt"
    tmp = act.with_name(act.name + ".tmp")
    try:
        state_dir(home).mkdir(parents=True, exist_ok=True)
        tmp.write_text("# Act of loading the registry of the memory core review\n"
                       f"# Time: {stamp}\n"
                       "# Form: " + ("--expect, reviewer " + who if expect is not None
                                     else "--note, reviewer bootstrap (loading without a review)") + "\n"
                       + (f"# Note: {text}\n" if note is not None else "")
                       + "".join(f"{e['sha256']}  {e['path']}\n" for e in entries), encoding="utf-8")
        os.chmod(tmp, 0o600)
        reg.extend(entries)
        _write_json(registry_path(home), reg, 0o600)
        os.replace(tmp, act)
    except OSError as e:
        if tmp.exists():
            os.remove(tmp)             # the registry was not written: the act must not claim otherwise
        print(f"error: the registry was not written: {e}")
        return 2
    for e in entries:
        print(f"{e['sha256']}  {e['path']}")
    print(f"adopt: {len(entries)} core files recorded, reviewer {who or 'bootstrap'}"
          + (" (loading without a review)" if note is not None else "")
          + f"; registry: {registry_path(home)}; the act of loading: {act}")
    return 0


def unreviewed(home: Path) -> dict:
    """Edits of the core that no review covers by hash (for the doctor, layer 8). A data file (DATA_FILES) whose
    recorded hash no longer matches is listed apart as ``data_changed``: a warning, not an unreviewed edit — it is
    written by the measurement and judged through the code that writes it.

    ``gone`` are the registry paths that are not among the files of the core now; ``deleted`` is the part of them that
    belongs to the core by name: such a file was deleted, replaced by a symlink or became unreadable outside the flow
    begin → diff (where ``_changes`` already refuses it), so it is shown as «deleted» and is an unreviewed edit.
    The rest of ``gone`` merely left the core list: they are reported apart and do not fail ``status``."""
    files = core_files(home)
    latest = {}
    for e in load_registry(home):
        latest[e["path"]] = e
    moved = sorted(rel for rel, v in files.items() if rel in latest and latest[rel].get("sha256") != v["sha256"])
    changed = [rel for rel in moved if rel not in DATA_FILES]
    data = [rel for rel in moved if rel in DATA_FILES]
    fresh = sorted(rel for rel in files if rel not in latest)
    gone = sorted(rel for rel in latest if rel not in files)
    return {"total": len(files), "reviewed": len(files) - len(moved) - len(fresh),
            "changed": changed, "untracked": fresh, "data_changed": data,
            "gone": gone, "deleted": [rel for rel in gone if in_core(rel)]}


def cmd_status(home: Path, as_json: bool) -> int:
    st = unreviewed(home)
    if as_json:
        print(json.dumps(st, ensure_ascii=False))
    else:
        print(f"memory core: files {st['total']}; with a matching review hash {st['reviewed']}; "
              f"changed after the review {len(st['changed'])}; without a review record {len(st['untracked'])}")
        for rel in st["changed"]:
            print(f"  changed after the review   {rel}")
        shown = st["untracked"][:30]
        for rel in shown:
            print(f"  without a review record     {rel}")
        if len(st["untracked"]) > len(shown):
            print(f"  … {len(st['untracked']) - len(shown)} more without a record (the full list: status --json)")
        for rel in st["data_changed"]:
            print(f"  WARNING: the measurement reference changed  {rel} (data, not code — judged by the code that writes it)")
        for rel in st["deleted"]:
            p = home / rel
            why = "" if not os.path.lexists(p) else (" (symlink)" if p.is_symlink() else " (unreadable)")
            print(f"  deleted                     {rel}{why} — outside the begin → diff flow; restore the file or decide explicitly")
        left = [rel for rel in st["gone"] if rel not in st["deleted"]]
        if left:
            print(f"  in the registry, but outside the core list now: {len(left)} (for example, {left[0]})")
    return 1 if (st["changed"] or st["untracked"] or st["deleted"]) else 0


def main(argv=None) -> int:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--home", default=argparse.SUPPRESS, help="another home instead of ~/.hermes (tests)")
    ap = argparse.ArgumentParser(prog="lim-graph-review", description="Review gate for edits of the memory core.")
    ap.add_argument("--home", default=None, help="another home instead of ~/.hermes (tests)")
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("begin", parents=[common], help="take the baseline (copies and hashes) before an edit")
    p = sub.add_parser("diff", parents=[common], help="diff of the changed files only and the sha256 of each")
    p.add_argument("--out", help="a file for the reviewer (mode 0600); without it — to the screen")
    p = sub.add_parser("done", parents=[common], help="accept the edit: the hashes are checked against the disk now")
    p.add_argument("--expect", default="", help="sha256 values separated by commas — those the reviewer saw in the diff")
    p.add_argument("--reviewer", default="", help="who looked at the diff")
    p = sub.add_parser("adopt", parents=[common],
                       help="load a state of the core into the registry: adopt --expect <sha256>[,…] --reviewer <id> or, "
                            "while the registry is empty, adopt --note <text>")
    p.add_argument("--note", default=None, help="why the state is accepted without a review (only with an empty registry)")
    p.add_argument("--expect", default=None, help="sha256 values separated by commas: only the files with such a hash on disk are recorded")
    p.add_argument("--reviewer", default="", help="who checked the hashes (the --expect form)")
    p = sub.add_parser("status", parents=[common], help="unreviewed edits")
    p.add_argument("--json", action="store_true", help="the list machine-readable")
    a = ap.parse_args(argv)
    if not a.cmd:
        ap.print_usage()
        print("commands: begin | diff [--out <file>] | done --expect <sha256>[,…] --reviewer <id> | "
              "adopt --expect <sha256>[,…] --reviewer <id> | adopt --note <text> | status")
        return 2
    try:
        home = home_root(a.home)
        if a.cmd == "begin":
            return cmd_begin(home)
        if a.cmd == "diff":
            return cmd_diff(home, Path(a.out) if a.out else None)
        if a.cmd == "done":
            return cmd_done(home, a.expect, a.reviewer)
        if a.cmd == "adopt":
            return cmd_adopt(home, a.note, a.expect, a.reviewer)
        return cmd_status(home, a.json)
    except ReviewError as e:
        print(f"error: {e}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
