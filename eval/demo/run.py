#!/usr/bin/env python3
"""One command that runs the measurement on an invented memory: python3 eval/demo/run.py

A temporary Hermes home is built from world/ (facts, sessions, notes of a lighthouse crew that never existed), a qmd index of
the notes beside it, and eval.py runs on them with questions.tsv and negatives.tsv of this directory. Nothing outside the
temporary home is read or written, except a temporary directory inside eval/ for the reference (eval.py accepts no other place);
both are removed at the end. No network, no keys: the embeddings and the reranker are stand-ins on 127.0.0.1 (stubs.py).

qmd: when it is installed, its real word search runs over an index of its own in the temporary home; its vector search is always
a stand-in (stub_qmd.py), because the real one would download models. Without qmd (or with --stub-qmd) the word search is
a stand-in as well.

What it shows: that the mechanism runs and how its report reads. It is NOT a measurement of the quality of the memory.

  --stub-qmd           use the stand-in even when qmd is installed
  --calibrate          then run both calibrations on the same memory
  --show-regression    then remove one note and measure again: a new miss, exit code 1
  --report FILE        keep the full report (markdown)
It takes a minute or two: every search of the measurement starts a process.
Exit code: the one of the last measurement — 0 passed, 1 regression, 2 broken measurement.
"""
from __future__ import annotations

import argparse
import calendar
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVAL = HERE.parent
WORLD = HERE / "world"
SECTIONS = ("notes", "tasks", "journal", "research", "system")
REMOVED = ("notes", "quiet-hours.md")       # --show-regression takes this note away
MODEL = "demo-hashed-words"
# The floors belong to the scale of the reranker: these are for the stand-in (the share of the question's words found) and
# mean nothing for a real one.
FLOORS = {"seeds": 0.55, "graph": 0.55, "qmd": 0.55, "qmd_short": 0.55, "sessions": 0.55}

FACTS_DB = """
create table facts(fact_id integer primary key, content text not null, category text default 'general',
                   tags text default '', created_at text default current_timestamp);
create table fact_versions(version_id integer primary key, fact_id integer not null, seq integer, content text,
                   category text, tags text, valid_from text, valid_to text, status text default 'current',
                   recorded_at text, recorded_on text, src_origin text, src_session_id text, src_via text);
create table entities(entity_id integer primary key, name text);
create table entity_aliases(entity_id integer, alias text);
create table fact_entities(fact_id integer, entity_id integer);
create table fact_embeddings(fact_id integer primary key, model text, text_hash text, vector blob, revision text,
                   created_at text);
create virtual table facts_fts using fts5(content, tags, content=facts, content_rowid=fact_id);
"""
STATE_DB = """
create table sessions(id text primary key, source text, title text, started_at real, parent_session_id text);
create table messages(id integer primary key, session_id text not null, role text not null, content text,
                   tool_name text, tool_calls text, timestamp real not null,
                   _compressed_summary integer not null default 0, active integer not null default 1);
create view messages_fts_src as select id,
       case when role = 'tool' then substr(coalesce(content, ''), 1, 8192) else content end as content,
       tool_name, tool_calls from messages;
create virtual table messages_fts using fts5(content, tool_name, tool_calls, content='messages_fts_src',
                   content_rowid='id');
"""


def epoch(text: str) -> int:
    return calendar.timegm(time.strptime(text, "%Y-%m-%d %H:%M:%S"))


def build_memory(home: Path) -> None:
    """memory_store.db and state.db of the invented crew, in the schema the plugin reads."""
    data = json.loads((WORLD / "memory.json").read_text(encoding="utf-8"))
    c = sqlite3.connect(home / "memory_store.db")
    c.executescript(FACTS_DB)
    ids = {}
    for i, e in enumerate(data["entities"], 1):
        ids[e["name"]] = i
        c.execute("insert into entities values (?, ?)", (i, e["name"]))
        c.executemany("insert into entity_aliases values (?, ?)", [(i, a) for a in e["aliases"]])
    for f in data["facts"]:
        c.execute("insert into facts(fact_id, content, created_at) values (?, ?, ?)", (f["id"], f["content"], f["from"]))
        c.executemany("insert into fact_entities values (?, ?)", [(f["id"], ids[name]) for name in f["entities"]])
        versions = ([(f["earlier"], "replaced")] if f.get("earlier") else []) + [(f["content"], f["status"])]
        for seq, (text, status) in enumerate(versions, 1):
            c.execute("insert into fact_versions(fact_id, seq, content, valid_from, status, recorded_at, src_origin, src_session_id) "
                      "values (?, ?, ?, ?, ?, ?, ?, ?)", (f["id"], seq, text, f["from"], status, f.get("recorded") or f["from"] + " 12:00:00",
                                                          f["origin"], f.get("session")))
    c.execute("insert into facts_fts(facts_fts) values('rebuild')")
    c.commit()
    c.close()
    s = sqlite3.connect(home / "state.db")
    s.executescript(STATE_DB)
    for ses in data["sessions"]:
        start = epoch(ses["started"])
        s.execute("insert into sessions values (?, 'demo', ?, ?, null)", (ses["id"], ses["title"], start))
        s.executemany("insert into messages(session_id, role, content, timestamp) values (?, ?, ?, ?)",
                      [(ses["id"], role, text, start + 60 * i) for i, (role, text) in enumerate(ses["messages"], 1)])
    s.execute("insert into messages_fts(messages_fts) values('rebuild')")
    s.commit()
    s.close()


def copy_notes(shelf: Path) -> None:
    for name in SECTIONS:
        shutil.copytree(WORLD / name, shelf / ("the-" + name))


def build_index(shelf: Path, home: Path) -> None:
    """The two tables of a qmd index the plugin reads: documents and content."""
    path = home / "cache" / "qmd" / "index.sqlite"
    path.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(path)
    c.executescript("drop table if exists documents; drop table if exists content;"
                    "create table documents(id integer primary key, collection text, path text, title text, hash text, active integer);"
                    "create table content(hash text primary key, doc text);")
    for name in SECTIONS:
        root = shelf / ("the-" + name)
        for p in sorted(root.rglob("*.md")):
            text = p.read_text(encoding="utf-8")
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
            title = next((line.lstrip("# ").strip() for line in text.splitlines() if line.startswith("#")), p.stem)
            c.execute("insert into documents(collection, path, title, hash, active) values (?, ?, ?, ?, 1)",
                      (name, p.relative_to(root).as_posix(), title, digest))
            c.execute("insert or ignore into content values (?, ?)", (digest, text))
    c.commit()
    c.close()


def quoted(text) -> str:
    return "'" + str(text).replace("'", "'\\''") + "'"


def install_qmd(home: Path, shelf: Path, env: dict, real: "str | None") -> str:
    """The qmd command of the run — a small shell script in the temporary home; with a real qmd its index is made by qmd itself."""
    command = home / "qmd"
    stub = f"exec {quoted(sys.executable)} -S {quoted(HERE / 'stub_qmd.py')} \"$@\"\n"
    if real:
        for name in SECTIONS:
            subprocess.run([real, "collection", "add", str(shelf / ("the-" + name)), "--name", name], env=env, check=True, capture_output=True)
        command.write_text(f"#!/bin/sh\nif [ \"$1\" = vsearch ]; then {stub.strip()}; fi\nexec {quoted(real)} \"$@\"\n", encoding="utf-8")
    else:
        build_index(shelf, home)
        command.write_text("#!/bin/sh\n" + stub, encoding="utf-8")
    os.chmod(command, 0o755)
    return quoted(command)


def section(title: str) -> None:
    print(f"\n===== {title} =====", flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="The measurement on an invented memory: how it runs and how its report reads.")
    ap.add_argument("--stub-qmd", action="store_true", help="use the stand-in even when qmd is installed")
    ap.add_argument("--show-regression", action="store_true", help="then remove one note and measure again: exit code 1")
    ap.add_argument("--calibrate", action="store_true", help="then run both calibrations on the same memory")
    ap.add_argument("--report", metavar="FILE", help="keep the full report (markdown)")
    a = ap.parse_args(argv)
    sys.path.insert(0, str(HERE))
    import stubs

    real = None if a.stub_qmd else shutil.which("qmd")
    tmp = Path(tempfile.mkdtemp(prefix="lim-graph-demo-"))
    reference = Path(tempfile.mkdtemp(prefix=".demo-", dir=EVAL))       # eval.py keeps a reference inside eval/ only
    server, url = stubs.serve()
    hold = None
    try:
        home, shelf = tmp / "home", tmp / "shelf"
        (home / "lim-graph").mkdir(parents=True)
        # a clean environment: no key, no proxy and no path of the real home gets into the run
        env = {k: os.environ[k] for k in ("PATH", "LANG", "LC_ALL", "TMPDIR") if k in os.environ}
        env.update({"HOME": str(home), "HERMES_HOME": str(home), "XDG_CACHE_HOME": str(home / "cache"),
                    "XDG_CONFIG_HOME": str(home / "config"), "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8",
                    "LIM_EVAL_EMBEDDING_URL": url + "/embeddings", "LIM_EVAL_EMBEDDING_MODEL": MODEL})
        config = {"endpoint": url + "/rerank", "rerank": {"model": ""}, **FLOORS}      # an empty model: no cloud reranker
        (home / "lim-graph" / "relevance.json").write_text(json.dumps(config), encoding="utf-8")
        build_memory(home)
        copy_notes(shelf)
        env["LIM_QMD_CLI"] = install_qmd(home, shelf, env, real)
        # qmd keeps its index in the WAL mode, and the Python of macOS cannot open such a file read-only while nobody else has it
        # open: this connection stays for the whole run
        hold = sqlite3.connect(home / "cache" / "qmd" / "index.sqlite")
        hold.execute("select count(*) from documents").fetchone()

        def python(*args) -> int:
            return subprocess.run([sys.executable, *map(str, args)], env=env).returncode

        section("DEMONSTRATION on an invented lighthouse crew")
        print("It shows that the measurement runs and how to read it. It is NOT a measurement of the quality of the memory:\n"
              "the set is small, made up together with the notes, and the services are stand-ins (so are the times of the answer).\n"
              f"  qmd, word search:   {'the installed qmd over a temporary index' if real else 'A STUB (stub_qmd.py), not qmd'}\n"
              "  qmd, vector search: A STUB (words, not meaning)\n"
              "  embeddings:         A STUB (words, not meaning)\n"
              "  reranker:           A STUB (the share of the question's words found in a record)", flush=True)
        # the vectors of the facts are made by an explicit command, never by a recall: here it is given for the user
        made = subprocess.run([sys.executable, "-c", "import json, os, sys; sys.path.insert(0, sys.argv[1]); from limgraph import core; "
                               "s = core.Service(settings={'embedding_url': os.environ['LIM_EVAL_EMBEDDING_URL'], "
                               "'embedding_model': os.environ['LIM_EVAL_EMBEDDING_MODEL']}); print(json.dumps(s.reembed()))", str(EVAL.parent)],
                              env=env, capture_output=True, text=True)
        if made.returncode or json.loads(made.stdout).get("error"):
            print("Failed: the vectors of the facts were not made\n" + made.stdout + made.stderr)
            return 2

        sets = ("--questions", HERE / "questions.tsv", "--negatives", HERE / "negatives.tsv")
        report = Path(a.report).expanduser().resolve() if a.report else tmp / "eval-report.md"
        measure = (EVAL / "eval.py", *sets, "--baseline", reference / "baseline.json", "--report", report, "--replay", "6")
        section("the measurement: eval.py --replay 6")
        code = python(*measure)
        if code == 0:
            print("\nHow to read it. Exit code 0 on a first run means that the run is sound, no negative question brought a record, and\n"
                  "the misses above became the reference. A later run with a miss that is not among them ends with code 1.\n"
                  "Every miss has its reason, and the full report helps to tell them apart: d17 — the right fact is below the floor; d26 —\n"
                  "the document lies in a section the route of the question did not search («Misses by section»); d29 — a paraphrase,\n"
                  "and a stand-in sees shared words only; d30 is marked a known miss in questions.tsv and is outside the tally.\n"
                  "The row «qmd» counts the questions about facts as well, which no document can answer: read the row under it.\n"
                  "With so few questions the «±» beside a share is wide: a change smaller than it says nothing.", flush=True)
        if code != 2 and a.calibrate:
            section("the floor of the paraphrase channel: calibrate_facts.py")
            python(EVAL / "calibrate_facts.py", *sets)
            section("the floors of a cloud reranker: calibrate_rerank.py (the «cloud» is the same stand-in)")
            env.update({"LIM_DEMO_KEY": "demo", "LIM_GRAPH_CLOUD": "1"})      # the consent and the key of the stand-in: nothing leaves the machine
            local = dict(config)
            config["rerank"] = {"endpoint": url + "/rerank", "model": "demo-word-overlap", "api_key_env": "LIM_DEMO_KEY"}
            (home / "lim-graph" / "relevance.json").write_text(json.dumps(config), encoding="utf-8")
            python(EVAL / "calibrate_rerank.py", *sets, "--out", tmp / "calibration.json")
            for name in ("LIM_DEMO_KEY", "LIM_GRAPH_CLOUD"):
                del env[name]
            table = tmp / "calibration.md"
            if table.is_file():                     # the part of its report that answers «what would another floor of the documents give»
                text = table.read_text(encoding="utf-8")
                print("\nFrom its report, the floor `qmd` of the documents:\n" + text.partition("### `qmd`\n")[2].partition("###")[0].rstrip())
                print(f"The demonstration runs with {FLOORS['qmd']}, set by hand. Below the proposal the negatives become false, far above it hits are lost.")
            (home / "lim-graph" / "relevance.json").write_text(json.dumps(local), encoding="utf-8")
        if code == 0 and a.show_regression:
            section(f"one note is gone ({'/'.join(REMOVED)}), the same measurement again")
            (shelf / ("the-" + REMOVED[0]) / REMOVED[1]).unlink()
            if real:
                subprocess.run([real, "update"], env=env, check=True, capture_output=True)
            else:
                build_index(shelf, home)
            code = python(*measure)
        print(f"\nThe full report: {report}" if a.report else "\nThe full report, with a table of every question: add --report FILE.")
        return code
    finally:
        if hold is not None:
            hold.close()
        server.shutdown()
        server.server_close()
        shutil.rmtree(reference, ignore_errors=True)
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
