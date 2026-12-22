"""Tests of the measurement on a temporary home: synthetic state.db and memory_store.db, a synthetic
qmd index, a stub qmd CLI, a stub embedding endpoint and a stub reranker — the real stores and services are
neither read nor written. Standard library only.

The reference file is the one thing that must live inside eval/, so every test keeps its baseline.json in a
temporary subdirectory of eval/ (removed with the test class).

Run: python3 eval/test_eval.py
"""
from __future__ import annotations

import calendar
import contextlib
import http.server
import io
import json
import os
import re
import shlex
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

EVAL = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL))
sys.path.insert(0, str(EVAL.parent))
import build_questions as bq  # noqa: E402
import eval as eval_mod  # noqa: E402
import replay  # noqa: E402
from limgraph import core, docs as doclib, relevance  # noqa: E402

RETIRED_LINE = "Status: no longer valid"        # a retired marker of limgraph.relevance.DEFAULT_MARKERS
T0 = calendar.timegm((2024, 12, 1, 10, 0, 0))     # 2024-12-01 10:00:00 UTC — recording time of fact 1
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
STUBS = {
    "ok": '#!/bin/sh\ncase "$2" in *note*) echo \'[{"file": "qmd://notes/a.md"}]\' ;; *) echo "[]" ;; esac\n',
    "dead": "#!/bin/sh\necho 'index locked' >&2\nexit 3\n",
    "empty": "#!/bin/sh\necho '[]'\n",
}
QUESTIONS = [("q1", "where are the notes about the pantry kept", "doc:notes/a.md", "", "fact"),
             ("q2", "which notes does the search show", "note:a", "", "environment")]
MISSED = ("q3", "where are the notes about the warehouse", "doc:notes/b.md", "", "fact")
NEGATIVE = ("x1", "what is my locker code?", "", "not in memory", "no-answer")
SECOND_NEGATIVE = ("x2", "where did we moor last summer?", "", "not in memory", "no-answer")


class _Embed(http.server.BaseHTTPRequestHandler):
    """Stub of the local embedding endpoint: always the same vector."""

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        body = json.dumps({"data": [{"embedding": [0.0, 1.0]}]}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


class _Rerank(http.server.BaseHTTPRequestHandler):
    """Stub of the local reranker (Cohere format): a document sharing a word of 4+ letters with the query
    scores high, any other low; ``force`` fixes every score; ``fail`` answers 500 (the reranker is down).
    The floor of the qmd channel is 0.30, the floors of facts are 0.02/0.03: ``low`` passes the facts and
    drops the documents, so the tests tell the qmd floor from the floors of the assoc channels."""

    high, low, force, fail = 0.9, 0.001, None, False
    servers: list = []                                           # the server that got every request: the cloud stub is told from the local one

    def do_POST(self):
        _Rerank.servers.append(self.server)
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        if self.fail:
            self.send_response(500)
            self.end_headers()
            return
        words = {w[:5] for w in re.findall(r"\w{4,}", str(body.get("query", "")).lower())}     # a 5-letter stem
        results = []
        for i, text in enumerate(body.get("documents") or []):
            if self.force is not None:
                score = self.force
            else:
                score = self.high if words & {w[:5] for w in re.findall(r"\w{4,}", str(text).lower())} else self.low
            results.append({"index": i, "relevance_score": score})
        out = json.dumps({"results": results}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *args):
        pass


class _Boom:
    """A broken replay module: an exception the measurement does not expect."""

    ReplayError = replay.ReplayError

    @staticmethod
    def run_replay(*args, **kwargs):
        raise RuntimeError("boom")


def make_dbs(home: Path) -> None:
    f = sqlite3.connect(home / "memory_store.db")
    f.executescript(FACTS_DB)
    for fid, text in ((1, "The keeper grows tomatoes and basil in the greenhouse"),                      (2, "The dinghy with blue oars belongs to the crew"),
                      (3, "The user reads the news in the mornings")):
        f.execute("insert into facts(fact_id, content) values (?, ?)", (fid, text))
    for vid, fid, rec, sid in ((1, 1, "2024-12-01 10:00:00", "s1"), (2, 2, "2024-12-01 10:05:00", "s1"),
                               (3, 3, "2024-12-01 10:05:00", "s-old")):
        f.execute("insert into fact_versions(version_id, fact_id, seq, content, status, recorded_at, src_origin, "
                  "src_session_id) values (?, ?, 1, 'version text', 'current', ?, 'said', ?)", (vid, fid, rec, sid))
    f.execute("insert into facts_fts(facts_fts) values('rebuild')")
    f.commit()
    f.close()
    s = sqlite3.connect(home / "state.db")
    s.executescript(STATE_DB)
    s.execute("insert into sessions values ('s1', 'local', 'test', ?, NULL)", (T0 - 3600,))
    s.executemany("insert into messages(id, session_id, role, content, timestamp, _compressed_summary, active) "
                  "values (?, 's1', ?, ?, ?, ?, ?)", [
        (1, "user", "I read the news in the mornings", T0 - 100, 0, 1),                       # nothing recorded after it
        (2, "user", "CONTEXT COMPRESSION: The keeper grows tomatoes", T0 - 90, 1, 1),         # service message in the user role
        (3, "user", "The keeper grows melons", T0 - 80, 0, 0),                          # inactive
        (4, "user", "The keeper grows tomatoes and basil in the greenhouse, it is a pastime", T0 - 10, 0, 1),   # turn of fact 1
        (5, "user", "Remember this", T0 + 200, 0, 1),                                    # turn of fact 2
        (6, "assistant", "Recorded a fact about the oars", T0 + 210, 0, 1),
    ])
    s.execute("insert into messages_fts(messages_fts) values('rebuild')")
    s.commit()
    s.close()


INDEX_DOCS = [("notes", "a.md", "Note A", "The notes about the pantry are kept in the archive")]
MANY_DOCS = [("notes", "d%d.md" % i, "Note %d" % i, "note number %d" % i) for i in range(1, 7)]


def make_qmd_index(home: Path, docs) -> None:
    """A synthetic qmd index where the eval reads the document texts from: documents + content, as qmd keeps them."""
    p = home / "cache" / "qmd" / "index.sqlite"     # never the real cache: the file is replaced
    p.parent.mkdir(parents=True, exist_ok=True)
    p.unlink(missing_ok=True)
    c = sqlite3.connect(p)
    c.executescript("create table documents(id integer primary key, collection text, path text, title text, hash text, active integer);"
                    "create table content(hash text primary key, doc text);")
    for i, (coll, path, title, body) in enumerate(docs):
        c.execute("insert into documents values (?, ?, ?, ?, ?, 1)", (i + 1, coll, path, title, "h%d" % i))
        c.execute("insert into content values (?, ?)", ("h%d" % i, body))
    c.commit()
    c.close()


MANY_STUB = "#!/bin/sh\necho '%s'\n" % json.dumps([{"file": "qmd://notes/d%d.md" % i} for i in range(1, 7)])


@contextlib.contextmanager
def no_key():
    """No key of the cloud in this block: the environment alone and the variable absent — limgraph.secrets would find the
    real one in the environment file of Hermes, and a test must never reach the cloud."""
    with mock.patch.object(relevance.secrets, "_ENV", {}), mock.patch.dict(os.environ):
        os.environ.pop("LIM_GRAPH_CLOUD", None)
        os.environ.pop(relevance.DEFAULT_RERANK["api_key_env"], None)
        yield


class Measure(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = http.server.HTTPServer(("127.0.0.1", 0), _Embed)
        cls.embed_url = "http://127.0.0.1:%d/v1/embeddings" % cls.server.server_address[1]
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.addClassCleanup(cls.server.shutdown)
        cls.addClassCleanup(cls.server.server_close)
        cls.rerank = http.server.HTTPServer(("127.0.0.1", 0), _Rerank)
        cls.rerank_url = "http://127.0.0.1:%d/v1/rerank" % cls.rerank.server_address[1]
        threading.Thread(target=cls.rerank.serve_forever, daemon=True).start()
        cls.addClassCleanup(cls.rerank.shutdown)
        cls.addClassCleanup(cls.rerank.server_close)
        cls.cloud = http.server.HTTPServer(("127.0.0.1", 0), _Rerank)             # the stand-in of the cloud: the same stub, its own counter
        cls.cloud_url = "http://127.0.0.1:%d/v1/rerank" % cls.cloud.server_address[1]
        threading.Thread(target=cls.cloud.serve_forever, daemon=True).start()
        cls.addClassCleanup(cls.cloud.shutdown)
        cls.addClassCleanup(cls.cloud.server_close)
        cls.in_eval = Path(tempfile.mkdtemp(prefix=".test-", dir=EVAL))     # the reference must live inside eval/
        cls.addClassCleanup(shutil.rmtree, cls.in_eval, ignore_errors=True)

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="lim-eval-test-")
        self.addCleanup(self._tmp.cleanup)
        key = no_key()
        key.__enter__()                                 # enterContext needs Python 3.11
        self.addCleanup(key.__exit__, None, None, None)   # the cloud is never reached from a test: the key is the environment alone, and the variable is absent
        self.home = Path(self._tmp.name)
        self.cli = {}
        for name, body in STUBS.items():
            p = self.home / ("qmd-" + name)
            p.write_text(body, encoding="utf-8")
            os.chmod(p, 0o755)
            self.cli[name] = str(p)
        make_dbs(self.home)
        make_qmd_index(self.home, INDEX_DOCS)
        (self.home / "lim-graph").mkdir()
        (self.home / "lim-graph" / "relevance.json").write_text(json.dumps({"endpoint": self.rerank_url, "rerank": {"model": ""}}),
                                                                encoding="utf-8")       # the local stub alone: an empty model turns the cloud off
        for attr, value in (("force", None), ("fail", False), ("high", 0.9)):
            setattr(_Rerank, attr, value)                                   # the stub is shared by the class
            self.addCleanup(setattr, _Rerank, attr, value)
        self.q = self.home / "questions.tsv"
        self.n = self.home / "negatives.tsv"
        self.b = self.in_eval / (self._testMethodName + ".json")
        self.rep = self.home / "eval-report.md"
        self.questions(QUESTIONS)
        self.negatives([NEGATIVE])

    def tsv(self, path: Path, rows) -> None:
        path.write_text("".join("\t".join(r) + "\n" for r in rows), encoding="utf-8")

    def questions(self, rows) -> None:
        self.tsv(self.q, rows)

    def negatives(self, rows) -> None:
        self.tsv(self.n, rows)

    def env(self, stub: str = "ok", embed: str | None = None) -> dict:
        return {"HERMES_HOME": str(self.home), "XDG_CACHE_HOME": str(self.home / "cache"),
                "XDG_CONFIG_HOME": str(self.home / "config"), "no_proxy": "127.0.0.1,localhost",
                "LIM_QMD_CLI": shlex.quote(self.cli[stub]),
                "LIM_EVAL_EMBEDDING_URL": embed or self.embed_url, "LIM_EVAL_EMBEDDING_MODEL": "stub-embedder"}

    def argv(self, baseline: Path | None = None) -> list:
        return ["--questions", str(self.q), "--negatives", str(self.n), "--baseline", str(baseline or self.b),
                "--report", str(self.rep)]

    def run_eval(self, *args, stub: str = "ok", embed: str | None = None, baseline: Path | None = None):
        out = io.StringIO()
        with mock.patch.dict(os.environ, self.env(stub, embed)), contextlib.redirect_stdout(out):
            code = eval_mod.main([*args, *self.argv(baseline)])
        return code, out.getvalue()

    def baseline(self) -> dict:
        return json.loads(self.b.read_text(encoding="utf-8"))

    def test_without_a_key_or_with_an_empty_model_the_cloud_is_not_called(self):
        """The cloud is named in the configuration and the key is in the environment: an empty model keeps every call of the
        whole measurement on the local stub — the counter of the cloud stub stays empty."""
        _Rerank.servers.clear()
        (self.home / "lim-graph" / "relevance.json").write_text(
            json.dumps({"endpoint": self.rerank_url, "rerank": {"model": "", "endpoint": self.cloud_url}}), encoding="utf-8")
        with mock.patch.dict(os.environ, {relevance.DEFAULT_RERANK["api_key_env"]: "***", "LIM_GRAPH_CLOUD": "1"}):
            code, out = self.run_eval()
        self.assertEqual(code, 0, out)
        self.assertEqual([s for s in _Rerank.servers if s is self.cloud], [])
        self.assertTrue(any(s is self.rerank for s in _Rerank.servers))         # the local stub did the work

    def write_baseline(self, data: dict) -> None:
        self.b.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    def rewrite_fact(self, fid: int, text: str) -> None:
        c = sqlite3.connect(self.home / "memory_store.db")
        c.execute("update facts set content=? where fact_id=?", (text, fid))
        c.execute("insert into facts_fts(facts_fts) values('rebuild')")
        c.commit()
        c.close()

    # ---- exit code 0 -----------------------------------------------------------------------------------------
    def test_pass_twice_writes_reference_report_and_checksum(self):
        code, out = self.run_eval()
        self.assertEqual(code, 0, out)
        base = self.baseline()
        self.assertEqual(base["misses"], {"assoc_seeds": [], "assoc_all": [], "qmd": []})
        self.assertEqual(base["false_positives"], [])
        self.assertEqual(base["known_misses"], [])
        self.assertEqual((base["questions"], base["negatives"]), (2, 1))
        self.assertEqual((base["question_ids"], base["negative_ids"]), (["q1", "q2"], ["x1"]))
        self.assertEqual((base["format"], len(base["checksum"])), (2, 64))
        self.assertEqual(base["last"], {"at": base["updated_at"], "code": 0})
        code, out = self.run_eval("--json")                      # the checksum of the saved reference verifies
        self.assertEqual(code, 0, out)
        data = json.loads(out)
        self.assertEqual(data["hits"]["assoc_all"], {"hit": 2, "of": 2})
        self.assertEqual(data["hits"]["qmd"], {"hit": 2, "of": 2})
        self.assertEqual(data["by_type"]["fact"]["qmd"], {"hit": 1, "of": 1, "interval_pp": 0.0})
        self.assertEqual(data["by_type"]["environment"]["assoc_seeds"], {"hit": 1, "of": 1, "interval_pp": 0.0})
        self.assertEqual((data["baseline_path"], data["baseline"]["hit"], data["baseline"]["of"]), (str(self.b), 2, 2))
        self.assertEqual(set(data["hits"]), set(eval_mod.CHANNELS))          # the baseline is apart from the channels
        text = self.rep.read_text(encoding="utf-8")
        self.assertIn("0 — passed", text)
        self.assertIn("Neighbouring runs", text)
        self.assertEqual(len(self.baseline()["history"]), 2)

    # ---- the parallel mode ------------------------------------------------------------------------------------
    @staticmethod
    def _without_times(value):
        """The JSON of a run without what changes from run to run: the times of the channels and the stamps."""
        if isinstance(value, dict):
            return {k: Measure._without_times(v) for k, v in value.items() if k not in ("timing", "at", "updated_at", "history", "notes", "reference", "replay_reference")}
        if isinstance(value, list):
            return [Measure._without_times(v) for v in value]
        return value

    def test_the_parallel_mode_measures_what_the_sequential_one_does(self):
        """LIM_EVAL_WORKERS (6 by default): the questions run through a pool of threads, one Service per thread. The rows of
        the report, the counters, the reference and the JSON of the run are those of the sequential mode (LIM_EVAL_WORKERS=1)
        in the order of the set; the report names the mode; the calls really overlap; the times of the channels stay the
        times of the calls themselves."""
        real = core.Service.recall
        lock, seen = threading.Lock(), {"now": 0, "max": 0}

        def slow(self, q, **kw):                 # 60 ms per call: three questions of the set meet in the pool
            with lock:
                seen["now"] += 1
                seen["max"] = max(seen["max"], seen["now"])
            try:
                time.sleep(0.06)
                return real(self, q, **kw)
            finally:
                with lock:
                    seen["now"] -= 1

        def run(workers: str):
            out = io.StringIO()
            with mock.patch.object(core.Service, "recall", slow), mock.patch.dict(os.environ, {**self.env(), "LIM_EVAL_WORKERS": workers}), \
                    contextlib.redirect_stdout(out):
                code = eval_mod.main(["--json", *self.argv()])
            return code, json.loads(out.getvalue()), self.rep.read_text(encoding="utf-8")

        self.assertEqual((eval_mod.DEFAULT_WORKERS, eval_mod.workers_count()), (6, 6))          # the default of a fresh environment
        with mock.patch.dict(os.environ, {"LIM_EVAL_WORKERS": "many"}):
            self.assertEqual(eval_mod.workers_count(), 6)                                        # crooked — the default
        with mock.patch.dict(os.environ, {"LIM_EVAL_WORKERS": "0"}):
            self.assertEqual(eval_mod.workers_count(), 1)                                        # never below one
        code, one, text_one = run("1")
        self.assertEqual((code, seen["max"]), (0, 1))
        self.assertIn("mode: sequential; the times are per call", text_one)
        base_one = self.baseline()
        seen["max"] = 0
        code, six, text_six = run("6")
        self.assertEqual(code, 0)
        self.assertGreater(seen["max"], 1)                                                       # the calls ran at once
        self.assertIn("mode: parallel, 6 workers; the times are per call", text_six)
        self.assertEqual(self._without_times(six), self._without_times(one))                      # the same result, the same order

        def stable(text):                                                                       # the report without the stamp, the times and the list of the neighbouring runs
            out = []
            for line in text.split("Neighbouring runs")[0].splitlines():
                cells = [c.strip() for c in line.strip("|").split("|")] if line.startswith("|") else []
                if line.startswith(("Run:", "Time of the answer", "mode:")) or any(re.fullmatch(r"\d+[.,]\d+", c) for c in cells):
                    continue
                out.append(line)
            return out
        self.assertEqual(stable(text_six), stable(text_one))
        base_six = self.baseline()
        for key in ("misses", "false_positives", "known_misses", "question_ids", "negative_ids", "checksum"):
            self.assertEqual(base_six[key], base_one[key], key)
        self.assertEqual(len(base_six["history"]), 2)
        # the same question twice in the set: in the pool it is vectorised once — the cache of the question vectors is one
        # dictionary for all the threads (core.Service._qvec), so both rows meet one and the same vector and one result
        self.questions(QUESTIONS + [("q3", QUESTIONS[0][1], QUESTIONS[0][2], "", QUESTIONS[0][4])])
        texts_of = {QUESTIONS[0][1], QUESTIONS[1][1], NEGATIVE[1]}
        asked, real_with = [], core.Service._embed_with

        def counting(self, emb, texts):
            asked.extend(t for t in texts if t in texts_of)
            return real_with(self, emb, texts)

        out = io.StringIO()
        with mock.patch.object(core.Service, "_embed_with", counting), mock.patch.dict(os.environ, {**self.env(), "LIM_EVAL_WORKERS": "6"}), \
                contextlib.redirect_stdout(out):
            code = eval_mod.main(["--json", *self.argv()])
        self.assertEqual(code, 0, out.getvalue())
        self.assertEqual(sorted(asked), sorted(texts_of))                                        # every distinct question once, however many rows ask it
        data = json.loads(out.getvalue())
        self.assertEqual(data["routes"]["q3"], data["routes"]["q1"])
        self.assertEqual(data["timing"]["per_question"]["q3"]["assoc"] > 0, True)

    def test_the_report_counts_the_questions_answered_on_the_fallback_scale(self):
        """A channel that answered partly — the vector search off, the local scale after a failure of the cloud — is not a broken
        run: the report counts such questions in one line with their ids and
        the JSON keeps the marks."""
        real = core.Service.recall

        def partly(self, q, **kw):
            r = real(self, q, **kw)
            if q == QUESTIONS[0][1]:                      # the first question of the set: as if the cloud of the embeddings had failed on it
                r["degraded"] = ["meaning seeds: the vector of the question was made by the local model"]
            return r

        out = io.StringIO()
        with mock.patch.object(core.Service, "recall", partly), mock.patch.dict(os.environ, self.env()), contextlib.redirect_stdout(out):
            code = eval_mod.main(["--json", *self.argv()])
        self.assertEqual(code, 0, out.getvalue())
        self.assertIn(f"questions answered on the fallback scale (degraded): 1: {QUESTIONS[0][0]} (meaning seeds).", self.rep.read_text(encoding="utf-8"))
        self.assertEqual(json.loads(out.getvalue())["degraded"], {QUESTIONS[0][0]: ["meaning seeds: the vector of the question was made by the local model"]})
        self.b.unlink()
        self.rep.unlink()
        with mock.patch.dict(os.environ, self.env()), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(eval_mod.main(self.argv()), 0)
        self.assertIn("questions answered on the fallback scale (degraded): 0.", self.rep.read_text(encoding="utf-8"))

    # ---- exit code 2: broken measurement --------------------------------------------------------------------
    def test_dead_qmd_is_broken_and_keeps_the_reference(self):
        code, out = self.run_eval(stub="dead")
        self.assertEqual(code, 2)
        self.assertIn("qmd", out)
        self.assertFalse(self.b.exists())                        # a broken run sets no reference
        self.assertEqual(self.run_eval()[0], 0)
        before = self.b.read_bytes()
        code, out = self.run_eval(stub="dead")
        self.assertEqual(code, 2)
        self.assertEqual(self.b.read_bytes(), before)            # and leaves an existing one untouched
        self.assertIn("2 — broken measurement", self.rep.read_text(encoding="utf-8"))

    def test_silent_qmd_is_broken(self):
        code, out = self.run_eval(stub="empty")
        self.assertEqual(code, 2)
        self.assertIn("qmd is empty on every question", out)

    # ---- the qmd channel under the shared relevance floor (limgraph.relevance) -----------------------------
    def stub_cli(self, name: str, body: str) -> str:
        p = self.home / ("qmd-" + name)
        p.write_text(body, encoding="utf-8")
        os.chmod(p, 0o755)
        self.cli[name] = str(p)
        return str(p)

    def test_qmd_floor_drops_the_low_and_pulls_the_next_survivor(self):
        cli = [self.stub_cli("many", MANY_STUB)]
        make_qmd_index(self.home, MANY_DOCS[:2] + [("notes", "d3.md", "About another thing", "a low document without the needed words")]
                       + MANY_DOCS[3:])
        with mock.patch.dict(os.environ, self.env()):
            docs, raw, retired = eval_mod.qmd("note number", 5, cli)
            self.assertEqual(retired, [])                                # no retired document in the pool
            self.assertEqual(raw, 6)                                     # the pool before the floor
            self.assertEqual(docs, ["notes/d%d.md" % i for i in (1, 2, 4, 5, 6)])   # d3 below 0.30, d6 pulled in
            _Rerank.force = 0.1                                          # below the document floor 0.30, above the floors of facts
            self.assertEqual(eval_mod.qmd("note number", 5, cli), ([], 6, []))
            _Rerank.force = None
            off = relevance.RelevanceFilter(config={"enabled": False, "floors": dict(relevance.DEFAULT_FLOORS), "warnings": []},
                                             scorer=object())
            self.assertEqual(eval_mod.qmd("note number", 5, cli, flt=off)[0], ["notes/d%d.md" % i for i in (1, 2, 3, 4, 5)])

    def test_qmd_floor_every_document_below_is_an_empty_channel_not_a_false_hit(self):
        self.stub_cli("all", "#!/bin/sh\necho '[{\"file\": \"qmd://notes/a.md\"}]'\n")   # qmd answers every question
        _Rerank.high = 0.1                                               # every document below the floor 0.30
        code, out = self.run_eval("--json", stub="all")
        self.assertEqual(code, 0, out)                                   # BM25 candidates exist: the run is not broken
        data = json.loads(out)
        self.assertEqual(data["hits"]["qmd"], {"hit": 0, "of": 2})       # the channel is empty on every question
        self.assertEqual(data["false_positives"], [])                    # the negative question is not false
        self.assertEqual(self.baseline()["misses"]["qmd"], ["q1", "q2"])

    def test_qmd_reranker_down_is_broken(self):
        _Rerank.fail = True
        code, out = self.run_eval()
        self.assertEqual(code, 2)
        self.assertIn("reranker is unavailable", out)
        self.assertFalse(self.b.exists())                                # «no false hits» of a dead reranker is not a pass

    def test_assoc_recall_without_filter_is_broken(self):
        """The batch of the recall alone came back unfiltered (relevance_filter unavailable) while the qmd channel
        is fine: the assoc channels would be measured without the floor — code 2, no reference."""
        down = {"seeds": [], "results": [], "sessions": [], "retired": [], "statuses": {}, "relevance": {},
                "nothing_found": True, "relevance_filter": relevance.STATUS_UNAVAILABLE, "floors": {}, "notes": [],
                "warning": "relevance not assessed: the reranker is unavailable (IncompleteRead: a broken answer) — "
                           "candidates go out unfiltered in native order"}
        with mock.patch.object(core.Service, "recall", lambda self, q, **kw: dict(down, query=q)):
            code, out = self.run_eval()
        self.assertEqual(code, 2, out)
        self.assertIn("BROKEN MEASUREMENT: q1: recall without the floor (q1): relevance not assessed", out)
        self.assertIn("a broken answer", out)
        self.assertFalse(self.b.exists())

    def test_qmd_retired_document_leaves_the_top_k_and_is_never_a_false_hit(self):
        make_qmd_index(self.home, INDEX_DOCS + [("notes", "old.md", "An old note",
                                                 "The notes about the pantry. " + RETIRED_LINE + "\n")])
        both = [self.stub_cli("retired", "#!/bin/sh\necho '%s'\n" % json.dumps(
            [{"file": "qmd://notes/old.md"}, {"file": "qmd://notes/a.md"}]))]
        only_old = [self.stub_cli("only-old", "#!/bin/sh\necho '[{\"file\": \"qmd://notes/old.md\"}]'\n")]
        _Rerank.force = 0.9                                            # both above the floor: only the status tells them apart
        with mock.patch.dict(os.environ, self.env()):
            docs, raw, retired = eval_mod.qmd("notes", 5, both)
            self.assertEqual((raw, docs, retired), (2, ["notes/a.md"], ["notes/old.md"]))
            self.assertEqual(eval_mod.qmd("notes", 5, only_old), ([], 1, ["notes/old.md"]))   # the retired-only case
        self.negatives([("x1", "and do I have notes about the pantry?", "note:old", "a retired record must not come back", "no-answer")])
        code, out = self.run_eval("--json", stub="retired")
        self.assertEqual(code, 0, out)                                # the retired note in the pool is not a false hit
        data = json.loads(out)
        self.assertEqual((data["false_positives"], data["retired"]), ([], 6))   # the retired note leaves in both document paths — the qmd channel and the assoc recall — once per question each
        self.assertEqual(data["hits"]["qmd"], {"hit": 2, "of": 2})           # the acting note is still found
        self.assertIn("Retired records (left the top-5 for a separate list — the document channel and the seeds/results of assoc; "
                      "never a hit or a false hit): 6.", self.rep.read_text(encoding="utf-8"))

    def test_unreadable_state_db_is_broken(self):
        (self.home / "state.db").write_bytes(b"this is not a sqlite database at all " * 40)
        code, out = self.run_eval()
        self.assertEqual(code, 2)
        self.assertIn("state.db", out)

    # ---- the route of the qmd channel (core.route_of → docs.lookup), recall_all@5, the time of the answer ------
    def recording_cli(self, name: str, hits: list) -> str:
        """A stub qmd that writes every call to $HERMES_HOME/qmd-calls.log and answers ``hits`` when the query
        holds «note», else an empty list."""
        body = ('#!/bin/sh\necho "$*" >> "$HERMES_HOME/qmd-calls.log"\n'
                'case "$2" in *note*) echo %s ;; *) echo "[]" ;; esac\n' % shlex.quote(json.dumps(hits)))
        return self.stub_cli(name, body)

    def qmd_calls(self, verb: str) -> list:
        """The collections of every ``qmd <verb>`` call of the recording stub, in order."""
        calls = []
        for line in (self.home / "qmd-calls.log").read_text(encoding="utf-8").splitlines():
            parts = shlex.split(line)
            if parts and parts[0] == verb:
                calls.append([parts[i + 1] for i, t in enumerate(parts) if t == "-c"])
        return calls

    def test_qmd_channel_searches_the_collections_of_the_route(self):
        """The qmd channel is limgraph.docs.lookup with the sections of the route: core.route_of when core.py has it
        (the sections without qmd collections — facts — are not passed), else the route «unclear»."""
        A = [{"file": "qmd://notes/a.md"}]
        cli = [self.recording_cli("rec", A)]
        make_qmd_index(self.home, INDEX_DOCS + [("journal", "day.md", "Day", "a day"), ("tasks", "t.md", "Task", "a task")])   # a section without a collection in the index is not searched
        spy = mock.patch.object(doclib, "lookup", wraps=doclib.lookup)
        with spy as lookup, mock.patch.object(core, "route_of", None, create=True), \
                mock.patch.dict(os.environ, self.env()):
            self.assertEqual(eval_mod.route_of("where are the notes"), ("unclear", ("notes", "journal", "tasks")))
            self.assertEqual(eval_mod.qmd("where are the notes about the pantry kept", 5, cli), (["notes/a.md"], 1, []))
            self.assertEqual(lookup.call_args.kwargs["sections"], ("notes", "journal", "tasks"))
            self.assertEqual((lookup.call_args.kwargs["n"], lookup.call_args.kwargs["vectors"]), (5, True))
        searched = {c for call in self.qmd_calls("search") for c in call}
        self.assertEqual((searched, self.qmd_calls("vsearch")),
                         ({"notes", "journal", "tasks"}, [["notes", "journal", "tasks"]]))
        (self.home / "qmd-calls.log").unlink()
        route = mock.patch.object(core, "route_of", lambda q: ("decision", ("notes", "tasks", "facts")), create=True)
        with route, mock.patch.dict(os.environ, self.env()):
            self.assertEqual(eval_mod.route_of("x"), ("decision", ("notes", "tasks")))      # facts are outside qmd
            docs, raw, retired = eval_mod.qmd("where are the notes about the pantry kept", 5, cli)
        self.assertEqual((docs, raw, retired), (["notes/a.md"], 1, []))
        self.assertEqual({c for call in self.qmd_calls("search") for c in call}, {"notes", "tasks"})
        self.assertEqual(self.qmd_calls("vsearch"), [["notes", "tasks"]])
        with mock.patch.object(core, "route_of", lambda q: ("fact", ("facts",)), create=True):
            self.assertEqual(eval_mod.route_of("x"), ("unclear", ("notes", "journal", "tasks")))
        with mock.patch.object(core, "route_of", None, create=True):    # the whole run without a router: the default route
            code, out = self.run_eval("--json")
        self.assertEqual(code, 0, out)
        self.assertEqual(json.loads(out)["routes"]["q1"], {"type": "unclear",
                         "sections": ["notes", "journal", "tasks"], "collections": ["notes", "journal", "tasks"]})

    def test_route_of_failing_is_broken(self):
        def boom(q):
            raise RuntimeError("boom")
        self.stub_cli("ok", STUBS["ok"])
        with mock.patch.object(core, "route_of", boom, create=True):
            code, out = self.run_eval()
        self.assertEqual(code, 2)
        self.assertIn("q1: route_of fell", out)
        self.assertIn("RuntimeError: boom", out)
        self.assertFalse(self.b.exists())

    def test_hit_and_recall_all_by_channel(self):
        """hit@5 — any expectation of the channel; recall_all@5 — every one; for qmd without fact:."""
        self.assertTrue(eval_mod.hit_all(["fact:1", "note:a"], {"fact:1"}, ["notes/a.md"], "assoc_all"))
        self.assertFalse(eval_mod.hit_all(["fact:1", "note:a"], {"fact:1"}, [], "assoc_all"))
        self.assertFalse(eval_mod.hit_all(["note:a", "doc:notes/b.md"], set(), ["notes/a.md"], "qmd"))
        self.assertTrue(eval_mod.hit_all(["fact:1", "note:a"], set(), ["notes/a.md"], "qmd"))
        self.assertFalse(eval_mod.hit_all(["fact:1"], set(), ["notes/a.md"], "qmd"))   # nothing qmd could find
        self.assertTrue(eval_mod.hit(["fact:1"], {"fact:1"}, [], "assoc_seeds"))
        self.assertFalse(eval_mod.hit(["fact:1"], set(), [], "qmd"))
        with mock.patch.dict(doclib.SECTIONS, {"notes": ("notes", "decisions")}):   # note: — any collection of the section
            self.assertTrue(eval_mod.hit(["note:a"], set(), ["decisions/a.md"]))
            self.assertTrue(eval_mod.hit(["note:a"], {"doc:decisions/a.md"}, []))
            self.assertFalse(eval_mod.hit(["note:a"], {"doc:notes/a/b.md"}, []))

    def test_recall_all_is_counted_reported_and_timed(self):
        """q1 expects two documents and gets one — a hit, not recall_all; q2 — hit and recall_all; q3: a fact and a note
        on the qmd channel — the fact is outside qmd, so recall_all stands there, while the assoc channels, credited
        with the documents of the qmd channel as ever and with an empty graph, lack the fact; q4: the graph holds
        fact:2 but not the note — a hit, not recall_all on assoc, nothing on qmd. The numbers of the run are known
        thereby. The time of the answer is measured per channel."""
        self.stub_cli("ok", STUBS["ok"])
        self.questions([("q1", "where are the notes about the pantry kept", "doc:notes/a.md;doc:notes/c.md", "", "fact"),
                        ("q2", "which notes does the search show", "note:a", "", "environment"),
                        ("q3", "which notes are about the pantry and the news", "note:a;fact:1", "", "fact"),
                        ("q4", "what is known about the oars of the dinghy", "fact:2;note:zzz", "", "fact")])
        quiet = {"seeds": [], "results": [], "sessions": [], "retired": [], "statuses": {}, "relevance": {}, "nothing_found": True,
                 "relevance_filter": relevance.STATUS_ON, "floors": {}, "notes": [], "warning": None}
        real = eval_mod.qmd_lookup

        def slow_lookup(q, k, cli, flt=None):
            time.sleep(0.05)
            return real(q, k, cli, flt)

        def slow_recall(self_, q, **kw):
            time.sleep(0.02)
            return dict(quiet, query=q, seeds=[[0.9, "fact:2"]] if "oars" in q else [])

        with mock.patch.object(core, "route_of", None, create=True), \
                mock.patch.object(core.Service, "recall", slow_recall), mock.patch.object(eval_mod, "qmd_lookup", slow_lookup):
            code, out = self.run_eval("--json")
        self.assertEqual(code, 0, out)
        data = json.loads(out)
        self.assertEqual(data["hits"], {"assoc_seeds": {"hit": 4, "of": 4}, "assoc_all": {"hit": 4, "of": 4}, "qmd": {"hit": 3, "of": 4}})
        self.assertEqual(data["recall_all"], {"assoc_seeds": {"hit": 1, "of": 4}, "assoc_all": {"hit": 1, "of": 4}, "qmd": {"hit": 2, "of": 4}})
        self.assertEqual(data["recall_all_misses"], {"assoc_seeds": ["q1", "q3", "q4"], "assoc_all": ["q1", "q3", "q4"], "qmd": ["q1", "q4"]})
        self.assertEqual(data["misses"], {"assoc_seeds": [], "assoc_all": [], "qmd": ["q4"]})   # hit@5 of q1, q3 and q4 stands
        self.assertEqual((data["baseline"]["hit"], data["baseline"]["of"], data["baseline"]["recall_all"], data["baseline"]["misses"],
                          data["baseline"]["recall_all_misses"]), (3, 4, {"hit": 2, "of": 4}, ["q4"], ["q1", "q4"]))   # the same stub answers the word search — in the object baseline, apart
        for key in ("hits", "recall_all", "misses", "recall_all_misses"):
            self.assertEqual(set(data[key]), set(eval_mod.CHANNELS), key)   # the objects of the evaluated channels stay three-channel
        self.assertEqual({c for d in data["by_type"].values() for c in d}, set(eval_mod.CHANNELS))
        self.assertEqual((set(data["interval_pp"]["hit"]), set(data["timing"]["channels"])), (set(eval_mod.CHANNELS),) * 2)
        self.assertEqual((data["recall_all_at_k"], data["timing"]["of"]), (5, 5))   # 4 questions + the negative x1
        for c in ("assoc_seeds", "assoc_all"):
            self.assertGreaterEqual(data["timing"]["channels"][c]["mean"], 0.02)
            self.assertEqual(data["timing"]["channels"][c]["of"], 5)
        qmd = data["timing"]["channels"]["qmd"]
        self.assertGreaterEqual(qmd["mean"], 0.05)
        self.assertEqual(qmd["of"], 5)
        self.assertEqual(set(data["timing"]["per_question"]), {"q1", "q2", "q3", "q4", "x1"})
        self.assertGreaterEqual(data["timing"]["per_question"]["q1"]["qmd"], 0.05)
        self.assertGreaterEqual(data["timing"]["per_question"]["q1"]["assoc"], 0.02)
        self.assertEqual(sorted(data["timing"]["per_question"]["q1"]), ["assoc", "qmd"])
        self.assertGreaterEqual(qmd["median"], 0.05)
        self.assertGreaterEqual(qmd["max"], qmd["mean"])
        text = self.rep.read_text(encoding="utf-8")
        self.assertIn("| assoc_seeds | 4 | 4 | 100% ±0.0 pp | 1 | 25% ±42.4 pp |", text)
        self.assertIn("| qmd | 3 | 4 | 75% ±42.4 pp | 2 | 50% ±49.0 pp |", text)
        self.assertIn("| fact | 3 | 100% ±0.0 pp | 100% ±0.0 pp | 67% ±53.3 pp |", text)     # «By type» carries the intervals as well
        self.assertIn("| temporal | 0 | — | — | — |", text)                                  # no question of the type — no share
        self.assertEqual((data["by_type"]["fact"]["qmd"], data["by_type"]["temporal"]["qmd"]),
                         ({"hit": 2, "of": 3, "interval_pp": 53.3}, {"hit": 0, "of": 0, "interval_pp": None}))
        self.assertIn("| q1 | fact | where are the notes about the pantry kept | doc:notes/a.md; doc:notes/c.md | ✓, not all | ✓, not all | ✓, not all |", text)
        self.assertIn("| q3 | fact | which notes are about the pantry and the news | note:a; fact:1 | ✓, not all | ✓, not all | ✓ |", text)
        self.assertIn("| q4 | fact | what is known about the oars of the dinghy | fact:2; note:zzz | ✓, not all | ✓, not all | ✗ |", text)
        self.assertIn("Time of the answer (seconds per question; questions: 5", text)
        self.assertIn("| qmd | ", text)
        self.assertIn("Misses (without the known misses): assoc_seeds: none; assoc_all: none; qmd: q4.", text)
        self.assertIn("Misses by section (the qmd channel: type → the sections searched; what came back in the top-5):\n"
                      "- q4 — unclear → notes, journal, tasks: empty", text)
        self.assertEqual(eval_mod.timing_stats([1.0, 2.0, 3.0, 4.0]), {"mean": 2.5, "median": 2.5, "max": 4.0, "of": 4})
        self.assertEqual(eval_mod.timing_stats([3.0, 1.0]), {"mean": 2.0, "median": 2.0, "max": 3.0, "of": 2})
        self.assertEqual(eval_mod.timing_stats([]), {"mean": None, "median": None, "max": None, "of": 0})

    def test_misses_by_section_name_the_route_and_what_came_back(self):
        """A miss of the qmd channel is reported with the sections that were searched and the top-5 that came back."""
        both = [{"file": "qmd://notes/a.md"}, {"file": "qmd://notes/b.md"}]
        self.stub_cli("both", "#!/bin/sh\necho '%s'\n" % json.dumps(both))
        make_qmd_index(self.home, INDEX_DOCS + [("notes", "b.md", "Note B", "Other notes about the pantry")])
        self.questions([("q1", "where are the notes about the pantry", "doc:notes/c.md", "", "fact")])
        route = mock.patch.object(core, "route_of", lambda q: ("time", ("notes", "journal", "tasks", "facts")), create=True)
        with route:
            code, out = self.run_eval(stub="both")
        self.assertEqual(code, 0, out)
        text = self.rep.read_text(encoding="utf-8")
        self.assertIn("| qmd | 0 | 1 | 0% ±0.0 pp | 0 | 0% ±0.0 pp |", text)
        self.assertIn("Misses (without the known misses): assoc_seeds: q1; assoc_all: q1; qmd: q1.", text)
        self.assertIn("Misses by section (the qmd channel: type → the sections searched; what came back in the top-5):\n"
                      "- q1 — time → notes, journal, tasks: notes/a.md, notes/b.md", text)
        self.assertIn("Questions: 1, negative: 1; hit@5 without the known misses and recall_all@5 (every expectation in the top-5):", out)

    # ---- the documentary line, the interval, the bm25 baseline ---------------------------------------------------
    def quiet(self, seeds_of=None):
        """A recall without graph results — the assoc channels stay silent, the document channels are measured as
        ever; ``seeds_of(question)`` gives the seeds when needed."""
        def recall(svc_, q, **kw):
            return {"seeds": seeds_of(q) if seeds_of else [], "results": [], "sessions": [], "retired": [], "statuses": {},
                    "relevance": {}, "nothing_found": True, "relevance_filter": relevance.STATUS_ON, "floors": {},
                    "notes": [], "warning": None, "query": q}
        return mock.patch.object(core.Service, "recall", recall)

    def test_documentary_line_counts_documentary_questions_only(self):
        """«The document channel over the documentary questions» — the qmd channel over the questions with at least one
        note:/doc: expectation, printed as «X of N» under the qmd row over all questions (which stays; the share
        with its interval is the next column); a fact-only question is outside the line, and its qmd miss is marked
        a fact question in the misses."""
        self.questions([("q1", "where are the notes about the pantry kept", "note:a;fact:1", "", "fact"),       # a note and a fact
                        ("q2", "which notes does the search show", "note:a", "", "environment"),
                        ("f1", "what did I say about the oars of the dinghy", "fact:2", "", "fact")])            # fact-only: outside qmd
        with mock.patch.object(core, "route_of", None, create=True), self.quiet():
            code, out = self.run_eval("--json")
        self.assertEqual(code, 0, out)
        data = json.loads(out)
        self.assertEqual(data["hits"]["qmd"], {"hit": 2, "of": 3})                     # over all questions, as ever
        self.assertEqual(data["documentary"], {"ids": ["q1", "q2"], "hit": 2, "of": 2, "recall_all": 2, "misses": [],
                                               "recall_all_misses": []})
        self.assertEqual(data["interval_pp"]["documentary"], {"hit": 0.0, "recall_all": 0.0})
        self.assertFalse(eval_mod.documentary(eval_mod.Row("f", "q", ["fact:2"], "", "fact", [])))
        self.assertTrue(eval_mod.documentary(eval_mod.Row("q", "q", ["fact:2", "doc:x/y.md"], "", "fact", [])))
        text = self.rep.read_text(encoding="utf-8")
        self.assertIn("| qmd | 2 | 3 | 67% ±53.3 pp | 2 | 67% ±53.3 pp |", text)
        self.assertIn(f"| {eval_mod.DOC_LINE} | 2 of 2 | 2 | 100% ±0.0 pp | 2 | 100% ±0.0 pp |\n| bm25 | 2 | 3 | 67% ±53.3 pp | 2 | 67% ±53.3 pp |", text)   # «X of N» — the share is the next column
        self.assertIn("qmd: f1.\nThe document channel over the documentary questions (the qmd channel over the questions with a note:/doc: expectation, "
                      "without the fact questions): 2 of 2 (100% ±0.0 pp); misses: none.\n", text)
        self.assertIn("- f1 — unclear → notes, journal, tasks: empty — a fact question (not documentary: fact: alone)", text)

    def test_interval_beside_every_share(self):
        """«±X pp» beside every share of the channel table: the half-width 1.96·√(p·(1−p)/n) in percentage points, n the
        denominator of the line, one decimal; --json carries the same numbers in interval_pp."""
        self.assertEqual(eval_mod.half_width(7, 10), 28.4)
        self.assertEqual(eval_mod.half_width(1, 4), 42.4)
        self.assertEqual(eval_mod.half_width(2, 4), 49.0)
        self.assertEqual(eval_mod.half_width(4, 4), 0.0)
        self.assertEqual(eval_mod.half_width(0, 7), 0.0)
        self.assertEqual(eval_mod.half_width(1, 2), 69.3)
        self.assertEqual(eval_mod.half_width(2, 3), 53.3)
        self.assertIsNone(eval_mod.half_width(0, 0))
        self.assertEqual(eval_mod.share(7, 10), "70% ±28.4 pp")
        self.assertEqual(eval_mod.share(2, 4), "50% ±49.0 pp")
        self.assertEqual(eval_mod.share(0, 0), "—")
        table = eval_mod.channel_table({"assoc_seeds": [7, 10], "assoc_all": [8, 10], "qmd": [5, 10], "bm25": [4, 10]},
                                       {"assoc_seeds": [5, 10], "assoc_all": [6, 10], "qmd": [3, 10], "bm25": [2, 10]},
                                       {"hit": 5, "of": 8, "all": 3})
        self.assertEqual(table[2:], [
            "| assoc_seeds | 7 | 10 | 70% ±28.4 pp | 5 | 50% ±31.0 pp |",
            "| assoc_all | 8 | 10 | 80% ±24.8 pp | 6 | 60% ±30.4 pp |",
            "| qmd | 5 | 10 | 50% ±31.0 pp | 3 | 30% ±28.4 pp |",
            f"| {eval_mod.DOC_LINE} | 5 of 8 | 8 | 62% ±33.5 pp | 3 | 38% ±33.5 pp |",
            "| bm25 | 4 | 10 | 40% ±30.4 pp | 2 | 20% ±24.8 pp |"])
        self.questions(QUESTIONS + [MISSED])                     # q3 misses everywhere: 2 of 3 on every line
        with mock.patch.object(core, "route_of", None, create=True), self.quiet():
            code, out = self.run_eval("--json")
        self.assertEqual(code, 0, out)
        data = json.loads(out)
        self.assertEqual(data["hits"]["qmd"], {"hit": 2, "of": 3})                 # the entries of the channels are as ever
        self.assertEqual(data["interval_pp"], {"hit": {c: 53.3 for c in eval_mod.CHANNELS},
                                               "recall_all": {c: 53.3 for c in eval_mod.CHANNELS},
                                               "documentary": {"hit": 53.3, "recall_all": 53.3}})
        self.assertEqual(data["baseline"]["interval_pp"], {"hit": 53.3, "recall_all": 53.3})   # the intervals of bm25 — inside baseline
        self.assertNotIn("bm25", data["by_type"]["fact"])
        self.assertIn("| qmd | 2 | 3 | 67% ±53.3 pp | 2 | 67% ±53.3 pp |", self.rep.read_text(encoding="utf-8"))

    def test_bm25_baseline_is_the_word_search_alone(self):
        """bm25 — the baseline of the qmd channel: the same BM25 pool over the collections of the route (the candidates
        call of lookup once more), no vector pool (one vsearch per question — the qmd channel's), no reranker (everything
        below the floor leaves qmd empty and bm25 full), the top-5 in native order with the retired cut as in qmd, judged
        like qmd (without fact:); a row of the channel table with the interval and the separate object ``baseline``
        of --json (the objects of the evaluated channels stay three-channel), but outside the reference and the
        regression."""
        make_qmd_index(self.home, INDEX_DOCS + [("notes", "old.md", "An old note",
                                                 "The notes about the pantry. " + RETIRED_LINE + "\n")])
        both = [{"file": "qmd://notes/old.md"}, {"file": "qmd://notes/a.md"}]
        cli = [self.stub_cli("bm25", "#!/bin/sh\necho '%s'\n" % json.dumps(both))]      # every call: the retired note first
        with mock.patch.dict(os.environ, self.env()):
            kept, retired = eval_mod.bm25_top(("unclear", ("notes", "journal", "tasks")), "notes", cli)
            self.assertEqual((kept, retired), (["notes/a.md"], ["notes/old.md"]))   # native order, the retired out
        self.questions(QUESTIONS + [("f1", "which notes are about my morning news", "fact:3", "", "fact")])  # fact-only: nothing bm25 could find
        _Rerank.force = 0.1                                                 # below the document floor: qmd is empty, bm25 is not
        spy_c, spy_v = (mock.patch.object(doclib, "candidates", wraps=doclib.candidates),
                        mock.patch.object(doclib, "vcandidates", wraps=doclib.vcandidates))
        with spy_c as cand, spy_v as vec, mock.patch.object(core, "route_of", None, create=True), \
                mock.patch.dict(os.environ, {"LIM_EVAL_WORKERS": "1"}), self.quiet():       # the calls in the order of the set: the sequential mode
            code, out = self.run_eval("--json", stub="bm25")
            self.assertEqual(code, 0, out)
            self.assertEqual((cand.call_count, vec.call_count), (8, 4))     # 4 rows: the BM25 pool twice (lookup and bm25), vsearch once
            lookup_call, bm25_call = cand.call_args_list[0], cand.call_args_list[1]
            self.assertEqual((bm25_call.args[2], lookup_call.args[2]), (("notes",), ("notes",)))   # the same collections as lookup: of the route, those the index holds
            self.assertEqual(lookup_call.kwargs["expr"], bm25_call.kwargs["expr"])           # the same expression
            code2, out2 = self.run_eval("--json", stub="bm25")
        self.assertEqual((code2, "REGRESSION" in out2), (0, False))         # the bm25 misses are no regression
        data = json.loads(out)
        self.assertEqual(data["hits"]["qmd"], {"hit": 0, "of": 3})
        base = data["baseline"]                                             # the bm25 baseline: a separate object, apart from the channels
        self.assertEqual((base["channel"], base["hit"], base["of"], base["recall_all"], base["misses"], base["recall_all_misses"]),
                         ("bm25", 2, 3, {"hit": 2, "of": 3}, ["f1"], ["f1"]))
        self.assertEqual(base["interval_pp"], {"hit": 53.3, "recall_all": 53.3})
        self.assertEqual((base["by_type"]["fact"], base["by_type"]["environment"], base["by_type"]["temporal"]),
                         ({"hit": 1, "of": 2, "interval_pp": 69.3}, {"hit": 1, "of": 1, "interval_pp": 0.0},
                          {"hit": 0, "of": 0, "interval_pp": None}))
        self.assertEqual(base["timing"]["of"], 4)
        self.assertNotIn("bm25", data["timing"]["channels"])
        self.assertEqual(data["retired"], 0)                                # the baseline's retired are cut, not counted
        self.assertEqual(set(data["by_type"]["fact"]), set(eval_mod.CHANNELS))   # the objects of the channels stay three-channel
        self.assertEqual(set(self.baseline()["misses"]), {"assoc_seeds", "assoc_all", "qmd"})   # the reference stays three-channel
        text = self.rep.read_text(encoding="utf-8")
        self.assertIn("| bm25 | 2 | 3 | 67% ±53.3 pp | 2 | 67% ±53.3 pp |", text)
        self.assertIn("Misses of the baseline bm25 (the word search without vectors and the reranker; for reference, outside the regression): f1.", text)
        self.assertIn("a reference line: retired records are cut from the top-5 and are not added to the common counter of the retired", text)   # the honest wording
        self.assertIn("\n| bm25 | ", text)                                   # the time of the answer as well

    def test_bm25_reads_the_texts_of_the_top_k_only(self):
        """The status is needed for the top-K only: the texts of the pool beyond K are not read (the pool itself is
        built twice — lookup and the baseline — until lookup returns its BM25 pool; that is fixed as the norm above)."""
        cli = [self.stub_cli("many", MANY_STUB)]
        make_qmd_index(self.home, MANY_DOCS)
        spy = mock.patch.object(doclib, "texts", wraps=doclib.texts)
        with spy as texts, mock.patch.dict(os.environ, self.env()):
            kept, retired = eval_mod.bm25_top(("unclear", ("notes", "journal", "tasks")), "note number", cli)
        self.assertEqual((kept, retired), (["notes/d%d.md" % i for i in range(1, 6)], []))
        self.assertEqual(len(texts.call_args.args[0]), 5)          # the pool is 6 documents, the texts — of the first five

    def test_documentary_line_leaves_out_a_known_miss(self):
        """A known miss among the documentary questions is out of the documentary denominator, as out of every line
        of the table: q2 is documentary and found, but marked — the line is 1 of 1 over q1 alone."""
        self.questions([("q1", "where are the notes about the pantry kept", "note:a", "", "fact"),
                        ("q2", "which notes does the search show", "note:a", "known miss: test", "environment"),
                        ("f1", "what did I say about the oars of the dinghy", "fact:1", "", "fact")])
        with mock.patch.object(core, "route_of", None, create=True), self.quiet():
            code, out = self.run_eval("--json")
        self.assertEqual(code, 0, out)
        data = json.loads(out)
        self.assertEqual(data["documentary"], {"ids": ["q1"], "hit": 1, "of": 1, "recall_all": 1, "misses": [],
                                               "recall_all_misses": []})
        self.assertEqual(data["interval_pp"]["documentary"], {"hit": 0.0, "recall_all": 0.0})
        self.assertIn(f"| {eval_mod.DOC_LINE} | 1 of 1 | 1 | 100% ±0.0 pp | 1 | 100% ±0.0 pp |", self.rep.read_text(encoding="utf-8"))
        marked = eval_mod.Row("q9", "q", ["note:a"], "known miss", "fact", [])
        self.assertEqual(eval_mod.documentary_tally([(marked, {"qmd": False}, {"qmd": False}, True)])["of"], 0)

    def test_documentary_line_without_documentary_questions(self):
        """A set of fact questions only: the documentary line is «0 of 0» with «—» — no share without a denominator —
        in the table, in the misses and in --json; nothing breaks."""
        empty = {"ids": [], "hit": 0, "of": 0, "all": 0, "misses": [], "misses_all": []}
        tally = {c: [0, 1] for c in eval_mod.REPORTED}
        table = eval_mod.channel_table(tally, {c: [0, 1] for c in eval_mod.REPORTED}, empty)
        self.assertIn(f"| {eval_mod.DOC_LINE} | 0 of 0 | 0 | — | 0 | — |", table)
        self.assertIn("| bm25 | 0 | 1 | 0% ±0.0 pp | 0 | 0% ±0.0 pp |", table)             # the baseline row stands
        lines = eval_mod.misses_lines({c: ["f1"] for c in eval_mod.REPORTED}, {}, empty)
        self.assertTrue(any(line.startswith(eval_mod.DOC_LINE.capitalize()) and ": 0 of 0 (—); misses: none." in line
                            for line in lines), lines)
        make_qmd_index(self.home, MANY_DOCS)
        self.stub_cli("all", MANY_STUB)                          # qmd answers every question: the run is not «qmd is empty»
        self.questions([("f1", "what did I say about the oars of the dinghy", "fact:1", "", "fact"),
                        ("f2", "which notes are about the pantry", "fact:2", "", "fact")])
        with self.quiet():
            code, out = self.run_eval("--json", stub="all")
        self.assertEqual(code, 0, out)
        data = json.loads(out)
        self.assertEqual(data["documentary"], {"ids": [], "hit": 0, "of": 0, "recall_all": 0, "misses": [], "recall_all_misses": []})
        self.assertEqual(data["interval_pp"]["documentary"], {"hit": None, "recall_all": None})
        self.assertIn(f"| {eval_mod.DOC_LINE} | 0 of 0 | 0 | — | 0 | — |", self.rep.read_text(encoding="utf-8"))

    def test_bm25_failure_is_broken(self):
        """The bm25 baseline falls (qmd unavailable or the index unreadable inside its word search) — code 2, no
        reference: a fallen reference line must not pass as a measured run."""
        with mock.patch.dict(os.environ, self.env()):
            with self.assertRaises(eval_mod.Broken) as cm:
                eval_mod.bm25_top(("unclear", ("notes", "journal", "tasks")), "notes", [self.cli["dead"]])
        self.assertIn("the channel bm25", str(cm.exception))
        real = doclib.candidates
        calls = []

        def flaky(*args, **kwargs):                       # the pool of lookup answers, the pool of the baseline falls
            calls.append(1)
            if len(calls) == 2:
                raise doclib.QmdUnavailable("qmd unavailable: the index is locked")
            return real(*args, **kwargs)

        with mock.patch.object(doclib, "candidates", flaky), mock.patch.dict(os.environ, {"LIM_EVAL_WORKERS": "1"}), self.quiet():   # the second call of the set: the sequential mode
            code, out = self.run_eval()
        self.assertEqual(code, 2, out)
        self.assertIn("q1: the channel bm25: qmd unavailable: the index is locked", out)
        self.assertFalse(self.b.exists())

    def test_missing_facts_db_is_broken(self):
        os.remove(self.home / "memory_store.db")
        code, out = self.run_eval()
        self.assertEqual(code, 2)
        self.assertIn("memory_store.db", out)

    def test_embedding_down_is_broken(self):
        code, out = self.run_eval(embed="http://127.0.0.1:9/v1/embeddings")
        self.assertEqual(code, 2)
        self.assertIn("embedding endpoint", out)

    def test_half_an_embedding_pair_is_broken(self):
        with mock.patch.dict(os.environ, self.env()), contextlib.redirect_stdout(io.StringIO()) as out:
            del os.environ["LIM_EVAL_EMBEDDING_MODEL"]
            code = eval_mod.main(self.argv())
        self.assertEqual(code, 2)
        self.assertIn("are set together", out.getvalue())
        self.assertFalse(self.b.exists())

    def test_an_own_table_of_sections_acts_in_every_document_channel(self):
        """The key ``sections`` of relevance.json: the notes live in a collection of another name."""
        conf = self.home / "lim-graph" / "relevance.json"
        conf.write_text(json.dumps({**json.loads(conf.read_text(encoding="utf-8")), "sections": {"notes": "shelf"}}), encoding="utf-8")
        make_qmd_index(self.home, [("shelf",) + INDEX_DOCS[0][1:]])
        self.stub_cli("shelf", STUBS["ok"].replace("qmd://notes/", "qmd://shelf/"))
        self.questions([("q2", QUESTIONS[1][1], "note:a", "", "environment")])
        code, out = self.run_eval("--json", stub="shelf")
        self.assertEqual(code, 0, out)
        data = json.loads(out)
        self.assertEqual((data["hits"]["qmd"], data["baseline"]["hit"]), ({"hit": 1, "of": 1}, 1))
        self.assertEqual(data["routes"]["q2"]["collections"], ["shelf"])

    def test_truncated_sets_are_broken(self):
        self.negatives([NEGATIVE, SECOND_NEGATIVE])
        self.assertEqual(self.run_eval()[0], 0)
        before = self.b.read_bytes()
        self.negatives([NEGATIVE])                               # a negative question removed
        code, out = self.run_eval()
        self.assertEqual(code, 2)
        self.assertIn("the set is truncated: the negative questions of the reference disappeared: x2", out)
        self.negatives([NEGATIVE, ("x9",) + SECOND_NEGATIVE[1:]])   # same count, another id
        code, out = self.run_eval()
        self.assertEqual(code, 2)
        self.assertIn("the negative questions of the reference disappeared: x2", out)
        self.negatives([NEGATIVE, SECOND_NEGATIVE])
        self.questions([QUESTIONS[0], ("q7",) + QUESTIONS[1][1:]])  # same count, another id
        code, out = self.run_eval()
        self.assertEqual(code, 2)
        self.assertIn("the set is truncated: the questions of the reference disappeared: q2", out)
        self.assertEqual(self.b.read_bytes(), before)            # never rewritten on a broken run

    def test_reference_without_ids_falls_back_to_counts(self):
        self.write_baseline({"version": 1, "questions": 2, "negatives": 1, "known_misses": [],
                             "misses": {"assoc_seeds": [], "assoc_all": [], "qmd": []},
                             "false_positives": [], "replay_misses": [], "history": []})
        self.questions(QUESTIONS[:1])
        code, out = self.run_eval()
        self.assertEqual(code, 2)
        self.assertIn("fewer than recorded", out)
        self.questions(QUESTIONS)
        code, out = self.run_eval()
        self.assertEqual(code, 0, out)
        base = self.baseline()                                   # accepted once, then it gets ids and the checksum
        self.assertEqual((base["format"], base["question_ids"]), (2, ["q1", "q2"]))

    def test_known_miss_budget(self):
        rows = [("k%d" % i, "where is note number %d" % i, "doc:notes/a.md",
                 "known miss: test" if i < 4 else "", "fact") for i in range(12)]
        self.questions(rows)
        self.assertEqual(self.run_eval()[0], 0)                # 4 of 12 is inside the budget
        rows[4] = ("k4", rows[4][1], rows[4][2], "known miss: test", "fact")
        self.questions(rows)
        code, out = self.run_eval()
        self.assertEqual(code, 2)
        self.assertIn("the set has burned out", out)
        self.assertIn("5 of 12", out)

    def test_malformed_set_is_broken(self):
        self.questions([("q1", "where are the notes", "doc:notes/a.md", "", "misc")])
        code, out = self.run_eval()
        self.assertEqual(code, 2)
        self.assertIn("the type", out)
        self.questions([("q1", "where are the notes", "", "", "fact")])
        code, out = self.run_eval()
        self.assertEqual(code, 2)
        self.assertIn("an empty expectation", out)
        self.questions([])
        code, out = self.run_eval()
        self.assertEqual(code, 2)
        self.assertIn("no questions", out)
        self.negatives([("x1", "where are the notes", "", "", "fact")])
        self.questions(QUESTIONS)
        code, out = self.run_eval()
        self.assertEqual(code, 2)
        self.assertFalse(self.b.exists())

    def test_unexpected_crash_is_broken_and_keeps_the_file(self):
        self.assertEqual(self.run_eval()[0], 0)
        before = self.b.read_bytes()
        with mock.patch.object(eval_mod, "load_replay", return_value=_Boom()):
            code, out = self.run_eval("--replay", "5")
        self.assertEqual(code, 2)
        self.assertIn("an unexpected crash: RuntimeError: boom", out)
        self.assertEqual(self.b.read_bytes(), before)
        self.assertIn("2 — broken measurement", self.rep.read_text(encoding="utf-8"))
        data = json.loads(before.decode("utf-8"))
        data["history"] = ["x"]                                   # a reference that is not a list of runs
        self.write_baseline(data)
        edited = self.b.read_bytes()
        code, out = self.run_eval()
        self.assertEqual(code, 2)
        self.assertIn("the reference was hand-edited", out)
        self.assertEqual(self.b.read_bytes(), edited)

    def test_hand_edited_reference_is_broken(self):
        self.run_eval()
        data = self.baseline()
        data["misses"]["assoc_all"] = ["q1"]
        self.write_baseline(data)
        code, out = self.run_eval()
        self.assertEqual(code, 2)
        self.assertIn("the reference was hand-edited — move the file aside", out)
        data = self.baseline()
        del data["negative_ids"]
        self.write_baseline(data)
        code, out = self.run_eval()
        self.assertEqual(code, 2)
        data = self.baseline()
        data["negative_ids"] = ["x1"]
        del data["checksum"]                                      # the checksum itself removed
        self.write_baseline(data)
        code, out = self.run_eval()
        self.assertEqual(code, 2)
        self.assertIn("no checksum", out)

    def test_baseline_outside_eval_is_refused(self):
        outside = self.home / "baseline.json"
        out = io.StringIO()
        with mock.patch.dict(os.environ, self.env()), contextlib.redirect_stdout(out):
            code = eval_mod.main(["--questions", str(self.q), "--negatives", str(self.n),
                                  "--baseline", str(outside), "--report", str(self.rep)])
        self.assertEqual(code, 2)
        self.assertIn("only a path inside the eval/ directory", out.getvalue())
        self.assertFalse(outside.exists())

    def test_hand_note_of_the_reference_moves_to_notes(self):
        self.write_baseline({"version": 1, "questions": 2, "negatives": 1, "known_misses": [],
                             "misses": {"assoc_seeds": [], "assoc_all": [], "qmd": []},
                             "false_positives": [], "replay_misses": [],
                             "history": [{"at": "2030-01-06 evening", "code": None, "questions": 9, "assoc_seeds": 5,
                                          "assoc_all": 6, "qmd": 3, "note": "a manual run without an exit code"}]})
        code, out = self.run_eval()
        self.assertEqual(code, 0, out)
        base = self.baseline()
        self.assertEqual(len(base["notes"]), 1)
        self.assertIn("assoc 5/6, qmd 3", base["notes"][0]["text"])
        self.assertIn("a manual run", base["notes"][0]["text"])
        self.assertTrue(all(isinstance(h["code"], int) for h in base["history"]))
        text = self.rep.read_text(encoding="utf-8")
        self.assertIn("Notes (not the reference", text)
        self.assertIn("assoc 5/6, qmd 3", text)

    # ---- exit code 1: regression ----------------------------------------------------------------------------
    def test_new_miss_is_regression_and_stays(self):
        self.assertEqual(self.run_eval()[0], 0)
        self.questions(QUESTIONS + [MISSED])
        code, out = self.run_eval()
        self.assertEqual(code, 1)
        self.assertIn("a new miss, assoc_all: q3", out)
        self.assertEqual(self.run_eval()[0], 1)               # a regression does not dissolve by re-running
        self.assertEqual(self.baseline()["misses"]["assoc_all"], [])
        self.assertEqual(len(self.baseline()["history"]), 3)
        self.assertIn("1 — regression", self.rep.read_text(encoding="utf-8"))

    def test_added_known_miss_is_reported_once(self):
        self.assertEqual(self.run_eval()[0], 0)
        self.questions(QUESTIONS + [MISSED[:3] + ("known miss: test", "fact")])
        code, out = self.run_eval()
        self.assertEqual(code, 1)
        self.assertIn("an added known miss: q3", out)
        code, out = self.run_eval()
        self.assertEqual(code, 0, out)
        self.assertEqual(self.baseline()["known_misses"], ["q3"])

    def test_false_positive_is_regression(self):
        self.assertEqual(self.run_eval()[0], 0)
        self.negatives([NEGATIVE, ("x2", "and do I have notes about the pantry?", "", "must not pull it out", "no-answer")])
        code, out = self.run_eval()
        self.assertEqual(code, 1)
        self.assertIn("false positives: x2 (", out)                  # the note stays above the floor: qmd among others
        self.assertIn("qmd)", out)
        self.assertEqual(self.run_eval()[0], 1)               # the norm is zero: it does not become the reference
        self.assertEqual(self.baseline()["false_positives"], [])

    def test_forbidden_list_targets_the_withdrawn_record(self):
        self.negatives([("x1", "what was in the note about the old boiler?", "note:old-record", "a retired record must not come back", "no-answer")])
        code, out = self.run_eval()                           # qmd returns a.md — not the withdrawn record
        self.assertEqual(code, 0, out)
        self.negatives([("x1", "what was in the note about the old boiler?", "note:a", "a retired record must not come back", "no-answer")])
        code, out = self.run_eval()
        self.assertEqual(code, 1)
        self.assertIn("false positives: x1", out)

    # ---- replay ---------------------------------------------------------------------------------------------
    def test_replay_reference_then_new_failure(self):
        code, out = self.run_eval("--replay", "10")
        self.assertEqual(code, 0, out)                        # the first replay run sets the replay reference
        self.assertEqual(self.baseline()["replay_misses"], [2])
        self.assertEqual(self.run_eval("--replay", "10")[0], 0)
        self.rewrite_fact(1, "An aquarium with fish stands at the window")
        code, out = self.run_eval("--replay", "10")
        self.assertEqual(code, 1)
        self.assertIn("a replay failure: fact:1", out)
        self.assertEqual(self.baseline()["replay_misses"], [2])
        self.assertEqual(self.run_eval("--replay", "10")[0], 1)
        self.assertEqual(self.run_eval()[0], 0)               # without --replay the replay is not judged

    def test_replay_reads_only_the_user_words(self):
        data = replay.load(str(self.home / "memory_store.db"), str(self.home / "state.db"))
        self.assertEqual([(t.fact_id, t.n_msgs, t.msg_id) for t in data["turns"]], [(1, 2, 4), (2, 3, 5)])
        self.assertEqual([(m.id, m.query) for m in data["alien"]], [(1, "I read the news in the mornings")])
        self.assertEqual(data["skipped"], {"the source session is not in the state base": 1})
        text = "".join(t.query for t in data["turns"])
        self.assertNotIn("CONTEXT COMPRESSION", text)
        self.assertNotIn("melons", text)
        self.assertNotIn("oars", text)                        # assistant messages are not the user's words
        self.assertEqual(replay.parse_recorded("2024-12-01 10:00:00"), T0)
        self.assertEqual(replay.parse_recorded("2024-12-01T10:00:00.123456"), T0)
        self.assertIsNone(replay.parse_recorded(None))
        self.assertEqual(Path(eval_mod.load_replay().__file__).resolve(), (EVAL / "replay.py").resolve())

    def test_replay_report_has_no_utterance_text(self):
        code, out = self.run_eval("--replay", "10", "--json")
        self.assertEqual(code, 0, out)
        self.assertEqual(json.loads(out)["replay"]["misses"], [2])
        text = self.rep.read_text(encoding="utf-8")
        self.assertIn("Turn replay", text)
        self.assertIn("| fact:1 | 2 | ✓ | ✓ |", text)
        self.assertIn("| fact:2 | 3 | ✗ | ✗ |", text)
        self.assertIn("turns without a record 1, on 1 of them a foreign fact surfaced", text)
        for word in ("tomatoes", "Remember", "I read", "pastime"):
            self.assertNotIn(word, text)

    # ---- the command line -----------------------------------------------------------------------------------
    def test_cli_exit_code_and_json(self):
        p = subprocess.run([sys.executable, str(EVAL / "eval.py"), "--json", *self.argv()],
                           env=dict(os.environ, **self.env()), capture_output=True, text=True, timeout=120)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(json.loads(p.stdout)["code"], 0)
        p = subprocess.run([sys.executable, str(EVAL / "eval.py"), "--json", *self.argv()],
                           env=dict(os.environ, **self.env(stub="dead")), capture_output=True, text=True, timeout=120)
        self.assertEqual(p.returncode, 2, p.stderr)
        self.assertEqual(json.loads(p.stdout)["code"], 2)

    def test_wrapper_passes_arguments(self):
        p = subprocess.run(["sh", str(EVAL / "eval.sh"), "--json", *self.argv()],
                           env=dict(os.environ, **self.env(), LIM_PY=sys.executable),
                           capture_output=True, text=True, timeout=120)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(json.loads(p.stdout)["hits"]["qmd"], {"hit": 2, "of": 2})

    def test_wrapper_without_interpreter_is_broken(self):
        p = subprocess.run(["sh", str(EVAL / "eval.sh"), "--json", *self.argv()],
                           env=dict(os.environ, **self.env(), LIM_PY="/nonexistent/python-for-eval"),
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(p.returncode, 2)
        self.assertIn("broken measurement: no interpreter", p.stderr)
        self.assertFalse(self.b.exists())


class BuildQuestions(unittest.TestCase):
    """The builder must reproduce the set from its source and never change a fact:N expectation silently."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="lim-build-test-")
        self.addCleanup(self._tmp.cleanup)
        root = Path(self._tmp.name)
        self.notes = root / "notes"
        self.notes.mkdir()
        stem = "2030-01-04-the-keeper-wants-short-log-entries"
        (self.notes / (stem + ".md")).write_text("# Note\n\nFact: The keeper wants short log entries every evening\n",
                                                  encoding="utf-8")
        self.old = root / "old.tsv"
        self.old.write_text("id\ttype\tquestion\texpect\tcomment\tstatus\n"
                            "q1\tpreference\thow long should a log entry be?\t" + stem + ".md\tthe user's words\t\n"
                            "q9\tenvironment\twhere is the note that does not exist?\t2030-01-09-no-such.md\t\t\n"
                            "n1\tno-answer\twhat is my locker code?\t\t\t\n", encoding="utf-8")
        self.svc = types.SimpleNamespace(_nodes={"fact:7": {"kind": "fact", "label": "The keeper wants short log entries every evening"}})
        self.target = root / "questions.tsv"

    def rebuild(self) -> tuple:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = bq.rebuild(self.svc, self.notes, self.old, self.target)
        return code, out.getvalue()

    def test_rebuild_is_idempotent_and_keeps_hand_marks(self):
        code, out = self.rebuild()
        self.assertEqual(code, 0, out)
        first = self.target.read_bytes()
        text = first.decode("utf-8")
        self.assertIn("q1\thow long should", text)
        self.assertIn("\tnote:2030-01-04-the-keeper-wants-short-log-entries;fact:7\tthe user's words\tpreference\n", text)
        self.assertNotIn("no-answer", text)                  # negatives are written by hand
        self.assertNotIn("q9\t", text)                       # the expected note is gone: the row is skipped
        code, out = self.rebuild()
        self.assertEqual(code, 0, out)
        self.assertEqual(self.target.read_bytes(), first)    # a second build does not change the file
        self.target.write_text(text.replace("\tthe user's words\t", "\tknown miss: the user's words\t"), encoding="utf-8")
        marked = self.target.read_bytes()
        code, out = self.rebuild()
        self.assertEqual(code, 0, out)
        self.assertIn("\tknown miss: the user's words\tpreference\n", self.target.read_text(encoding="utf-8"))
        self.assertIn("hand marks kept: 1", out)
        self.rebuild()
        self.assertEqual(self.target.read_bytes(), marked)   # and the mark survives the next build

    def test_fact_drift_stops_the_rebuild(self):
        self.assertEqual(self.rebuild()[0], 0)
        text = self.target.read_text(encoding="utf-8")
        self.assertIn(";fact:7\t", text)
        self.target.write_text(text.replace(";fact:7\t", ";fact:8\t"), encoding="utf-8")
        drifted = self.target.read_bytes()
        code, out = self.rebuild()
        self.assertEqual(code, 1)
        self.assertIn("q1: was fact:8, became fact:7", out)
        self.assertEqual(self.target.read_bytes(), drifted)  # not rewritten


if __name__ == "__main__":
    unittest.main(verbosity=1)
