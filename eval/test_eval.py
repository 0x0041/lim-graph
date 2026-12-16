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
from limgraph import core, relevance  # noqa: E402

T0 = calendar.timegm((2026, 12, 1, 10, 0, 0))     # 2026-12-01 10:00:00 UTC — recording time of fact 1
NOTES = core.DEFAULTS["note_collection"]
# The retired status line of the default markers (relevance.DEFAULT_MARKERS).
RETIRED_LINE = "Status: no longer valid"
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
    "ok": '#!/bin/sh\ncase "$*" in *note*) echo \'[{"file": "qmd://NOTES/a.md"}]\' ;; *) echo "[]" ;; esac\n'.replace("NOTES", NOTES),
    "dead": "#!/bin/sh\necho 'index locked' >&2\nexit 3\n",
    "empty": "#!/bin/sh\necho '[]'\n",
}
QUESTIONS = [("q1", "where are the notes about the pantry kept", "doc:NOTES/a.md".replace("NOTES", NOTES), "", "fact"),
             ("q2", "which notes does the search show", "note:a", "", "environment")]
MISSED = ("q3", "where are the notes about the warehouse", "doc:NOTES/b.md".replace("NOTES", NOTES), "", "fact")
NEGATIVE = ("x1", "what is my shoe size?", "", "not in memory", "no-answer")
SECOND_NEGATIVE = ("x2", "where did we go on vacation?", "", "not in memory", "no-answer")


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

    def do_POST(self):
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
    for fid, text in ((1, "The user grows bonsai and ficuses on the balcony"),                      (2, "The cottage with bees belongs to the family"),
                      (3, "The user reads the news in the mornings")):
        f.execute("insert into facts(fact_id, content) values (?, ?)", (fid, text))
    for vid, fid, rec, sid in ((1, 1, "2026-12-01 10:00:00", "s1"), (2, 2, "2026-12-01 10:05:00", "s1"),
                               (3, 3, "2026-12-01 10:05:00", "s-old")):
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
        (2, "user", "CONTEXT COMPRESSION: The user grows bonsai", T0 - 90, 1, 1),         # service message in the user role
        (3, "user", "The user grows cacti", T0 - 80, 0, 0),                          # inactive
        (4, "user", "The user grows bonsai and ficuses on the balcony, it is a hobby", T0 - 10, 0, 1),   # turn of fact 1
        (5, "user", "Remember this", T0 + 200, 0, 1),                                    # turn of fact 2
        (6, "assistant", "Recorded a fact about the bees", T0 + 210, 0, 1),
    ])
    s.execute("insert into messages_fts(messages_fts) values('rebuild')")
    s.commit()
    s.close()


INDEX_DOCS = [(NOTES, "a.md", "Note A", "The notes about the pantry are kept in the archive")]
MANY_DOCS = [(NOTES, "d%d.md" % i, "Note %d" % i, "note number %d" % i) for i in range(1, 7)]


def make_qmd_index(home: Path, docs) -> None:
    """A synthetic qmd index where the eval reads the document texts from: documents + content, as qmd keeps them."""
    p = Path(os.environ.get("XDG_CACHE_HOME") or home / "cache") / "qmd" / "index.sqlite"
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


MANY_STUB = "#!/bin/sh\necho '%s'\n" % json.dumps([{"file": "qmd://%s/d%d.md" % (NOTES, i)} for i in range(1, 7)])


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
        cls.in_eval = Path(tempfile.mkdtemp(prefix=".test-", dir=EVAL))     # the reference must live inside eval/
        cls.addClassCleanup(shutil.rmtree, cls.in_eval, ignore_errors=True)

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="lim-eval-test-")
        self.addCleanup(self._tmp.cleanup)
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
        (self.home / "lim-graph" / "relevance.json").write_text(json.dumps({"endpoint": self.rerank_url}), encoding="utf-8")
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
                "LIM_EVAL_EMBEDDING_URL": embed or self.embed_url}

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
        self.assertEqual(data["by_type"]["fact"]["qmd"], {"hit": 1, "of": 1})
        self.assertEqual(data["by_type"]["environment"]["assoc_seeds"], {"hit": 1, "of": 1})
        text = self.rep.read_text(encoding="utf-8")
        self.assertIn("0 — passed", text)
        self.assertIn("Neighbouring runs", text)
        self.assertEqual(len(self.baseline()["history"]), 2)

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
        make_qmd_index(self.home, MANY_DOCS[:2] + [(NOTES, "d3.md", "About another thing", "a low document without the needed words")]
                       + MANY_DOCS[3:])
        with mock.patch.dict(os.environ, self.env()):
            docs, raw, retired = eval_mod.qmd("note number", 5, cli)
            self.assertEqual(retired, [])                                # no retired document in the pool
            self.assertEqual(raw, 6)                                     # the pool before the floor
            self.assertEqual(docs, ["%s/d%d.md" % (NOTES, i) for i in (1, 2, 4, 5, 6)])   # d3 below 0.30, d6 pulled in
            _Rerank.force = 0.1                                          # below the document floor 0.30, above the floors of facts
            self.assertEqual(eval_mod.qmd("note number", 5, cli), ([], 6, []))
            _Rerank.force = None
            off = relevance.RelevanceFilter(config={"enabled": False, "floors": dict(relevance.DEFAULT_FLOORS), "warnings": []},
                                             scorer=object())
            self.assertEqual(eval_mod.qmd("note number", 5, cli, flt=off)[0], ["%s/d%d.md" % (NOTES, i) for i in (1, 2, 3, 4, 5)])

    def test_qmd_floor_every_document_below_is_an_empty_channel_not_a_false_hit(self):
        self.stub_cli("all", "#!/bin/sh\necho '[{\"file\": \"qmd://%s/a.md\"}]'\n" % NOTES)   # qmd answers every question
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
        make_qmd_index(self.home, INDEX_DOCS + [(NOTES, "old.md", "An old note",
                                                 "The notes about the pantry. " + RETIRED_LINE + "\n")])
        both = [self.stub_cli("retired", "#!/bin/sh\necho '%s'\n" % json.dumps(
            [{"file": "qmd://%s/old.md" % NOTES}, {"file": "qmd://%s/a.md" % NOTES}]))]
        only_old = [self.stub_cli("only-old", "#!/bin/sh\necho '[{\"file\": \"qmd://%s/old.md\"}]'\n" % NOTES)]
        _Rerank.force = 0.9                                            # both above the floor: only the status tells them apart
        with mock.patch.dict(os.environ, self.env()):
            docs, raw, retired = eval_mod.qmd("notes", 5, both)
            self.assertEqual((raw, docs, retired), (2, ["%s/a.md" % NOTES], ["%s/old.md" % NOTES]))
            self.assertEqual(eval_mod.qmd("notes", 5, only_old), ([], 1, ["%s/old.md" % NOTES]))   # the retired-only case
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

    def test_missing_facts_db_is_broken(self):
        os.remove(self.home / "memory_store.db")
        code, out = self.run_eval()
        self.assertEqual(code, 2)
        self.assertIn("memory_store.db", out)

    def test_embedding_down_is_broken(self):
        code, out = self.run_eval(embed="http://127.0.0.1:9/v1/embeddings")
        self.assertEqual(code, 2)
        self.assertIn("embedding endpoint", out)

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
        rows = [("k%d" % i, "where is note number %d" % i, "doc:%s/a.md" % NOTES,
                 "known miss: test" if i < 8 else "", "fact") for i in range(25)]
        self.questions(rows)
        self.assertEqual(self.run_eval()[0], 0)                # 8 of 25 is inside the budget
        rows[8] = ("k8", rows[8][1], rows[8][2], "known miss: test", "fact")
        self.questions(rows)
        code, out = self.run_eval()
        self.assertEqual(code, 2)
        self.assertIn("the set has burned out", out)
        self.assertIn("9 of 25", out)

    def test_malformed_set_is_broken(self):
        self.questions([("q1", "where are the notes", "doc:%s/a.md" % NOTES, "", "misc")])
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
                             "history": [{"at": "2026-12-12 evening", "code": None, "questions": 25, "assoc_seeds": 16,
                                          "assoc_all": 18, "qmd": 4, "note": "a manual run without an exit code"}]})
        code, out = self.run_eval()
        self.assertEqual(code, 0, out)
        base = self.baseline()
        self.assertEqual(len(base["notes"]), 1)
        self.assertIn("assoc 16/18, qmd 4", base["notes"][0]["text"])
        self.assertIn("a manual run", base["notes"][0]["text"])
        self.assertTrue(all(isinstance(h["code"], int) for h in base["history"]))
        text = self.rep.read_text(encoding="utf-8")
        self.assertIn("Notes (not the reference", text)
        self.assertIn("assoc 16/18, qmd 4", text)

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
        self.negatives([("x1", "what was in the note about the old agent?", "note:old-record", "a retired record must not come back", "no-answer")])
        code, out = self.run_eval()                           # qmd returns a.md — not the withdrawn record
        self.assertEqual(code, 0, out)
        self.negatives([("x1", "what was in the note about the old agent?", "note:a", "a retired record must not come back", "no-answer")])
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
        self.assertNotIn("cacti", text)
        self.assertNotIn("bees", text)                   # assistant messages are not the user's words
        self.assertEqual(replay.parse_recorded("2026-12-01 10:00:00"), T0)
        self.assertEqual(replay.parse_recorded("2026-12-01T10:00:00.123456"), T0)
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
        for word in ("bonsai", "Remember", "I read", "hobby"):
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
        stem = "2026-12-04-the-user-demands-simple-edits-be-done"
        (self.notes / (stem + ".md")).write_text("# Note\n\nFact: The user demands that simple edits be done at once\n",
                                                  encoding="utf-8")
        self.old = root / "old.tsv"
        self.old.write_text("id\ttype\tquestion\texpect\tcomment\tstatus\n"
                            "q1\tpreference\tit annoys me when you dig in the config?\t" + stem + ".md\tthe user's words\t\n"
                            "q9\tenvironment\twhere is the note that does not exist?\t2026-12-09-no-such.md\t\t\n"
                            "n1\tno-answer\twhat is my shoe size?\t\t\t\n", encoding="utf-8")
        self.svc = types.SimpleNamespace(_nodes={"fact:7": {"kind": "fact", "label": "The user demands that simple edits be done at once"}})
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
        self.assertIn("q1\tit annoys me", text)
        self.assertIn("\tnote:2026-12-04-the-user-demands-simple-edits-be-done;fact:7\tthe user's words\tpreference\n", text)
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
