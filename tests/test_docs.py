"""Tests of scripts/lim-docs and of limgraph/docs.py on a temporary home: a stub qmd CLI, a synthetic qmd index and a stub
reranker endpoint — the real stores and services are neither read nor written. Standard library only.

The class Docs is the script; the class Library is limgraph/docs.py behind it: the sections of the memory, the BM25
pool by the route, the vector pool (qmd vsearch), the expansion of the question and the whole path (lookup) — on a
stub qmd CLI, a synthetic qmd index and a stand-in reranker.

Run: cd tests && python3 -m unittest test_docs
"""
from __future__ import annotations

import contextlib
import http.server
import importlib.util
import io
import json
import logging
import os
import re
import shlex
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import unittest
from importlib.machinery import SourceFileLoader
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from limgraph import chunks as chunked, docs as doclib, relevance  # noqa: E402

SCRIPT = HERE.parent / "scripts" / "lim-docs"
_loader = SourceFileLoader("lim_docs", str(SCRIPT))      # the script has no .py extension: the loader is named explicitly
docs = importlib.util.module_from_spec(importlib.util.spec_from_loader("lim_docs", _loader))
_loader.exec_module(docs)

INDEX_DOCS = [("notes", "a.md", "A note on the pantry", "Notes on the pantry lie in the archive"),
              ("notes", "b.md", "Soup by the recipe", "A recipe of soup and the weather"),
              ("owner", "o.md", "An own note", "Plans for the weekend and notes on projects")]
MANY_DOCS = [("notes", "d%d.md" % i, "Note %d" % i, "notes number %d" % i) for i in range(1, 7)]
RETIRED_DOCS = [("notes", "old.md", "An old note", "On the pantry: version 7.3.12.\nStatus: no longer valid\n"),
                ("notes", "cand.md", "A candidate note", "Notes on the pantry. Status: candidate\n"),
                ("notes", "removed/gone.md", "From the removed ones", "Notes on the pantry without a marker in the text.\nStatus: active\n")]


def enter(test, manager):
    """Enter a context manager for the time of a test (unittest has enterContext only since Python 3.11)."""
    value = manager.__enter__()
    test.addCleanup(manager.__exit__, None, None, None)
    return value


STUBS = {
    "ok": "#!/bin/sh\necho '%s'\n" % json.dumps([{"file": "qmd://notes/a.md", "title": "A note on the pantry"},
                                                   {"file": "qmd://notes/b.md", "title": "Soup by the recipe"}]),
    "empty": "#!/bin/sh\necho '[]'\n",
    "dead": "#!/bin/sh\necho 'index locked' >&2\nexit 3\n",
    "many": "#!/bin/sh\necho '%s'\n" % json.dumps([{"file": "qmd://notes/d%d.md" % i} for i in range(1, 7)]),
    "owner": "#!/bin/sh\ncase \"$*\" in *owner*) echo '[{\"file\": \"qmd://owner/o.md\"}]' ;; *) echo '[]' ;; esac\n",
    "retired": "#!/bin/sh\necho '%s'\n" % json.dumps([{"file": "qmd://notes/old.md"}, {"file": "qmd://notes/a.md"}]),
    "only-old": "#!/bin/sh\necho '[{\"file\": \"qmd://notes/old.md\"}]'\n",
    "cand": "#!/bin/sh\necho '[{\"file\": \"qmd://notes/cand.md\"}, {\"file\": \"qmd://notes/a.md\"}]'\n",
    "gone": "#!/bin/sh\necho '[{\"file\": \"qmd://notes/removed/gone.md\"}, {\"file\": \"qmd://notes/a.md\"}]'\n",
    "echo": "#!/bin/sh\nprintf '%s\\n' \"$*\" >> \"$0.log\"\necho '[]'\n",
}


@contextlib.contextmanager
def no_key():
    """No key of the cloud in this block: the environment alone and the variable absent — limgraph.secrets would find the
    real one in the environment file of Hermes, and a test must never reach the cloud."""
    with mock.patch.object(relevance.secrets, "_ENV", {}), mock.patch.dict(os.environ):
        os.environ.pop("LIM_GRAPH_CLOUD", None)
        os.environ.pop(relevance.DEFAULT_RERANK["api_key_env"], None)
        yield


class _Rerank(http.server.BaseHTTPRequestHandler):
    """Stub of the local reranker (Cohere format): a document sharing a 5-letter word stem with the query scores
    high, any other low; ``fail`` answers 500."""

    high, low, fail = 0.9, 0.001, False

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        if self.fail:
            self.send_response(500)
            self.end_headers()
            return
        words = {w[:5] for w in re.findall(r"\w{4,}", str(body.get("query", "")).lower())}
        results = [{"index": i, "relevance_score": self.high if words & {w[:5] for w in re.findall(r"\w{4,}", str(t).lower())} else self.low}
                   for i, t in enumerate(body.get("documents") or [])]
        out = json.dumps({"results": results}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *args):
        pass


class _Cloud(_Rerank):
    """The same stub as the cloud of a fixture: counts its own requests — the server that got one is told by ``self.server``."""
    calls: list = []

    def do_POST(self):
        _Cloud.calls.append(self.server)
        super().do_POST()


class Docs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = http.server.HTTPServer(("127.0.0.1", 0), _Rerank)
        cls.url = "http://127.0.0.1:%d/v1/rerank" % cls.server.server_address[1]
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.addClassCleanup(cls.server.shutdown)
        cls.addClassCleanup(cls.server.server_close)

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="lim-docs-test-")
        self.addCleanup(self._tmp.cleanup)
        self.home = Path(self._tmp.name)
        self.cli = {}
        for name, body in STUBS.items():
            p = self.home / ("qmd-" + name)
            p.write_text(body, encoding="utf-8")
            os.chmod(p, 0o755)
            self.cli[name] = str(p)
        (self.home / "lim-graph").mkdir()
        enter(self, no_key())                     # the cloud is never reached from a test: the key is the environment alone, and the variable is absent
        self.floor({"endpoint": self.url})
        self.index(INDEX_DOCS)
        self.addCleanup(setattr, _Rerank, "fail", _Rerank.fail)

    def floor(self, cfg: dict) -> None:
        cfg = {"rerank": {"model": ""}, **cfg}        # the local service alone: an empty model turns the cloud off (the fixtures are the floor of the local reranker)
        (self.home / "lim-graph" / "relevance.json").write_text(json.dumps(cfg), encoding="utf-8")

    def index(self, rows) -> None:
        p = self.home / "cache" / "qmd" / "index.sqlite"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.unlink(missing_ok=True)
        c = sqlite3.connect(p)
        c.executescript("create table documents(id integer primary key, collection text, path text, title text, hash text, active integer);"
                        "create table content(hash text primary key, doc text);")
        for i, (coll, path, title, body) in enumerate(rows):
            c.execute("insert into documents values (?, ?, ?, ?, ?, 1)", (i + 1, coll, path, title, "h%d" % i))
            c.execute("insert into content values (?, ?)", ("h%d" % i, body))
        c.commit()
        c.close()

    def env(self, stub: str) -> dict:
        return {"HERMES_HOME": str(self.home), "XDG_CACHE_HOME": str(self.home / "cache"),
                "LIM_QMD_CLI": shlex.quote(self.cli[stub]), "no_proxy": "127.0.0.1,localhost"}

    def run_docs(self, *args, stub: str = "ok"):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.dict(os.environ, self.env(stub)), contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = docs.main(list(args))
        return code, out.getvalue(), err.getvalue()

    def test_without_a_key_or_with_an_empty_model_the_cloud_is_not_called(self):
        """The cloud is named in the configuration: without a key the local stub answers and the cloud stub is not asked; with a
        key but an empty model, or without the consent, the cloud is off altogether; with all three the cloud stub answers
        (the counter works)."""
        cloud = http.server.HTTPServer(("127.0.0.1", 0), _Cloud)
        threading.Thread(target=cloud.serve_forever, daemon=True).start()
        self.addCleanup(cloud.shutdown)
        self.addCleanup(cloud.server_close)
        cloud_url = "http://127.0.0.1:%d/v1/rerank" % cloud.server_address[1]
        _Cloud.calls.clear()
        self.floor({"endpoint": self.url, "rerank": {"model": "mongodb/rerank-3-lite", "endpoint": cloud_url}})
        code, out, err = self.run_docs("notes", stub="ok")                      # no key (the fixture): the local stub answers
        self.assertEqual((code, "relevance 0.90" in out, len(_Cloud.calls)), (0, True, 0), out + err)
        with mock.patch.dict(os.environ, {relevance.DEFAULT_RERANK["api_key_env"]: "***"}):         # a key and a model, no consent
            code, out, err = self.run_docs("notes", stub="ok")
            self.assertEqual((code, "relevance 0.90" in out, len(_Cloud.calls)), (0, True, 0), out + err)
        with mock.patch.dict(os.environ, {relevance.DEFAULT_RERANK["api_key_env"]: "***", "LIM_GRAPH_CLOUD": "1"}):
            self.floor({"endpoint": self.url, "rerank": {"model": "", "endpoint": cloud_url}})
            code, out, err = self.run_docs("notes", stub="ok")                  # a key, an empty model: the cloud is off
            self.assertEqual((code, "relevance 0.90" in out, len(_Cloud.calls)), (0, True, 0), out + err)
            self.floor({"endpoint": self.url, "rerank": {"model": "mongodb/rerank-3-lite", "endpoint": cloud_url}})
            code, out, err = self.run_docs("notes", stub="ok")                  # a key and a model: the cloud stub is asked
            self.assertEqual((code, len(_Cloud.calls) > 0), (0, True), out + err)

    # ---- the floor ------------------------------------------------------------------------------------------
    def test_only_the_document_above_the_floor_is_shown(self):
        code, out, err = self.run_docs("notes on the pantry")
        self.assertEqual(code, 0, out + err)
        self.assertIn("1. A note on the pantry\n   notes/a.md · relevance 0.90", out)
        self.assertNotIn("b.md", out)                                   # «Soup by the recipe» is below the floor
        self.assertNotIn("WARNING", out)
        code, out, _ = self.run_docs("notes on the pantry", "--json")
        data = json.loads(out)
        self.assertEqual((code, data["status"], data["floor"], data["candidates"]), (0, "on", 0.30, 2))
        self.assertEqual([(r["path"], r["collection"], r["relevance"]) for r in data["results"]], [("notes/a.md", "notes", 0.9)])

    def test_nothing_above_the_floor_is_a_result_with_code_0(self):
        code, out, _ = self.run_docs("what is my locker number?")
        self.assertEqual(code, 0)
        self.assertIn("NOTHING FOUND (below the floor 0.30: 2)", out)
        code, out, _ = self.run_docs("what is my locker number?", "--json")
        data = json.loads(out)
        self.assertEqual((code, data["results"], data["candidates"]), (0, [], 2))

    def test_the_floor_comes_from_the_shared_configuration(self):
        self.floor({"endpoint": self.url, "qmd": 0.95})
        code, out, _ = self.run_docs("notes on the pantry")
        self.assertEqual(code, 0)
        self.assertIn("NOTHING FOUND (below the floor 0.95: 2)", out)
        self.floor({"endpoint": self.url, "qmd": 0.95, "enabled": False})
        code, out, _ = self.run_docs("notes on the pantry")
        self.assertEqual((code, out.count("\n")), (0, 5))               # two documents, a line each, no filtering
        self.assertIn("the floor is off", out)

    def test_next_survivor_takes_the_freed_place_and_n_cuts(self):
        self.index(MANY_DOCS[:2] + [("notes", "d3.md", "Of another thing", "a low document without the right words")] + MANY_DOCS[3:])
        code, out, _ = self.run_docs("notes", stub="many")
        self.assertEqual(code, 0)
        self.assertEqual(re.findall(r"notes/(d\d\.md)", out), ["d1.md", "d2.md", "d4.md", "d5.md", "d6.md"])
        code, out, _ = self.run_docs("notes", "-n", "2", stub="many")
        self.assertEqual(re.findall(r"notes/(d\d\.md)", out), ["d1.md", "d2.md"])

    def test_a_default_collection_the_index_does_not_hold_is_skipped(self):
        """qmd answers a missing collection with an error, so without -c only the collections of the index are asked; a
        collection named by hand is always asked."""
        self.index([row for row in INDEX_DOCS if row[0] == "notes"])
        log = Path(self.cli["echo"] + ".log")
        code, out, err = self.run_docs("pantry", stub="echo")
        self.assertEqual(code, 0, out + err)
        self.assertIn("notes", log.read_text(encoding="utf-8"))
        self.assertNotIn("owner", log.read_text(encoding="utf-8"))
        code, out, err = self.run_docs("pantry", "-c", "owner", stub="echo")
        self.assertEqual(code, 0, out + err)
        self.assertIn("owner", log.read_text(encoding="utf-8"))

    def test_collection_option_names_the_collections(self):
        code, out, _ = self.run_docs("notes", "-c", "owner", stub="owner")
        self.assertEqual(code, 0)
        self.assertIn("owner/o.md · relevance 0.90", out)

    # ---- the status of a document: retired apart, candidate with a mark -----------------------------------------
    def test_retired_document_goes_to_its_own_section(self):
        self.index(INDEX_DOCS + RETIRED_DOCS)
        code, out, err = self.run_docs("notes on the pantry", stub="retired")
        self.assertEqual(code, 0, out + err)
        self.assertIn("1. A note on the pantry\n   notes/a.md · relevance 0.90", out)
        self.assertIn("Retired notes (not counted as a hit):\n1. An old note\n   notes/old.md · relevance 0.90", out)
        self.assertNotIn("NOTHING FOUND", out)
        code, out, _ = self.run_docs("notes on the pantry", "--json", stub="retired")
        data = json.loads(out)
        self.assertEqual((code, data["candidates"], [r["path"] for r in data["results"]], [r["path"] for r in data["retired"]]),
                         (0, 2, ["notes/a.md"], ["notes/old.md"]))
        self.assertEqual((data["retired"][0]["relevance"], data["retired"][0]["title"]), (0.9, "An old note"))
        self.assertNotIn("status", data["results"][0])
        code, out, _ = self.run_docs("notes on the pantry", stub="only-old")
        self.assertEqual(code, 0, out)
        self.assertIn("NOTHING FOUND (above the floor only retired notes: 1; candidates 1)", out)   # a retired record is not a find
        self.assertIn("notes/old.md · relevance 0.90", out)

    def test_candidate_stays_in_the_results_with_a_mark(self):
        self.index(INDEX_DOCS + RETIRED_DOCS)
        code, out, _ = self.run_docs("notes on the pantry", stub="cand")
        self.assertEqual(code, 0, out)
        self.assertIn("1. A candidate note — candidate, not confirmed\n   notes/cand.md · relevance 0.90", out)
        self.assertIn("2. A note on the pantry\n   notes/a.md · relevance 0.90", out)
        self.assertNotIn("Retired notes", out)
        code, out, _ = self.run_docs("notes on the pantry", "--json", stub="cand")
        data = json.loads(out)
        self.assertEqual([(r["path"], r.get("status")) for r in data["results"]],
                         [("notes/cand.md", "candidate"), ("notes/a.md", None)])
        self.assertEqual(data["retired"], [])

    def test_removed_directory_is_retired_by_path(self):
        self.index(INDEX_DOCS + RETIRED_DOCS)
        code, out, _ = self.run_docs("notes on the pantry", stub="gone")
        self.assertEqual(code, 0, out)
        self.assertIn("Retired notes (not counted as a hit):\n1. From the removed ones\n   notes/removed/gone.md · relevance 0.90", out)
        self.assertEqual(out.count("From the removed ones"), 1)                 # only in the retired section

    def test_the_query_is_the_stemmed_expression_of_the_measurement(self):
        code, out, _ = self.run_docs("notes on the pantry", stub="echo")
        self.assertEqual(code, 0, out)
        calls = Path(self.cli["echo"] + ".log").read_text(encoding="utf-8")   # the stub writes the arguments of every call
        self.assertIn("search note* AND pantry* -c notes -n 20 --format json\n", calls)
        self.assertIn("search note* AND pantry* -c owner -n 20 --format json\n", calls)
        self.assertIn("search note* -c notes -n 3 --format json\n", calls)
        self.assertIn("search pantry* -c notes -n 3 --format json\n", calls)
        self.assertNotIn("notes on the pantry", calls)              # the raw query is not what qmd gets
        self.assertIn("NOTHING FOUND (qmd returned no candidates)", out)

    # ---- unavailable services ------------------------------------------------------------------------------
    def test_reranker_down_keeps_the_output_unfiltered_with_code_3(self):
        _Rerank.fail = True
        code, out, _ = self.run_docs("what is my locker number?")
        self.assertEqual(code, 3)
        self.assertIn("filter unavailable", out)
        self.assertIn("notes/a.md · relevance —", out)
        self.assertIn("notes/b.md · relevance —", out)
        code, out, _ = self.run_docs("what is my locker number?", "--json")
        data = json.loads(out)
        self.assertEqual((code, data["status"], [r["relevance"] for r in data["results"]]), (3, "unavailable", [None, None]))

    def test_qmd_index_unreadable_is_code_3(self):
        (self.home / "cache" / "qmd" / "index.sqlite").write_bytes(b"not a database " * 100)
        code, out, _ = self.run_docs("notes on the pantry")
        self.assertEqual(code, 3)
        self.assertIn("filter unavailable", out)

    def test_qmd_down_is_code_2_and_empty_is_a_result(self):
        code, out, err = self.run_docs("notes on the pantry", stub="dead")
        self.assertEqual(code, 2)
        self.assertIn("qmd search returned code 3", err)
        code, out, _ = self.run_docs("notes on the pantry", stub="empty")
        self.assertEqual(code, 0)
        self.assertIn("NOTHING FOUND", out)
        self.assertEqual(self.run_docs("   ")[0], 2)                   # an empty query is not a search
        self.assertEqual(self.run_docs("notes", "-n", "0")[0], 2)

    # ---- the command itself ---------------------------------------------------------------------------------
    def test_script_runs_under_the_system_python(self):
        p = subprocess.run([sys.executable, str(SCRIPT), "notes on the pantry", "--json"],
                           env=dict(os.environ, **self.env("ok")), capture_output=True, text=True, timeout=60)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual([r["path"] for r in json.loads(p.stdout)["results"]], ["notes/a.md"])
        self.assertTrue(os.access(SCRIPT, os.X_OK))


# ---- limgraph/docs.py: the sections, the BM25 pool by the route, the vector pool, the expansion, the whole path --------
QMD_STUB = r"""#!/usr/bin/env python3
import json, os, sys
verb, args = sys.argv[1], sys.argv[2:]
with open(os.environ["STUB_LOG"], "a", encoding="utf-8") as f:       # every call with its arguments
    f.write(json.dumps([verb] + args, ensure_ascii=False) + "\n")
answers = json.load(open(os.environ["STUB_ANSWERS"], encoding="utf-8"))   # {verb: {collection: [hits]}} (any query)
mode = answers.get("mode", "ok")
if mode == "dead" or (mode == "vdead" and verb == "vsearch"):       # qmd is down
    print("index locked", file=sys.stderr)
    sys.exit(3)
if mode == "vpending" and verb == "vsearch":                        # documents without vectors: qmd update ran, qmd embed did not
    print('Tip: 40 documents need embeddings. Run "qmd embed" to index them.', file=sys.stderr)
    sys.exit(1)
if mode == "garbage":                                               # qmd exits 0 with a plain-text message
    print("Collection not found: " + args[0])
    sys.exit(0)
colls = [a for i, a in enumerate(args) if i and args[i - 1] == "-c"]
hits = [h for c in colls for h in answers.get(verb, {}).get(c, [])]
print(json.dumps(hits[:int(args[args.index("-n") + 1])], ensure_ascii=False))
"""
LIB_DOCS = [("notes", "a.md", "A note on the pantry", "Notes on the pantry lie in the archive"),
            ("notes", "b.md", "Soup by the recipe", "A recipe of soup and the weather"),
            ("notes", "v.md", "A vector note", "The pantry was met by vectors. Status: candidate"),
            ("notes", "removed/gone.md", "From the removed ones", "The pantry, but from the removed ones"),
            ("notes", "m.md", "The toolbox", "Krita with Inkscape and Scribus"),
            ("tasks", "t.md", "A task", "A task on the pantry this week"),
            ("system", "s.md", "The layout", "How it is built")]
LONG_HEAD = "An opening that has not the right words.\n" * 30        # longer than DOC_CHARS: the window of the reranker ends before the place the question is about
LONG_DOCS = [("notes", "long.md", "A long record", LONG_HEAD + "Notes on the pantry lie in the archive deeper than the window.\n" + "tail of the text\n" * 20),
             ("notes", "long-old.md", "An old long one", "Status: no longer valid\n" + LONG_HEAD + "Notes on the pantry: the old version.\n"),
             ("notes", "short.md", "A short note", "The pantry in short")]
LONG_CHUNK = "Notes on the pantry lie in the archive deeper than the window."
TEST_LOG = logging.getLogger("lim-graph.test")
TEST_LOG.propagate = False                                                # the warnings of the stand-ins stay out of the test output


def described(call: list) -> tuple:
    """(verb, query, collections, n) of a logged call of the stub qmd."""
    verb, args = call[0], call[1:]
    return (verb, args[0], tuple(a for i, a in enumerate(args) if i and args[i - 1] == "-c"), int(args[args.index("-n") + 1]))


def make_index(path: Path, rows, vectors: dict | None = None) -> None:
    """A synthetic qmd index (documents + content, as qmd keeps them) at ``path``; ``vectors``: {path: where the chunks of the
    document start in its body} adds the table content_vectors of qmd (hash, seq, pos) for those documents — an index without
    it is what qmd kept before the vectors, and what the tests of the heads alone need."""
    c = sqlite3.connect(path)
    c.executescript("create table documents(id integer primary key, collection text, path text, title text, hash text, active integer);"
                    "create table content(hash text primary key, doc text);")
    for i, (coll, p, title, body) in enumerate(rows):
        c.execute("insert into documents values (?, ?, ?, ?, ?, 1)", (i + 1, coll, p, title, "h%d" % i))
        c.execute("insert into content values (?, ?)", ("h%d" % i, body))
    if vectors:
        c.execute("create table content_vectors(hash text not null, seq integer not null, pos integer not null, primary key (hash, seq))")
        for i, (coll, p, _, _) in enumerate(rows):
            for seq, pos in enumerate(vectors.get(coll + "/" + p, [])):
                c.execute("insert into content_vectors values (?, ?, ?)", ("h%d" % i, seq, pos))
    c.commit()
    c.close()


class StubReranker:
    """A stand-in reranker: a document sharing a 5-letter word stem with the question scores 0.9, any other 0.001;
    remembers the questions it was asked with (the variants of the question are seen here) and the texts of every ask
    (what the reranker was given to read)."""

    def __init__(self, error=None):
        self.questions, self.documents, self.error = [], [], error

    def score(self, query, texts):
        self.questions.append(query)
        self.documents.append(list(texts))
        if self.error:
            raise self.error
        words = {w[:5] for w in re.findall(r"\w{4,}", query.lower())}
        return [0.9 if words & {w[:5] for w in re.findall(r"\w{4,}", str(t).lower())} else 0.001 for t in texts]


class Library(unittest.TestCase):
    def setUp(self):
        enter(self, no_key())                    # RelevanceFilter() of the library reads the configuration: the cloud is off without the key
        tmp = Path(tempfile.mkdtemp(prefix="lim-docs-lib-"))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        stub = tmp / "qmd"
        stub.write_text(QMD_STUB, encoding="utf-8")
        self.cli = [sys.executable, str(stub)]
        self.log, self.answers_path = tmp / "calls.log", tmp / "answers.json"
        hit = lambda coll, p, title, **extra: dict({"file": "qmd://%s/%s" % (coll, p), "title": title}, **extra)  # noqa: E731
        self.answers = {
            "search": {"notes": [hit("notes", "a.md", "A note on the pantry"), hit("notes", "b.md", "Soup by the recipe")],
                       "owner": [hit("owner", "o.md", "An own note")],
                       "tasks": [hit("tasks", "t.md", "A task")]},
            "vsearch": {"notes": [hit("notes", "a.md", "A note on the pantry", score=0.62, line=1,       # the best chunk first
                                              snippet="@@ -8,4 @@ (7 before, 19 after)\nNotes on the pantry lie in the archive"),
                                          hit("notes", "a.md", "A note on the pantry", score=0.41, line=9,      # the same file again: its chunk is not kept
                                              snippet="@@ -30,2 @@ (29 before)\nanother chunk of the same file"),
                                          hit("notes", "v.md", "A vector note", score=0.55, line=3),       # no snippet — no chunk
                                          hit("notes", "removed/gone.md", "From the removed ones", score=0.5, line=1,
                                              snippet="The pantry, but from the removed ones")],
                        "tasks": [hit("tasks", "t.md", "A task", score=0.5, line=2)]}}
        self.write_answers()
        env = mock.patch.dict(os.environ, {"STUB_LOG": str(self.log), "STUB_ANSWERS": str(self.answers_path)})
        env.start()
        self.addCleanup(env.stop)
        self.index = tmp / "index.sqlite"
        make_index(self.index, LIB_DOCS)
        self.cfg = relevance.load_config(tmp / "no-relevance.json")       # the defaults: the file does not exist
        self.cfg["endpoint"] = "http://127.0.0.1:9/v1/rerank"
        self.scorer = StubReranker()
        self.flt = relevance.RelevanceFilter(self.cfg, scorer=self.scorer, log=TEST_LOG)

    def write_answers(self, **extra) -> None:
        self.answers.update(extra)
        self.answers_path.write_text(json.dumps(self.answers, ensure_ascii=False), encoding="utf-8")

    def calls(self) -> list:
        return [json.loads(line) for line in self.log.read_text(encoding="utf-8").splitlines()] if self.log.exists() else []

    # ---- the sections and the BM25 pool by the route ---------------------------------------------------------
    def test_sections_and_collections_for_merges_in_order(self):
        self.assertEqual(doclib.SECTIONS, {s: (s,) for s in ("notes", "tasks", "system", "journal", "research", "library", "owner", "archive", "sources")})
        self.assertEqual(doclib.NOTES_SECTION, "notes")
        table = {"archive": ["summaries", "sessions"], "notes": "decisions"}
        self.assertEqual(doclib.collections_for(["archive", "notes", "tasks", "notes"]), ("archive", "notes", "tasks"))   # the order of the route, a collection once
        self.assertEqual(doclib.collections_for(["archive", "notes"], table), ("summaries", "sessions", "decisions"))      # an own table: several collections, or one as a string
        self.assertEqual(doclib.collections_for([]), ())
        with self.assertRaises(ValueError):
            doclib.collections_for(["notes", "nope"])                            # an unknown section is an error

    def test_candidates_by_sections_search_only_the_collections_of_the_route(self):
        docs = doclib.candidates(self.cli, "notes on the pantry", sections=["archive", "notes", "tasks"])
        calls = [described(c) for c in self.calls()]
        self.assertEqual([c[2] for c in calls if c[3] == 20], [("archive",), ("notes",), ("tasks",)])   # the expression in every collection of the route
        self.assertEqual([(c[1], c[2]) for c in calls if c[3] == 3],
                         [(stem, (coll,)) for stem in ("note*", "pantry*") for coll in ("archive", "notes", "tasks")])   # one stem at a time in every collection of the route: the first one and the notes, then the rest
        self.assertEqual(calls[0][1], "note* AND pantry*")
        self.assertEqual(list(docs), ["notes/a.md", "notes/b.md", "tasks/t.md"])            # native order
        self.assertFalse(any("owner" in c[2] for c in calls))                                           # outside the route — not asked

    def test_stems_alone_reach_the_notes_even_when_the_route_starts_elsewhere(self):
        # a single short word of the question often lives in a note even when the route starts with another section
        doclib.candidates(self.cli, "where does the label printer of the office live", sections=["system", "notes", "tasks"])
        alone = [(c[1], c[2]) for c in map(described, self.calls()) if c[3] == 3]
        self.assertEqual({c[1] for c in alone}, {("system",), ("notes",), ("tasks",)})           # the first collection and the notes, then every other one
        self.assertEqual([c[1] for c in alone[:3]], [("system",), ("notes",), ("tasks",)])       # of one stem: the first collection and the notes ahead of the rest
        self.assertEqual(len({c[0] for c in alone}), len(doclib._core().query_tokens("where does the label printer of the office live")))   # every stem in every collection

    def test_every_stem_alone_is_searched_in_every_collection_of_the_route(self):
        """A single word of the question may live only in a document of a later section of a wide route: every stem goes to every
        collection of the route, not to the first one and the notes alone."""
        doclib.candidates(self.cli, "when does the weekly digest arrive", sections=["notes", "system", "tasks", "journal", "research"])
        alone = [(c[2], c[1]) for c in map(described, self.calls()) if c[3] == 3]
        order = ("notes", "system", "tasks", "journal", "research")
        self.assertEqual([c[0] for c in alone[:5]], [(coll,) for coll in order])                         # the first stem, in the order of the route
        self.assertEqual({c[1] for c in alone}, {"week*", "digest*", "arriv*"})                           # every stem of the question
        self.assertTrue(all({c[0] for c in alone[i:i + 5]} == {(coll,) for coll in order} for i in (0, 5, 10)))

    def test_sections_win_over_collections_and_without_them_it_is_as_before(self):
        doclib.candidates(self.cli, "notes on the pantry", ("owner",), sections=["tasks"])
        self.assertEqual({c[2] for c in map(described, self.calls())}, {("tasks",)})                        # both given: the route wins
        self.log.unlink()
        doclib.candidates(self.cli, "notes on the pantry", ("tasks", "tasks"))
        self.assertEqual({c[2] for c in map(described, self.calls())}, {("tasks",)})                        # collections as before
        self.log.unlink()
        docs = doclib.candidates(self.cli, "notes on the pantry")
        calls = list(map(described, self.calls()))
        self.assertEqual([c[2] for c in calls if c[3] == 20], [("notes",), ("owner",)])         # the default COLLECTIONS
        self.assertEqual([c[2] for c in calls if c[3] == 3], [("notes",), ("owner",)] * 2)     # each stem alone in every one of them
        self.assertEqual(list(docs), ["notes/a.md", "notes/b.md", "owner/o.md"])

    def test_candidates_take_a_ready_expression_and_search_the_added_words_alone(self):
        expr = 'docker* AND redis* OR container* OR cach*'
        doclib.candidates(self.cli, "docker and redis", sections=["notes"], expr=expr, added=("container", "cache"))
        calls = list(map(described, self.calls()))
        self.assertEqual(calls[0], ("search", expr, ("notes",), 20))                             # the BM25 expression of expand as it is
        self.assertEqual([(c[1], c[2], c[3]) for c in calls[1:]],
                         [(stem, ("notes",), 3) for stem in ("docker*", "redis*", "container*", "cach*")])       # the added words alone, like the stems

    # ---- the vector pool -----------------------------------------------------------------------------------------
    def test_vcandidates_is_one_call_and_a_path_once_with_its_best_score(self):
        vec = doclib.vcandidates(self.cli, "phone and calendar", ("notes", "tasks"), 10)
        self.assertEqual(self.calls(), [["vsearch", "phone and calendar", "-c", "notes", "-c", "tasks", "-n", "10", "--format", "json"]])
        self.assertEqual(vec, {"notes/a.md": {"title": "A note on the pantry", "score": 0.62, "chunk": "Notes on the pantry lie in the archive"},   # the second chunk of the file is gone, the hunk header is cut off
                               "notes/v.md": {"title": "A vector note", "score": 0.55, "chunk": ""},            # no snippet — no chunk
                               "notes/removed/gone.md": {"title": "From the removed ones", "score": 0.5, "chunk": "The pantry, but from the removed ones"},
                               "tasks/t.md": {"title": "A task", "score": 0.5, "chunk": ""}})                        # the score as qmd prints it
        self.log.unlink()
        self.assertEqual(doclib.vcandidates(self.cli, "q", ("tasks",), 0), {})        # k 0 turns the vector channel off: nothing is asked
        self.assertEqual(doclib.vcandidates(self.cli, "q", (), 10), {})
        self.assertEqual(self.calls(), [])

    def test_vcandidates_failure_is_qmd_unavailable_not_an_empty_pool(self):
        self.write_answers(mode="dead")
        with self.assertRaises(doclib.QmdUnavailable) as cm:
            doclib.vcandidates(self.cli, "q", ("notes",), 5)
        self.assertIn("qmd vsearch returned code 3", str(cm.exception))
        self.write_answers(mode="garbage")
        with self.assertRaises(doclib.QmdUnavailable) as cm:
            doclib.vcandidates(self.cli, "q", ("notes",), 5)
        self.assertIn("did not return JSON", str(cm.exception))

    # ---- a long document: the reranker reads the chunk of the vector search, the status — the head -------------------------
    DIARY = ("journal", "2030-01-03.md", "Journal", LONG_HEAD + "On the pantry in the journal.\n")     # long, with a chunk — of another section
    DIARY_CHUNK = "On the pantry in the journal."

    def test_texts_scores_a_long_document_by_its_chunk_in_chunk_sections_and_everything_else_by_the_head(self):
        exact = "x" * doclib.DOC_CHARS                                                 # exactly DOC_CHARS: not longer — the head as ever
        self.index.unlink()
        make_index(self.index, LIB_DOCS + LONG_DOCS + [self.DIARY, ("notes", "exact.md", "Exact", exact)])
        docs = {p: "" for p in ("notes/long.md", "notes/long-old.md", "notes/short.md", "notes/exact.md",
                                "notes/a.md", "notes/nope.md", "journal/2030-01-03.md")}
        chunks = {"notes/long.md": LONG_CHUNK, "notes/short.md": "The pantry in short", "notes/exact.md": "a chunk",
                  "notes/nope.md": "a chunk of a document outside the index", "notes/removed/gone.md": "a chunk of a document outside the pool",
                  "journal/2030-01-03.md": self.DIARY_CHUNK}
        heads = doclib.texts(docs, self.index)
        self.assertEqual(heads["notes/long.md"], "A long record\n" + LONG_HEAD[:doclib.DOC_CHARS])   # without chunks — as ever
        scored = doclib.texts(docs, self.index, chunks=chunks, chunk_sections=["notes"])
        self.assertEqual(scored.pop("notes/long.md"), "A long record\n" + LONG_CHUNK)   # longer than DOC_CHARS with a chunk, in chunk_sections: by its chunk — this index has no content_vectors: the snippet itself, as before the full chunks
        self.assertEqual(scored, {p: heads[p] for p in scored})   # a short document, one exactly DOC_CHARS long, one without a chunk, one outside the index, a diary of another section: byte for byte
        by_diary = doclib.texts(docs, self.index, chunks=chunks, chunk_sections=("journal", "tasks"))
        self.assertEqual(by_diary.pop("journal/2030-01-03.md"), "Journal\n" + self.DIARY_CHUNK)   # the section decides, not the length
        self.assertEqual(by_diary, {p: heads[p] for p in by_diary})                             # the note with its chunk is by the head here
        self.assertEqual(doclib.texts(docs, self.index, chunks=chunks, chunk_sections=[]), heads)   # no section — the chunks are off
        self.assertEqual(doclib.texts(docs, self.index, chunks={}), heads)
        with mock.patch.object(relevance, "load_config", return_value={"chunk_sections": ["journal"]}):   # the sections not given — the configuration of the filter
            self.assertEqual(doclib.texts(docs, self.index, chunks=chunks), {**heads, "journal/2030-01-03.md": "Journal\n" + self.DIARY_CHUNK})

    # ---- a long document with a vector search hit: the reranker reads the full chunk of the index that holds the snippet ------
    # The snippet qmd vsearch prints is a window of 300–400 characters, often without the terms of the answer; the chunk of the
    # index that holds it has them.
    INTRO = "An introduction of the journal without the right words. " * 24                     # ~1 340 characters: the first chunk of the index
    ADVICE = ("### Advice: a label printer for the ABC office — given\n**11:30** — a question on a label printer for the ABC office. "
              + "Three options are compared: a thermal one on a shelf, an inkjet one of the shop, one for rent by month. " * 10)   # ~1 100 characters: the second chunk — the answer
    TAIL = " ".join(f"A line of the tail number {i} after the answer without the right words." for i in range(40))   # ~2 800 characters: the third chunk, every sentence its own
    DIARY2 = "journal/2030-01-05.md"

    def test_texts_scores_a_long_document_by_the_full_chunk_of_the_index_that_holds_the_snippet(self):
        body = self.INTRO + self.ADVICE + self.TAIL
        pos = [0, len(self.INTRO), len(self.INTRO) + len(self.ADVICE)]
        self.index.unlink()
        make_index(self.index, LIB_DOCS + [("journal", "2030-01-05.md", "Journal", body)], vectors={self.DIARY2: pos})
        docs = {self.DIARY2: ""}
        snippet = self.ADVICE[400:700]                                     # what qmd vsearch prints: a window of the chunk, 300 characters, without the terms of the question
        self.assertEqual(doclib.texts(docs, self.index, chunks={self.DIARY2: snippet}), {self.DIARY2: "Journal\n" + self.ADVICE.strip()})   # the whole chunk of the index, not the window and not the head
        self.assertEqual(doclib.texts(docs, self.index, chunks={self.DIARY2: " \n" + self.TAIL[:300] + "\n"}),
                         {self.DIARY2: "Journal\n" + self.TAIL})          # the window of the last chunk — up to the end of the body; the ends of the snippet are not looked up
        self.assertEqual(doclib.texts(docs, self.index, chunks={self.DIARY2: self.INTRO[700:900]}),
                         {self.DIARY2: "Journal\n" + self.INTRO.rstrip()})   # the first chunk: from the start of the body to the second position
        self.assertEqual(doclib.texts(docs, self.index, chunks={self.DIARY2: "---\ntags: [journal]\n" + self.ADVICE[400:700]}),
                         {self.DIARY2: "Journal\n" + self.ADVICE.strip()})   # a window that opens with the frontmatter of the file: the first line worth looking up is taken

    def test_texts_falls_back_to_the_snippet_when_the_index_has_no_chunks_or_the_snippet_is_not_in_the_body(self):
        body = self.INTRO + self.ADVICE + self.TAIL
        docs = {self.DIARY2: ""}
        snippet = self.ADVICE[400:700]
        shown = "Journal\n" + snippet.strip()                             # the text is stripped at its ends, as ever
        self.index.unlink()
        make_index(self.index, LIB_DOCS + [("journal", "2030-01-05.md", "Journal", body)])       # an index without content_vectors (a qmd before the vectors)
        self.assertEqual(doclib.texts(docs, self.index, chunks={self.DIARY2: snippet}), {self.DIARY2: shown})
        self.index.unlink()
        make_index(self.index, LIB_DOCS + [("journal", "2030-01-05.md", "Journal", body)], vectors={"notes/a.md": [0, 10]})   # the vectors of another document alone
        self.assertEqual(doclib.texts(docs, self.index, chunks={self.DIARY2: snippet}), {self.DIARY2: shown})
        stale = "a chunk of an old version of the document that the body no longer holds"
        self.index.unlink()
        make_index(self.index, LIB_DOCS + [("journal", "2030-01-05.md", "Journal", body)], vectors={self.DIARY2: [0, len(self.INTRO)]})
        self.assertEqual(doclib.texts(docs, self.index, chunks={self.DIARY2: stale}), {self.DIARY2: "Journal\n" + stale})   # the document was rehashed after the hit
        self.assertEqual(doclib.texts(docs, self.index, chunks={self.DIARY2: self.ADVICE[400:700]}),
                         {self.DIARY2: "Journal\n" + body[len(self.INTRO):].rstrip()})   # the last position runs to the end of the body: the chunk holds the window

    def test_a_chunk_longer_than_the_limit_is_cut_at_the_end_of_a_sentence(self):
        sentences = [f"Sentence number {i} speaks of the pantry and the archive of notes." for i in range(300)]   # more than twice CHUNK_CHARS of whole sentences
        self.index.unlink()
        make_index(self.index, [("notes", "big.md", "A big note", " ".join(sentences))], vectors={"notes/big.md": [0]})
        text = doclib.texts({"notes/big.md": ""}, self.index, chunks={"notes/big.md": sentences[5]})["notes/big.md"]
        title, _, cut = text.partition("\n")
        self.assertEqual(title, "A big note")
        self.assertTrue(" ".join(sentences).startswith(cut))               # a prefix of the chunk
        self.assertLessEqual(len(cut), doclib.CHUNK_CHARS)                  # never over the limit
        self.assertGreater(len(cut), doclib.CHUNK_CHARS // 2)
        self.assertTrue(cut.endswith("."))                                  # the end of a sentence, never a bare number of characters

    def test_every_section_whose_documents_the_vector_search_finds_reads_by_the_chunk_by_default(self):
        self.assertEqual(relevance.DEFAULT_CHUNK_SECTIONS, ("notes", "tasks", "system", "journal", "research", "library"))
        self.assertEqual(self.cfg["chunk_sections"], ["notes", "tasks", "system", "journal", "research", "library"])

    def test_lookup_scores_a_long_document_by_the_full_chunk_of_the_vector_channel(self):
        body = self.INTRO + self.ADVICE + self.TAIL
        self.index.unlink()
        make_index(self.index, [("journal", "2030-01-05.md", "Journal", body)], vectors={self.DIARY2: [0, len(self.INTRO), len(self.INTRO) + len(self.ADVICE)]})
        vector = {"journal": [{"file": "qmd://" + self.DIARY2, "title": "", "score": 0.6, "line": 31, "snippet": "@@ -31,2 @@ (30 before)\n" + self.ADVICE[400:700]}]}
        self.write_answers(search={}, vsearch=vector)                     # the vector channel alone, with a window of the second chunk
        out = doclib.lookup(self.cli, "which label printer did you advise me", sections=["journal"], n=5, flt=self.flt, index=self.index)
        self.assertEqual([(r["path"], r["relevance"]) for r in out["results"]], [(self.DIARY2, 0.9)])   # the terms of the question are in the chunk and outside the window
        self.assertEqual(self.scorer.documents[0], ["Journal\n" + self.ADVICE.strip()])   # what the reranker read (the variant of the expansion asks again with the same texts)

    def test_lookup_scores_a_long_document_by_the_chunk_of_the_vector_channel(self):
        self.index.unlink()
        make_index(self.index, LIB_DOCS + LONG_DOCS)
        long, old = "notes/long.md", "notes/long-old.md"
        vector = {"notes": [{"file": "qmd://" + long, "title": "", "score": 0.6, "line": 31, "snippet": "@@ -31,2 @@ (30 before)\n" + LONG_CHUNK},
                                    {"file": "qmd://" + old, "title": "", "score": 0.5, "line": 31, "snippet": "Notes on the pantry: the old version."}]}
        self.flt.cfg["chunk_sections"] = ["notes"]                # the section of these documents: the chunk is applied
        self.write_answers(search={}, vsearch=vector)            # the vector channel alone: BM25 found nothing
        out = doclib.lookup(self.cli, "notes on the pantry", sections=["notes"], n=5, flt=self.flt, index=self.index)
        self.assertEqual([(r["path"], r["relevance"], r.get("status")) for r in out["results"]], [(long, 0.9, None)])   # 0.001 by the head, 0.9 by the chunk
        self.assertEqual([(r["path"], r["relevance"]) for r in out["retired"]], [(old, 0.9)])     # scored by the chunk, retired by the marker of the head
        self.assertEqual(self.scorer.documents, [["A long record\n" + LONG_CHUNK, "An old long one\nNotes on the pantry: the old version."]])   # what the reranker read
        self.assertEqual((out["candidates"], out["vector"], out["status"]), (2, {long: 0.6, old: 0.5}, "on"))
        self.flt.cfg["chunk_sections"] = ["journal", "system"]   # the documents are of another section: by the head, as before the chunks
        out = doclib.lookup(self.cli, "notes on the pantry", sections=["notes"], n=5, flt=self.flt, index=self.index)
        self.assertEqual((out["results"], out["retired"]), ([], []))     # 0.001 by the head: below the floor, the old one too
        self.assertEqual(self.scorer.documents[-1], ["A long record\n" + LONG_HEAD[:doclib.DOC_CHARS],
                                                      "An old long one\n" + ("Status: no longer valid\n" + LONG_HEAD)[:doclib.DOC_CHARS]])
        self.write_answers(search={"notes": [{"file": "qmd://" + long, "title": ""}]}, vsearch={})   # from BM25 alone: no chunk — by the head, as ever
        out = doclib.lookup(self.cli, "notes on the pantry", sections=["notes"], n=5, flt=self.flt, index=self.index)
        self.assertEqual((out["candidates"], out["results"]), (1, []))                              # 0.001 by the head: below the floor
        self.assertEqual(self.scorer.documents[-1], ["A long record\n" + LONG_HEAD[:doclib.DOC_CHARS]])

    # ---- the expansion -------------------------------------------------------------------------------------------
    def test_expand_adds_the_other_names_of_the_alias_and_the_synonyms(self):
        q = "what did I decide about the calendar?"
        aliases = {"calendar": ("calendar", "agenda", "planner")}
        synonyms = {"terminal": ("shell", "console")}
        self.assertEqual(doclib.expand(q, aliases, synonyms),
                         (q + " agenda planner", doclib.expression(doclib.tokens(q)) + " OR agenda* OR planner*"))
        self.assertEqual(doclib.added_words(q, aliases), ("agenda", "planner"))             # the met name itself is not added
        expanded, bm25 = doclib.expand("how to open the terminal", None, synonyms)            # unpacks as the pair
        self.assertEqual((expanded, bm25), ("how to open the terminal shell console",
                                           doclib.expression(doclib.tokens("how to open the terminal")) + " OR shell* OR consol*"))
        docker = {"docker": ("docker", "container"), "jq": ("jq", "json-query")}
        self.assertEqual(doclib.expand("on dockers and jq", docker),
                         ("on dockers and jq container json-query", 'docker* AND "jq" OR container* OR "json-query"'))   # an ending behind a long name is met; the short name — whole
        self.assertEqual(doclib.added_words("DOCKER on a laptop", docker), ("container",))   # case-insensitive
        self.assertEqual(doclib.added_words("weather", docker), ())                         # an entity not met adds nothing
        self.assertEqual(doclib.added_words(q, {"calendar": "calendar"}), ())            # a string is one name

    def test_expand_without_a_meeting_changes_nothing(self):
        q = "the weather in the north"
        self.assertEqual(doclib.expand(q, {"calendar": ("calendar", "agenda")}, {"terminal": ("shell",)}),
                         (q, doclib.expression(doclib.tokens(q))))
        self.assertEqual(doclib.expand("is it on"), ("is it on", "is it on"))                 # no search words: the query as is
        q = "the jq-tool works"
        self.assertEqual(doclib.expand(q, {"jq": ("jq", "calendar", "agenda")}),
                         (q + " calendar agenda", doclib.expression(doclib.tokens(q)) + " OR calendar* OR agenda*"))
        self.assertEqual(doclib.added_words("in the jquery box", {"jq": ("jq", "calendar")}), ())  # a short name is met as a whole word only

    # ---- the whole path: the pool of the two channels, the floor, the status ----------------------------------
    def test_lookup_collects_the_pool_from_both_channels(self):
        out = doclib.lookup(self.cli, "notes on the pantry", sections=["notes", "tasks"], n=5, flt=self.flt, index=self.index)
        self.assertEqual([c for c in map(described, self.calls()) if c[0] == "vsearch"],
                         [("vsearch", "notes on the pantry", ("notes", "tasks"), 10)])          # one call over the route
        self.assertEqual((out["collections"], out["candidates"]), (["notes", "tasks"], 5))     # a, b, t from BM25 + v, gone from the vector channel
        self.assertEqual(out["vector"], {"notes/a.md": 0.62, "notes/v.md": 0.55, "tasks/t.md": 0.5, "notes/removed/gone.md": 0.5})
        self.assertEqual(out["results"][0], {"path": "notes/a.md", "collection": "notes", "title": "A note on the pantry", "relevance": 0.9})
        self.assertEqual([(r["path"], r["relevance"], r.get("status")) for r in out["results"]],
                         [("notes/a.md", 0.9, None), ("tasks/t.md", 0.9, None), ("notes/v.md", 0.9, "candidate")])   # native order; b is below the floor
        self.assertEqual([r["path"] for r in out["retired"]], ["notes/removed/gone.md"])      # from the vector channel too
        self.assertEqual((out["status"], out["floor"], out["warning"], out["variants"]), ("on", 0.3, None, []))
        self.assertEqual(self.scorer.questions, ["notes on the pantry"])                             # no expansion — one question
        self.log.unlink()
        out = doclib.lookup(self.cli, "notes on the pantry", sections=["notes", "tasks"], n=5, flt=self.flt, index=self.index, vectors=False)
        self.assertEqual([c for c in map(described, self.calls()) if c[0] == "vsearch"], [])           # the vector channel is off
        self.assertEqual([r["path"] for r in out["results"]], ["notes/a.md", "tasks/t.md"])

    def test_lookup_reads_a_document_found_by_the_words_alone_by_the_chunk_with_the_stems_of_the_question(self):
        """A long document that BM25 alone found must not be judged by its head, which seldom holds the answer: the reranker reads
        the chunk of the index where the most stems of the question stand — as for a document the vector channel found."""
        body = self.INTRO + self.ADVICE + self.TAIL
        path = "journal/2030-01-05.md"
        self.index.unlink()
        make_index(self.index, LIB_DOCS + [("journal", "2030-01-05.md", "Journal", body)], vectors={path: [0, len(self.INTRO), len(self.INTRO) + len(self.ADVICE)]})
        hit = dict(file="qmd://" + path, title="")                        # found by the word search alone: no vector hit
        self.write_answers(search={"notes": [], "tasks": [], "journal": [hit]}, vsearch={"notes": [], "tasks": [], "journal": []})
        out = doclib.lookup(self.cli, "which label printer for the ABC office", sections=["journal"], n=5, flt=self.flt, index=self.index)
        self.assertEqual(self.scorer.documents, [["Journal\n" + self.ADVICE.strip()]])   # the chunk with the stems of the question, not the head
        self.assertEqual([(r["path"], r["relevance"]) for r in out["results"]], [(path, 0.9)])

    def test_lookup_cuts_by_the_score_of_the_reranker_and_a_retired_record_takes_no_place(self):
        """The top goes out by the score of the reranker, not in the native order of the pool, and a retired record leaves
        before the cut — the next survivor takes its place."""

        class ByTitle:
            def __init__(self, scores):
                self.scores = scores

            def score(self, query, texts):
                return [self.scores.get(t.partition("\n")[0], 0.0) for t in texts]

        flt = relevance.RelevanceFilter(self.cfg, scorer=ByTitle({"A note on the pantry": 0.5, "A task": 0.9, "A vector note": 0.7, "From the removed ones": 0.95}), log=TEST_LOG)
        out = doclib.lookup(self.cli, "notes on the pantry", sections=["notes", "tasks"], n=2, flt=flt, index=self.index)
        self.assertEqual([(r["path"], r["relevance"]) for r in out["results"]], [("tasks/t.md", 0.9), ("notes/v.md", 0.7)])   # by the score; the retired 0.95 holds no place
        self.assertEqual([(r["path"], r["relevance"]) for r in out["retired"]], [("notes/removed/gone.md", 0.95)])

    def test_the_chunk_of_the_reranker_is_the_one_with_the_most_stems_of_the_question(self):
        """limgraph.docs.texts with ``stems``: a long document of a chunk section is read by the chunk where the most stems of the
        question stand — instead of the head when the vector channel found nothing, instead of the chunk of the vector hit when
        another chunk holds more of them."""
        body = self.INTRO + self.ADVICE + self.TAIL
        self.index.unlink()
        make_index(self.index, LIB_DOCS + [("journal", "2030-01-05.md", "Journal", body)], vectors={self.DIARY2: [0, len(self.INTRO), len(self.INTRO) + len(self.ADVICE)]})
        docs = {self.DIARY2: ""}
        head = "Journal\n" + body[:doclib.DOC_CHARS]
        self.assertEqual(doclib.texts(docs, self.index)[self.DIARY2], head.strip())                        # without stems — the head, as ever
        stems = ["label", "printer"]                                                                      # of «which label printer?»
        self.assertEqual((doclib.best_chunk(body, [0, len(self.INTRO), len(self.INTRO) + len(self.ADVICE)], stems), doclib.stems_met(self.ADVICE, stems)),
                         ((2, 1), 2))
        self.assertEqual(doclib.texts(docs, self.index, stems=stems), {self.DIARY2: "Journal\n" + self.ADVICE.strip()})   # found by the words alone: the chunk with the answer
        self.assertEqual(doclib.texts(docs, self.index, chunks={self.DIARY2: self.INTRO[700:900]}, stems=stems),
                         {self.DIARY2: "Journal\n" + self.ADVICE.strip()})                                # the vector hit fell into another chunk: the better chunk is taken
        self.assertEqual(doclib.texts(docs, self.index, chunks={self.DIARY2: " \n" + self.TAIL[:300] + "\n"}, stems=["tail"]),
                         {self.DIARY2: "Journal\n" + self.TAIL})                                           # the chunk of the vector search already holds the most: it stays
        self.assertEqual(doclib.texts(docs, self.index, stems=["bc"]), {self.DIARY2: head.strip()})       # a stem under 4 letters is a whole word: «bc» is not met in «ABC»
        self.assertEqual(doclib.texts(docs, self.index, stems=["abc"]), {self.DIARY2: "Journal\n" + self.ADVICE.strip()})   # …and «abc» is met in «ABC»
        self.assertEqual((doclib.stems_met("go 1.2 and go", ["go"]), doclib.stems_met("a category", ["go"]), doclib.stems_met("wiped the disk", ["wipe"])), (1, 0, 1))
        short = doclib.texts({"notes/short.md": ""}, self.index, stems=stems)                    # a short document: the head whatever the stems
        self.assertEqual(short, {"notes/short.md": doclib.texts({"notes/short.md": ""}, self.index)["notes/short.md"]})

    def test_lookup_searches_the_route_with_the_expanded_queries_and_passes_the_variants(self):
        q = "which drawing tools are installed"
        flt = relevance.RelevanceFilter(dict(self.cfg, synonyms={"drawing tools": ["Krita", "Scribus"]}), scorer=self.scorer, log=TEST_LOG)
        vsearch = dict(self.answers["vsearch"], **{"notes": self.answers["vsearch"]["notes"] + [
            {"file": "qmd://notes/m.md", "title": "The toolbox", "score": 0.45, "line": 3}]})
        self.write_answers(vsearch=vsearch)
        out = doclib.lookup(self.cli, q, sections=["notes", "system"], n=5, flt=flt, index=self.index)    # the synonyms come from the configuration
        calls = list(map(described, self.calls()))
        self.assertEqual(out["collections"], ["notes", "system"])
        self.assertEqual((out["expanded"], out["bm25"]), (q + " Krita Scribus", doclib.expression(doclib.tokens(q)) + ' OR Krita* OR Scribus*'))
        self.assertEqual([c[1] for c in calls if c[3] == 20], [out["bm25"]] * 2)                     # the BM25 expression in every collection of the route
        self.assertEqual([c for c in calls if c[0] == "vsearch"], [("vsearch", q + " Krita Scribus", ("notes", "system"), 10)])   # the vector query is the expanded question
        self.assertEqual((out["variants"], self.scorer.questions), ([q, q + " Krita Scribus"], [q, q + " Krita Scribus"]))   # the revision of relevance.py takes the variants
        self.assertEqual([(r["path"], r["relevance"]) for r in out["results"]], [("notes/m.md", 0.9)])   # 0.001 by the question, 0.9 by the expanded one: the maximum
        # the old apply without the parameter — by the signature or by a TypeError about variants: as before, by the question alone
        class Old(relevance.RelevanceFilter):
            def apply(self, query, pools, kind_of, text_of, caps):
                return super().apply(query, pools, kind_of, text_of, caps)

        class Refusing(relevance.RelevanceFilter):
            def apply(self, *args, **kwargs):
                if "variants" in kwargs:
                    raise TypeError("apply() got an unexpected keyword argument 'variants'")
                return super().apply(*args, **kwargs)

        for cls in (Old, Refusing):
            scorer = StubReranker()
            old = doclib.lookup(self.cli, q, sections=["notes", "system"], n=5, flt=cls(flt.cfg, scorer=scorer, log=TEST_LOG), index=self.index)
            self.assertEqual((old["variants"], old["status"], old["results"], scorer.questions), ([], "on", [], [q]), cls.__name__)
            self.assertEqual(old["expanded"], q + " Krita Scribus")                                      # the pool is still collected with the expansion

    def test_lookup_unavailable_services(self):
        self.index.write_bytes(b"not a database " * 100)                    # the qmd index does not read: the output goes out unfiltered
        out = doclib.lookup(self.cli, "notes on the pantry", sections=["notes", "tasks"], n=2, flt=self.flt, index=self.index)
        self.assertEqual((out["status"], out["candidates"]), ("unavailable", 5))
        self.assertEqual([r["path"] for r in out["results"]], ["notes/a.md", "notes/b.md"])   # the native cut, nothing dropped
        self.assertTrue(all(r["relevance"] is None for r in out["results"]))
        self.assertIn("filter unavailable", out["warning"])
        self.assertEqual(self.scorer.questions, [])                                                # the reranker is not asked
        self.write_answers(mode="vdead")                                                            # the vector channel failed: the word pool stays, said aloud
        out = doclib.lookup(self.cli, "notes on the pantry", sections=["notes"], n=5, flt=self.flt, index=self.index)
        self.assertEqual((out["status"], out["vector"], out["candidates"]), ("unavailable", {}, 2))  # the index is unreadable here: the filter is off, as ever
        self.assertIn("qmd vsearch returned code 3", out["vector_error"])
        self.assertIn("filter unavailable", out["warning"])                                          # the filter's own warning stays the warning
        self.write_answers(mode="ok")
        self.index.unlink()
        make_index(self.index, LIB_DOCS)
        flt = relevance.RelevanceFilter(self.cfg, scorer=StubReranker(relevance.RerankUnavailable("timeout: timed out")), log=TEST_LOG)
        out = doclib.lookup(self.cli, "notes on the pantry", sections=["notes"], n=2, flt=flt, index=self.index)
        self.assertEqual((out["status"], [r["relevance"] for r in out["results"]]), ("unavailable", [None, None]))
        self.assertIn("filter unavailable: ", out["warning"])

    def test_a_failed_vector_search_degrades_to_the_word_pool_and_says_so(self):
        """Documents left without vectors (qmd update ran, qmd embed did not) make vsearch answer code 1 with the tip of qmd. Not a
        broken channel — the word pool has answered: the output goes out by the words under the floor, the degradation is the
        warning and ``vector_error``; a search that fails for another reason is not hidden either."""
        whole = doclib.lookup(self.cli, "notes on the pantry", sections=["notes"], n=5, flt=self.flt, index=self.index)
        self.assertEqual((whole["candidates"], sorted(whole["vector"])),
                         (4, ["notes/a.md", "notes/removed/gone.md", "notes/v.md"]))   # two by the words + v and gone from the vector channel
        for mode, note in (("vpending", "vector search is off: 40 documents without vectors (qmd update must be followed by qmd embed) — word search only"),
                           ("vdead", "vector search failed: qmd vsearch returned code 3 (notes): index locked — word search only")):
            self.write_answers(mode=mode)
            out = doclib.lookup(self.cli, "notes on the pantry", sections=["notes"], n=5, flt=self.flt, index=self.index)
            self.assertEqual((out["status"], out["vector"], out["candidates"]), ("on", {}, 2), mode)    # by the words alone: a and b
            self.assertEqual(out["vector_error"], note, mode)
            self.assertEqual((out["warning"], out["note"]), (note, None), mode)
            self.assertEqual([r["path"] for r in out["results"]], ["notes/a.md"], mode)          # the floor works as ever
        self.write_answers(mode="dead")                                                               # the word search itself failed: an error, not an empty result
        with self.assertRaises(doclib.QmdUnavailable):
            doclib.lookup(self.cli, "notes on the pantry", sections=["notes"], n=5, flt=self.flt, index=self.index)

    def test_vector_failure_names_the_pending_documents_from_the_answer_or_from_the_index(self):
        err = doclib.QmdUnavailable("qmd vsearch returned code 1 (system): Tip: 38 documents need embeddings. Run 'qmd embed' to index them.")
        self.assertEqual(doclib.vector_failure(err), "vector search is off: 38 documents without vectors (qmd update must be followed by qmd embed) — word search only")
        self.index.unlink()
        make_index(self.index, LIB_DOCS)
        c = sqlite3.connect(self.index)
        c.executescript("create table content_vectors(hash text not null, seq integer not null default 0, pos integer not null default 0,"
                        " model text not null, embed_fingerprint text not null default '', total_chunks integer not null default 1,"
                        " embedded_at text not null, primary key (hash, seq));")
        c.executemany("insert into content_vectors values (?, 0, 0, 'm', '', 1, '2030-01-08')", [("h0",), ("h1",)])
        c.commit()
        c.close()
        self.assertEqual(doclib.pending_docs(self.index), 5)                                       # seven documents, two with vectors
        self.assertEqual(doclib.vector_failure(doclib.QmdUnavailable("qmd vsearch returned code 1 (system): Run 'qmd embed'"), self.index),
                         "vector search is off: 5 documents without vectors (qmd update must be followed by qmd embed) — word search only")
        self.assertEqual(doclib.vector_failure(OSError("nope")), "vector search failed: nope — word search only")

    def test_refresh_runs_update_and_at_once_embed(self):
        """The rule of the freshness of the index: after qmd update — at once qmd embed; a qmd that did not run is reported,
        not hidden, and embed is not tried behind it."""
        calls = []

        def run(cli, verb, timeout=60, cloud=None):
            calls.append(verb)
            return {"code": 0, "output": "done"} if verb == "update" else {"code": 1, "output": "embed failed"}
        with mock.patch.object(doclib, "run_qmd", run):
            out = doclib.refresh(self.cli, self.index)
        self.assertEqual((calls, out["update"]["code"], out["embed"]), (["update", "embed"], 0, {"code": 1, "output": "embed failed"}))
        self.assertEqual((out["pending_before"], out["pending_after"]), (0, 0))
        with mock.patch.object(doclib, "run_qmd", lambda cli, verb, timeout=60, cloud=None: {"code": None, "output": "qmd update failed: gone"}):
            self.assertEqual(doclib.refresh(self.cli, self.index)["embed"], None)

    def test_the_sections_of_the_configuration_and_a_collection_the_index_does_not_hold(self):
        """The key ``sections`` of relevance.json replaces the layout for the lookup; a section of the route whose collection the
        index does not hold is skipped, not taken for a failure of qmd; an explicit collection is searched as it is."""
        flt = relevance.RelevanceFilter(dict(self.cfg, sections={"notes": ["tasks"], "system": ["wiki"]}), scorer=self.scorer, log=TEST_LOG)
        out = doclib.lookup(self.cli, "notes on the pantry", sections=["notes", "system"], n=5, flt=flt, index=self.index)
        self.assertEqual((out["collections"], [r["path"] for r in out["results"]]), (["tasks"], ["tasks/t.md"]))
        self.assertEqual({c[2] for c in map(described, self.calls())}, {("tasks",)})             # «wiki» is not in the index: not asked
        self.log.unlink()
        out = doclib.lookup(self.cli, "notes on the pantry", sections=["system"], n=5, flt=flt, index=self.index)
        self.assertEqual((out["results"], self.calls()), ([], []))
        self.assertIn("holds no collection of the route (wiki)", out["warning"])                 # said, not an empty «nothing found»
        doclib.lookup(self.cli, "notes on the pantry", collections=("wiki",), n=5, flt=flt, index=self.index)
        self.assertEqual({c[2] for c in map(described, self.calls())}, {("wiki",)})
        with self.assertRaises(ValueError):
            doclib.lookup(self.cli, "notes on the pantry", sections=["research"], n=5, flt=flt, index=self.index)

    def test_the_gate_of_the_lookup(self):
        """A text that is not a question to the memory asks nothing; ``gate: false`` of relevance.json turns the rule off."""
        out = doclib.lookup(self.cli, "thanks, great", sections=["notes"], flt=self.flt, index=self.index)
        self.assertEqual((out["gate"], out["results"], self.calls()), ("thanks", [], []))
        self.assertIn("not a question to the memory (thanks)", out["note"])
        off = relevance.RelevanceFilter(dict(self.cfg, gate=False), scorer=self.scorer, log=TEST_LOG)
        self.assertNotIn("gate", doclib.lookup(self.cli, "thanks, great", sections=["notes"], flt=off, index=self.index))
        self.assertTrue(self.calls())


# ---- the chunked index: hits are originals, the reranker reads the best piece, the head is the first piece ----

CHUNK_DOCS = [
    ("system", "README.03.md", "The memory stack",
     "---\nsource: \"system/README.md\"\nchunk: 3\nsection: \"Stack › qmd\"\n---\n# The memory stack\n\n### qmd\n"
     "The reranker reads this piece on the disposer and finds the answer.\n"),
    ("system", "README.01.md", "The memory stack",
     "---\nsource: \"system/README.md\"\nchunk: 1\n---\n# The memory stack\n\n"
     "The opening of the README: the memory stack and the pantry. Status: active\n"),
    ("system", "README.02.md", "The memory stack",
     "---\nsource: \"system/README.md\"\nchunk: 2\nsection: \"Stack\"\n---\n# The memory stack\n\n### Stack\n"
     "The second piece on Docker and redis: the pantry and the stack.\n"),
    ("system", "OLD.01.md", "An old document",
     "---\nsource: \"system/OLD.md\"\nchunk: 1\n---\n# An old document\n\nStatus: no longer valid\n"
     "The first body of the old document.\n"),
    ("system", "OLD.02.md", "An old document",
     "---\nsource: \"system/OLD.md\"\nchunk: 2\nsection: \"Outcome\"\n---\n# An old document\n\n### Outcome\n"
     "The disposer in an old document.\n"),
    ("notes", "a.md", "A note on the disposer", "Notes on the disposer lie in the archive"),
    ("notes", "b.01.md", "A note-piece", "A note on the disposer in the archive: named like a piece, but the collection is not cut"),
]
CHUNK_README_HEAD = "The memory stack\nThe opening of the README: the memory stack and the pantry. Status: active"
CHUNK_README_03 = "The memory stack — Stack › qmd\n### qmd\nThe reranker reads this piece on the disposer and finds the answer."
CHUNK_README_02 = "The memory stack — Stack\n### Stack\nThe second piece on Docker and redis: the pantry and the stack."
CHUNK_OLD_HEAD = "An old document\nStatus: no longer valid\nThe first body of the old document."
CHUNK_OLD_02 = "An old document — Outcome\n### Outcome\nThe disposer in an old document."


class ChunkedIndex(unittest.TestCase):
    """The chunked index of a switched collection: the qmd config points the collection to the
    root of the pieces, the manifest of the root names it, the index holds the pieces alone (system/README.01.md…). Every
    hit is the ORIGINAL again; the head is the body of the first piece (the status is read from it); the reranker reads
    the piece of the vector hit, else the piece with the most stems, else the first; lookup reports the piece and its
    section; without the manifest of the root everything is what it was before the pieces."""

    def setUp(self):
        enter(self, no_key())
        tmp = Path(tempfile.mkdtemp(prefix="lim-docs-chunks-"))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        self.tmp = tmp
        self.chunks_root = tmp / "chunks"
        (self.chunks_root / "system").mkdir(parents=True)
        manifest = {"version": 1, "root": str(self.chunks_root),
                    "collections": {"system": {"origin": str(tmp / "orig" / "system"), "pattern": ["*.md"], "ignore": []}}}
        (self.chunks_root / "chunks.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
        cfg_dir = tmp / "config" / "qmd"
        cfg_dir.mkdir(parents=True)
        self.config = cfg_dir / "index.yml"
        self.config.write_text("collections:\n"
                               "  system:\n"
                               "    path: " + str(self.chunks_root / "system") + "\n"
                               "    pattern: \"*.md\"\n"
                               "  notes:\n"
                               "    path: /nowhere/notes\n"
                               "    pattern: \"**/*.md\"\n", encoding="utf-8")
        env = mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": str(tmp / "config"), "LIM_CHUNKS_ROOT": str(self.chunks_root),
                                           "STUB_LOG": str(tmp / "calls.log"), "STUB_ANSWERS": str(tmp / "answers.json")})
        env.start()
        self.addCleanup(env.stop)
        self.chunks = chunked
        self.index = tmp / "index.sqlite"
        make_index(self.index, CHUNK_DOCS)
        stub = tmp / "qmd"
        stub.write_text(QMD_STUB, encoding="utf-8")
        self.cli = [sys.executable, str(stub)]
        self.log, self.answers_path = tmp / "calls.log", tmp / "answers.json"
        hit = lambda coll, p, title, **extra: dict({"file": "qmd://%s/%s" % (coll, p), "title": title}, **extra)  # noqa: E731
        self.answers = {"search": {}, "vsearch": {}}
        self.readme_vector = hit("system", "README.03.md", "The memory stack", score=0.62, line=31,
                                 snippet="@@ -31,2 @@ (30 before)\nThe reranker reads this piece on the disposer and finds the answer.")
        self.old_vector = hit("system", "OLD.02.md", "An old document", score=0.55, line=1,
                              snippet="@@ -1,2 @@\nThe disposer in an old document.")
        self.write_answers()
        self.cfg = relevance.load_config(tmp / "no-relevance.json")
        self.cfg["endpoint"] = "http://127.0.0.1:9/v1/rerank"
        self.scorer = StubReranker()
        self.flt = relevance.RelevanceFilter(self.cfg, scorer=self.scorer, log=TEST_LOG)

    def write_answers(self, **extra) -> None:
        self.answers.update(extra)
        self.answers_path.write_text(json.dumps(self.answers, ensure_ascii=False), encoding="utf-8")

    def calls(self) -> list:
        return [json.loads(line) for line in self.log.read_text(encoding="utf-8").splitlines()] if self.log.exists() else []

    def test_candidates_map_the_pieces_to_the_original_and_collapse_them(self):
        """A BM25 hit in system/README.03.md is the original system/README.md; its pieces collapse into one path; a name
        that looks like a piece in a collection the manifest does not name stays what it is."""
        self.write_answers(search={"system": [{"file": "qmd://system/README.03.md", "title": "The memory stack"},
                                              {"file": "qmd://system/README.01.md", "title": "The memory stack"},
                                              {"file": "qmd://system/OLD.02.md", "title": "An old document"}],
                                   "notes": [{"file": "qmd://notes/a.md", "title": "A note on the disposer"},
                                                     {"file": "qmd://notes/b.01.md", "title": "A note-piece"}]})
        docs = doclib.candidates(self.cli, "disposer", ("system", "notes"))
        self.assertEqual(docs, {"system/README.md": "The memory stack", "system/OLD.md": "An old document",
                                "notes/a.md": "A note on the disposer", "notes/b.01.md": "A note-piece"})
        self.assertNotIn("system/README.03.md", docs)
        self.assertNotIn("system/README.01.md", docs)                            # the second piece of the same original is gone

    def test_vcandidates_map_the_pieces_to_the_original_best_first(self):
        self.write_answers(vsearch={"system": [self.readme_vector,
                                               {"file": "qmd://system/README.01.md", "title": "The memory stack", "score": 0.4,
                                                "line": 1, "snippet": "@@ -1,2 @@\nThe opening of the README: the memory stack and the pantry."},
                                               self.old_vector]})
        vec = doclib.vcandidates(self.cli, "disposer", ("system",))
        self.assertEqual(list(vec), ["system/README.md", "system/OLD.md"])       # one path per original, the best piece first
        self.assertEqual((vec["system/README.md"]["score"], vec["system/README.md"]["chunk"]),
                         (0.62, "The reranker reads this piece on the disposer and finds the answer."))
        self.assertEqual((vec["system/OLD.md"]["score"], vec["system/OLD.md"]["title"]), (0.55, "An old document"))

    def test_texts_reads_the_pieces_the_head_is_the_first_one_the_reranker_the_best_one(self):
        docs = {"system/README.md": "The memory stack", "system/OLD.md": "An old document"}
        heads = doclib.texts(docs, self.index)
        self.assertEqual(heads, {"system/README.md": CHUNK_README_HEAD, "system/OLD.md": CHUNK_OLD_HEAD})   # H1 + the body of piece 01
        self.assertEqual(relevance.doc_status(heads["system/OLD.md"], "system/OLD.md"), relevance.STATUS_RETIRED)   # the status is read from the head
        self.assertIsNone(relevance.doc_status(heads["system/README.md"], "system/README.md"))
        picked: dict = {}
        scored = doclib.texts({"system/README.md": ""}, self.index, picked=picked)
        self.assertEqual(scored, {"system/README.md": CHUNK_README_HEAD})        # without a chunk and without stems — the first piece
        self.assertEqual(picked, {"system/README.md": {"chunk": "system/README.01.md", "section": ""}})
        picked.clear()
        by_vector = doclib.texts({"system/README.md": ""}, self.index,
                                 chunks={"system/README.md": "@@ -31,2 @@ (30 before)\nThe reranker reads this piece on the disposer and finds the answer."},
                                 picked=picked)
        self.assertEqual(by_vector, {"system/README.md": CHUNK_README_03})       # the piece of the vector hit
        self.assertEqual(picked, {"system/README.md": {"chunk": "system/README.03.md", "section": "Stack › qmd"}})
        picked.clear()
        by_stems = doclib.texts({"system/README.md": ""}, self.index, stems=["docker", "redis"], picked=picked)
        self.assertEqual(by_stems, {"system/README.md": CHUNK_README_02})        # the piece with the most stems of the question
        self.assertEqual(picked, {"system/README.md": {"chunk": "system/README.02.md", "section": "Stack"}})
        stale = doclib.texts({"system/README.md": ""}, self.index, chunks={"system/README.md": "a window of an old version that is gone"},
                             stems=["docker", "redis"])
        self.assertEqual(stale, {"system/README.md": CHUNK_README_02})            # the window is not in any piece: the stems decide
        self.assertEqual(doclib.texts({"system/README.md": ""}, self.index, chunks={"system/README.md": "a window of an old version"}),
                         {"system/README.md": CHUNK_README_HEAD})                 # neither the window nor the stems: the first piece

    def test_the_piece_of_the_vector_hit_yields_to_the_piece_with_more_stems_of_the_question(self):
        """The vector hit may name one piece of a document while the answer lies in another piece holding the stems of the
        question: the piece of the vector hit is kept only while no other piece holds MORE stems of the question (the rule of
        the documents without pieces)."""
        hit = {"system/README.md": "@@ -31,2 @@ (30 before)\nThe reranker reads this piece on the disposer and finds the answer."}
        picked: dict = {}
        both = doclib.texts({"system/README.md": ""}, self.index, chunks=hit, stems=["docker", "redis"], picked=picked)
        self.assertEqual(both, {"system/README.md": CHUNK_README_02})            # the stems are in piece 02: it wins over the vector hit
        self.assertEqual(picked, {"system/README.md": {"chunk": "system/README.02.md", "section": "Stack"}})
        picked.clear()
        same = doclib.texts({"system/README.md": ""}, self.index, chunks=hit, stems=["disposer"], picked=picked)
        self.assertEqual(same, {"system/README.md": CHUNK_README_03})            # the stems are in the piece of the hit itself: it stays
        self.assertEqual(picked, {"system/README.md": {"chunk": "system/README.03.md", "section": "Stack › qmd"}})

    def test_lookup_returns_the_original_with_the_piece_and_the_section(self):
        """The lookup of a chunked collection: the path is the original, the records carry chunk and section; the status is
        read from the head (piece 01) while the reranker reads the piece of the vector hit; a collection not chunked keeps
        the record it had."""
        self.write_answers(search={"system": [{"file": "qmd://system/README.01.md", "title": "The memory stack"}],
                                   "notes": [{"file": "qmd://notes/a.md", "title": "A note on the disposer"}]},
                           vsearch={"system": [self.readme_vector, self.old_vector]})
        out = doclib.lookup(self.cli, "disposer", sections=["system", "notes"], n=5, flt=self.flt, index=self.index)
        results = {r["path"]: r for r in out["results"]}
        self.assertEqual(set(results), {"system/README.md", "notes/a.md"})
        self.assertEqual(results["system/README.md"],
                         {"path": "system/README.md", "collection": "system", "title": "The memory stack", "relevance": 0.9,
                          "chunk": "system/README.03.md", "section": "Stack › qmd"})
        self.assertEqual(results["notes/a.md"],
                         {"path": "notes/a.md", "collection": "notes", "title": "A note on the disposer", "relevance": 0.9})
        self.assertNotIn("chunk", results["notes/a.md"])                 # the shape of a collection not chunked is what it was
        self.assertEqual(out["retired"], [{"path": "system/OLD.md", "collection": "system", "title": "An old document", "relevance": 0.9,
                                           "chunk": "system/OLD.02.md", "section": "Outcome"}])
        self.assertEqual(out["vector"], {"system/README.md": 0.62, "system/OLD.md": 0.55})
        seen = {t.partition("\n")[0]: t for t in self.scorer.documents[0]}
        self.assertEqual(seen["The memory stack — Stack › qmd"], CHUNK_README_03)     # what the reranker read
        self.assertEqual(seen["An old document — Outcome"], CHUNK_OLD_02)
        self.assertEqual(seen["A note on the disposer"], "A note on the disposer\nNotes on the disposer lie in the archive")   # the collection not chunked is read by its head

    def test_without_the_manifest_the_index_is_not_chunked_and_the_output_is_the_old_one(self):
        empty = self.tmp / "no-config"
        empty.mkdir()
        with mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": str(empty)}):      # no qmd config — no manifest, no pieces
            self.write_answers(search={"system": [{"file": "qmd://system/README.03.md", "title": "The memory stack"}]},
                               vsearch={"system": [self.readme_vector]})
            docs = doclib.candidates(self.cli, "disposer", ("system",))
            self.assertEqual(docs, {"system/README.03.md": "The memory stack"})       # the piece path stands as the hit printed it
            vec = doclib.vcandidates(self.cli, "disposer", ("system",))
            self.assertEqual(list(vec), ["system/README.03.md"])
            text = doclib.texts({"system/README.03.md": ""}, self.index)["system/README.03.md"]
            self.assertTrue(text.startswith("The memory stack\n---\nsource: "))         # the head of the file as it stands in the index, as ever
            out = doclib.lookup(self.cli, "disposer", sections=["system"], n=5, flt=self.flt, index=self.index)
            self.assertEqual([r["path"] for r in out["results"]], ["system/README.03.md"])
            self.assertEqual(set(out["results"][0]), {"path", "collection", "title", "relevance"})   # no chunk, no section

    def test_vcandidates_ask_for_pieces_and_cut_them_to_k_documents(self):
        """A chunked route is asked for ``k * VECTOR_PIECES`` hits — vsearch answers with pieces, several of one document —
        and the result is cut to ``k`` originals again, the best piece of each first; a route without a chunked collection is
        asked for ``k`` hits."""
        many = [{"file": "qmd://system/README.%02d.md" % i, "title": "The memory stack", "score": round(0.9 - i / 100, 3), "line": 1,
                 "snippet": "@@ -%d,2 @@\na piece of number %d" % (i, i)} for i in range(1, doclib.VECTOR_PIECES * 2 + 1)]
        self.write_answers(vsearch={"system": [many[0], self.old_vector] + many[1:]})
        vec = doclib.vcandidates(self.cli, "disposer", ("system",), 2)
        self.assertEqual(list(vec), ["system/README.md", "system/OLD.md"])            # k = 2 documents, not 2 pieces
        self.assertEqual((vec["system/README.md"]["score"], vec["system/README.md"]["chunk"]), (0.89, "a piece of number 1"))   # the best piece: score and window kept
        calls = [c for c in map(described, self.calls()) if c[0] == "vsearch"]
        self.assertEqual(calls[-1][2:], (("system",), 2 * doclib.VECTOR_PIECES))
        self.write_answers(vsearch={"system": many})                                   # the pieces of ONE original fill the window
        self.assertEqual(list(doclib.vcandidates(self.cli, "disposer", ("system",), 2)), ["system/README.md"])   # fewer documents then, never a piece as a path
        self.write_answers(vsearch={"notes": [{"file": "qmd://notes/a.md", "title": "A note on the disposer", "score": 0.5}]})
        vec = doclib.vcandidates(self.cli, "disposer", ("notes",))
        self.assertEqual(list(vec), ["notes/a.md"])
        calls = [c for c in map(described, self.calls()) if c[0] == "vsearch"]
        self.assertEqual(calls[-1][2:], (("notes",), doclib.VECTOR_K))              # not chunked: as before, piece for piece

    def test_a_doubled_directory_folds_onto_its_original(self):
        """A document of a directory nested in a directory of the same name — a copy left by a careless move, ``clips/clips/`` —
        is the document outside it when the index holds that one: in the word pool, in the vector pool and in the output of the
        lookup; without the twin in the index the path stays what it was."""
        piece = lambda source, n, body: '---\nsource: "%s"\nchunk: %d\n---\n# 2030-02-11\n\n%s\n' % (source, n, body)  # noqa: E731
        rows = [("owner", "clips/daily/2030-02-11.01.md", "2030-02-11", piece("owner/clips/daily/2030-02-11.md", 1, "Morning: the first run of the day.")),
                ("owner", "clips/daily/2030-02-11.03.md", "2030-02-11", piece("owner/clips/daily/2030-02-11.md", 3, "Total: 5 tickets of the day — two are open.")),
                ("owner", "clips/clips/daily/2030-02-11.03.md", "2030-02-11",
                 piece("owner/clips/clips/daily/2030-02-11.md", 3, "Total: 5 tickets of the day — two are open.")),
                ("owner", "clips/clips/lonely/2030-02-14.01.md", "2030-02-14",
                 piece("owner/clips/clips/lonely/2030-02-14.md", 1, "A lonely note without a twin in the source."))]
        manifest = json.loads((self.chunks_root / "chunks.json").read_text(encoding="utf-8"))
        manifest["collections"]["owner"] = {"origin": str(self.tmp / "vault"), "pattern": ["**/*.md"], "ignore": []}
        (self.chunks_root / "chunks.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
        self.config.write_text(self.config.read_text(encoding="utf-8") + "  owner:\n    path: " + str(self.chunks_root / "owner") + "\n    pattern: \"**/*.md\"\n",
                               encoding="utf-8")
        doclib._CHUNK_STATE.clear()
        doclib._CHUNK_ROOTS.clear()
        idx = self.tmp / "index2.sqlite"
        make_index(idx, CHUNK_DOCS + rows)
        hit = lambda p, **extra: dict({"file": "qmd://owner/" + p, "title": "2030-02-11"}, **extra)  # noqa: E731
        self.write_answers(search={"owner": [hit("clips/clips/daily/2030-02-11.01.md"), hit("clips/daily/2030-02-11.03.md"),
                                             hit("clips/clips/lonely/2030-02-14.01.md")]},
                           vsearch={"owner": [hit("clips/clips/daily/2030-02-11.03.md", score=0.7, line=1,
                                                  snippet="@@ -1,2 @@\nTotal: 5 tickets of the day — two are open.")]})
        self.assertIn("owner", doclib.chunk_state()[0])
        docs = doclib.candidates(self.cli, "tickets", ("owner",), index=idx)
        self.assertEqual(list(docs), ["owner/clips/daily/2030-02-11.md", "owner/clips/clips/lonely/2030-02-14.md"])
        vec = doclib.vcandidates(self.cli, "tickets", ("owner",), index=idx)
        self.assertEqual(list(vec), ["owner/clips/daily/2030-02-11.md"])             # the copy of the vector hit folds too
        self.assertEqual(vec["owner/clips/daily/2030-02-11.md"]["score"], 0.7)
        self.assertEqual(doclib._doubled("a/b/b/c.md"), "a/b/c.md")
        self.assertIsNone(doclib._doubled("a/b/c.md"))
        self.assertEqual(doclib._original("owner/nowhere/nowhere/x.md", "owner", idx), "owner/nowhere/nowhere/x.md")   # no twin in the index: as it was
        out = doclib.lookup(self.cli, "total tickets", collections=("owner",), n=5, flt=self.flt, index=idx)
        self.assertEqual([r["path"] for r in out["results"]], ["owner/clips/daily/2030-02-11.md"])
        self.assertEqual(out["results"][0]["chunk"], "owner/clips/daily/2030-02-11.03.md")   # the piece is read from the original
        self.assertEqual(out["vector"], {"owner/clips/daily/2030-02-11.md": 0.7})
        self.assertTrue(all("clips/clips/daily" not in t for t in self.scorer.documents[0]))

    def test_the_root_of_the_state_is_the_root_under_the_collections_own_path(self):
        chunked, root = doclib.chunk_state(self.config)
        self.assertEqual((chunked, root), (frozenset({"system"}), str(self.chunks_root)))
        self.assertEqual(doclib.collection_root("system", self.config), str(self.chunks_root))
        self.assertIsNone(doclib.collection_root("notes", self.config))            # not switched: no root of its own

    def test_refresh_generates_the_pieces_before_update_and_reports_a_failure(self):
        """The refresh of the index runs the generator of the pieces before qmd update (the rule of the freshness);
        a failure of the generator is a value under ``chunks``, never an exception — the update and the embed still run."""
        order = []

        def generate(*args, **kwargs):
            order.append("generate_all")
            return {"system": {"collection": "system", "documents": 1, "chunks": 2}}

        def run(cli, verb, timeout=60, cloud=None):
            order.append(verb)
            return {"code": 0, "output": "done"}

        with mock.patch.object(self.chunks, "generate_all", generate), mock.patch.object(doclib, "run_qmd", run):
            out = doclib.refresh(self.cli, self.index)
        self.assertEqual(order, ["generate_all", "update", "embed"])
        self.assertEqual(out["chunks"], {"system": {"collection": "system", "documents": 1, "chunks": 2}})
        order.clear()

        def boom(*args, **kwargs):
            raise RuntimeError("the lock is taken")

        with mock.patch.object(self.chunks, "generate_all", boom), mock.patch.object(doclib, "run_qmd", run):
            out = doclib.refresh(self.cli, self.index)
        self.assertEqual(order, ["update", "embed"])                             # the index still refreshes what it has
        self.assertEqual(out["chunks"], {"error": "RuntimeError: the lock is taken"})
        self.assertEqual((out["update"]["code"], out["embed"]["code"]), (0, 0))


class ChunkRoots(unittest.TestCase):
    """The edge of two roots of the pieces: a collection is chunked only through the manifest under ITS OWN
    path, never through a manifest of another root; the state carries one root only when every chunked collection shares
    it, and ``collection_root`` answers each one's own. A switched collection without a manifest of its own root is not
    chunked — a warning is logged, a foreign root is not put in its place."""

    def setUp(self):
        enter(self, no_key())
        tmp = Path(tempfile.mkdtemp(prefix="lim-docs-roots-"))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        self.tmp = tmp
        self.roots = {"one": tmp / "pieces-one", "two": tmp / "pieces-two"}
        cfg_dir = tmp / "config" / "qmd"
        cfg_dir.mkdir(parents=True)
        self.config = cfg_dir / "index.yml"
        env = mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": str(tmp / "config"), "LIM_CHUNKS_ROOT": str(tmp / "pieces")})
        env.start()
        self.addCleanup(env.stop)
        self.addCleanup(doclib._CHUNK_STATE.clear)
        self.addCleanup(doclib._CHUNK_ROOTS.clear)
        doclib._CHUNK_STATE.clear()
        doclib._CHUNK_ROOTS.clear()
        self.chunks = chunked

    def manifest(self, root: str, collections: dict) -> None:
        d = self.roots[root]
        d.mkdir(parents=True, exist_ok=True)
        (d / "chunks.json").write_text(json.dumps({"version": 1, "root": str(d), "collections": collections}, ensure_ascii=False), encoding="utf-8")

    def write_config(self, switched: dict) -> None:
        text = "collections:\n"
        for name, root in switched.items():
            text += "  %s:\n    path: %s\n    pattern: \"**/*.md\"\n" % (name, self.roots[root] / name if root else "/nowhere/" + name)
        self.config.write_text(text, encoding="utf-8")

    def test_one_root_is_the_root_of_every_chunked_collection(self):
        self.manifest("one", {"system": {"origin": "/vault/system", "pattern": ["*.md"]}, "tasks": {"origin": "/vault/tasks", "pattern": ["**/*.md"]}})
        self.write_config({"system": "one", "tasks": "one", "journal": None})
        self.assertEqual(doclib.chunk_state(self.config), (frozenset({"system", "tasks"}), str(self.roots["one"])))
        self.assertEqual(doclib.collection_root("system", self.config), str(self.roots["one"]))
        self.assertIsNone(doclib.collection_root("journal", self.config))

    def test_an_ordinary_directory_of_the_same_name_is_not_a_warning(self):
        """``notes`` in ``…/notes`` is an ordinary collection: not chunked and nothing to warn about. The same path with the hook of
        the generator is a switched collection that lost its manifest: that is said."""
        for hook, warned in (("", 0), ("    update: python3 /plugins/lim-graph/limgraph/chunks.py generate notes\n", 1)):
            with self.subTest(hook=hook), self.assertLogs("lim-graph", "WARNING") as logged:
                self.config.write_text("collections:\n  notes:\n    path: /vault/notes\n    pattern: \"**/*.md\"\n" + hook, encoding="utf-8")
                self.assertEqual(doclib.chunk_state(self.config), (frozenset(), None))
                doclib.LOG.warning("the end of the log")                                    # assertLogs wants at least one line
                self.assertEqual(sum("does not name it" in line for line in logged.output), warned, logged.output)

    def test_two_roots_no_common_one_and_each_collection_its_own(self):
        self.manifest("one", {"system": {"origin": "/vault/system", "pattern": ["*.md"]}})
        self.manifest("two", {"tasks": {"origin": "/vault/tasks", "pattern": ["**/*.md"]}})
        self.write_config({"system": "one", "tasks": "two"})
        with self.assertLogs("lim-graph", "WARNING") as logged:
            chunked, root = doclib.chunk_state(self.config)
        self.assertEqual(chunked, frozenset({"system", "tasks"}))
        self.assertIsNone(root)                                                           # not the first one found
        self.assertTrue(any("different roots" in m for m in logged.output), logged.output)
        self.assertEqual(doclib.collection_root("system", self.config), str(self.roots["one"]))
        self.assertEqual(doclib.collection_root("tasks", self.config), str(self.roots["two"]))
        self.assertIsNone(doclib.collection_root("notes", self.config))

    def test_a_switched_collection_without_a_manifest_of_its_own_root_is_not_chunked(self):
        """``tasks`` points at the second root, whose manifest does not name it; the manifest of the first root does — the
        collection is not read as chunked through that foreign manifest."""
        self.manifest("one", {"system": {"origin": "/vault/system", "pattern": ["*.md"]}, "tasks": {"origin": "/vault/tasks", "pattern": ["**/*.md"]}})
        self.manifest("two", {"research": {"origin": "/vault/research", "pattern": ["**/*.md"]}})
        self.write_config({"system": "one", "tasks": "two", "research": "two"})
        with self.assertLogs("lim-graph", "WARNING") as logged:
            chunked, root = doclib.chunk_state(self.config)
        self.assertEqual(chunked, frozenset({"system", "research"}))
        self.assertIsNone(root)                                                          # two roots of the chunked ones: no common root
        self.assertNotIn("tasks", chunked)
        self.assertIsNone(doclib.collection_root("tasks", self.config))                  # never the foreign root
        self.assertTrue(any("«tasks»" in m and "another root is not substituted" in m for m in logged.output), logged.output)
        # the same config, but the second root names tasks too (the state is cached by the config: read anew): three chunked collections, still no common root
        self.manifest("two", {"tasks": {"origin": "/vault/tasks", "pattern": ["**/*.md"]}, "research": {"origin": "/vault/research", "pattern": ["**/*.md"]}})
        doclib._CHUNK_STATE.clear()
        doclib._CHUNK_ROOTS.clear()
        with self.assertLogs("lim-graph", "WARNING"):
            chunked, root = doclib.chunk_state(self.config)
        self.assertEqual(chunked, frozenset({"system", "tasks", "research"}))
        self.assertEqual(doclib.collection_root("tasks", self.config), str(self.roots["two"]))

    def test_the_graph_shows_each_collection_its_own_originals(self):
        """Two roots: the graph (``core.Service._doc_root``) names the originals of each collection through the manifest of its
        own root, never the path of the pieces in the config."""
        self.manifest("one", {"system": {"origin": "/vault/system", "pattern": ["*.md"]}})
        self.manifest("two", {"tasks": {"origin": "/vault/tasks", "pattern": ["**/*.md"]}})
        self.write_config({"system": "one", "tasks": "two", "journal": None})
        home = self.tmp / "home"                                   # the graph of the service is a temporary one: the live graph.db is never opened
        svc = doclib._core().Service(settings={}, paths={"hermes_home": home, "graph_db": home / "lim-graph" / "graph.db",
                                                         "facts_db": home / "memory_store.db", "state_db": home / "state.db",
                                                         "qmd_index": home / "cache" / "qmd" / "index.sqlite", "qmd_config": self.config})
        self.assertEqual(svc.p["qmd_config"], self.config)
        self.assertEqual((svc._doc_root("system"), svc._doc_root("tasks")), ("/vault/system", "/vault/tasks"))
        self.assertEqual(svc._doc_root("journal"), "/nowhere/journal")                    # not chunked: the path from the config
        self.assertEqual(svc._doc_root("notes"), "")                              # unknown collection


# the tests of the modules must not touch the live root of the pieces: the default root of the generator is a fresh
# temporary directory for the whole run (the plugin's own default_root reads LIM_CHUNKS_ROOT first)
os.environ.setdefault("LIM_CHUNKS_ROOT", tempfile.mkdtemp(prefix="lim-docs-chunks-root-"))
# …nor the live stores: without a home of its own the plugin reads and writes the live ones (HERMES_HOME → graph.db,
# memory_store.db, relevance.json; XDG_CONFIG_HOME → index.yml of qmd; XDG_CACHE_HOME → its index). The home, the config and
# the cache of the whole run are temporary directories, whatever the shell exports; a test that needs a home of its own sets
# it in its setUp.
_SANDBOX = tempfile.mkdtemp(prefix="lim-docs-home-")
os.environ.update({"HERMES_HOME": _SANDBOX, "XDG_CONFIG_HOME": _SANDBOX + "/config", "XDG_CACHE_HOME": _SANDBOX + "/cache"})


if __name__ == "__main__":
    unittest.main(verbosity=1)
