"""Tests of limgraph/core.py: the route of the question by its type (ROUTES, route_of), the stemming, the route in
Service._seeds with the vector channel behind vector_k and vector_routes, the section weights and the diversification in
Service.recall, the floor qmd_short for the documents of notes under a short question, the gate, the vectors of the facts under
an optional cloud pair and an optional local one, the quotas of the pool, determinism, the keys of the settings in DEFAULTS and
in the plugin's _service. Standard library only. Stand-ins instead of qmd, the embedders and the reranker: a synthetic facts
store, a stub qmd CLI, local HTTP stubs, a scorer by the label; the real home is neither read nor written.

Run: cd tests && python3 -m unittest test_core
"""
from __future__ import annotations

import hashlib
import http.server
import importlib.util
import io
import json
import logging
import math
import os
import re
import sqlite3
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from collections import defaultdict
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
PLUGIN = HERE.parent
sys.path.insert(0, str(PLUGIN))
from limgraph import __main__ as cli_main, core, docs as doclib, relevance  # noqa: E402

LOCAL_MODEL = "embeddinggemma"                                    # the model name of the local stub: any name would do
LOG = logging.getLogger("lim-graph.test.core")
CFG = relevance.load_config(HERE / "no-such-relevance.json")     # the defaults: the file does not exist
KEY = "OPENROUTER_API_KEY"                                        # the name of the key of the cloud pair (core.DEFAULTS["api_key_env"])
_KEY_PATCHES: list = []


def setUpModule() -> None:
    """The key of the cloud in the tests is the environment alone: limgraph.secrets would read the environment file of Hermes —
    the real key — and a test must never reach the cloud. A test sets the key, and the consent LIM_GRAPH_CLOUD, through
    os.environ (mock.patch.dict); the check of the consent itself is never replaced."""
    patcher = mock.patch.object(relevance.secrets, "_ENV", {})      # the environment file is never read either
    patcher.start()
    _KEY_PATCHES.append(patcher)


def tearDownModule() -> None:
    for patcher in reversed(_KEY_PATCHES):
        patcher.stop()
    _KEY_PATCHES.clear()

def enter(test, manager):
    """Enter a context manager for the time of a test (unittest has enterContext only since Python 3.11)."""
    value = manager.__enter__()
    test.addCleanup(manager.__exit__, None, None, None)
    return value


def load_plugin():
    """The package of the plugin under a name of its own: the directory of a checkout may have any name."""
    spec = importlib.util.spec_from_file_location("lim_graph_plugin_of_test_core", PLUGIN / "__init__.py", submodule_search_locations=[str(PLUGIN)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


F = "facts"
# the entities the questions below can meet, as a facts store keeps them: {id: (name, aliases…)}
ALIASES = {8: ("Calendar", "agenda"), 10: ("qmd",), 13: ("Docker", "container"), 14: ("redis", "cache"), 27: ("Staging",)}
# A built-in mini-set of the classifier: {id: (the question, its type)} — one or two questions per rule of the table.
MINI = {
    "t1": ("when exactly did I say that the meeting moves?", "time"),
    "t2": ("what day did the printer move to the hall?", "time"),
    "t3": ("since when is the linter in the stack?", "time"),                       # time and «how it works» are met: the first of the table wins
    "d1": ("what did I decide about the release?", "decision"),
    "d2": ("should the migration be postponed?", "decision"),                            # «postponed» is a form of «postpone»
    "p1": ("what to look for in a desk lamp?", "preference"),                       # a phrase: its words in this order, not side by side
    "p2": ("which editor do I prefer?", "preference"),
    "doc1": ("what does the manual of qmd say?", "documentation"),                       # the only type that searches sources
    "r1": ("how many sources were in the report on heat pumps?", "research"),
    "s1": ("where is the naming scheme described?", "how it works"),
    "e1": ("how do I enable the spell checker?", "environment"),
    "e2": ("which linters run in your editor?", "environment"),
    "f1": ("what do you know about the container?", "fact"),                             # the type asks for an entity of the store
    "f2": ("can I run the tests in docker?", "fact"),
    "u1": ("what is my locker number?", "unclear"),                                          # no entity in the question: not a fact for the table
    "u2": ("the colour of the sky", "unclear"),
}
ROUTE_NOW = {
    "time": ("notes", "journal", "tasks", "system", F), "decision": ("notes", "tasks", F, "journal"), "preference": ("notes", F, "library"),
    "documentation": ("sources", "research", "system"), "research": ("research", "notes", "tasks", "journal"),
    "how it works": ("system", "notes", "research", "tasks"), "environment": ("system", "notes", "tasks", "journal", F),
    "fact": (F, "notes", "library", "owner"), "unclear": ("notes", F, "system", "tasks", "journal", "research", "owner"),
}


def node(kind, label=None, **extra):
    return {"kind": kind, "label": label or "record", **extra}


def doc(nid: str, label: str) -> dict:
    """A document node of the graph: doc:<collection>/<path>."""
    coll, _, path = nid[4:].partition("/")
    return node("doc", label, collection=coll, path=path)


class Scorer:
    """A stand-in reranker: a score by document text (the labels are the node ids), or an error."""

    def __init__(self, scores):
        self.scores, self.calls = scores, []

    def score(self, query, texts):
        self.calls.append((query, list(texts)))
        if isinstance(self.scores, Exception):
            raise self.scores
        return [self.scores[t] for t in texts]


def service(nodes, seeds, rank, scores, settings=None) -> core.Service:
    """A Service without any store: the graph, the seeds and the PageRank are given directly; the reranker is a stand-in.
    Without seeds an entity is seeded: a recall with no seeds at all answers «nothing found» before the graph."""
    if not seeds:
        seeds = {"ent:0": 0.5}
        nodes = {**nodes, "ent:0": node("entity", "ent:0")}
    svc = core.Service.__new__(core.Service)
    tmp = Path(tempfile.mkdtemp(prefix="lim-core-test-"))
    svc.s = merged(settings)
    svc.p = {"facts_db": tmp / "no-facts.db", "state_db": tmp / "no-state.db", "qmd_index": tmp / "no-index.sqlite",
             "qmd_config": tmp / "no.yml", "graph_db": tmp / "no-graph.db"}
    svc._lock = threading.RLock()
    svc._nodes, svc._adj, svc._meta = nodes, {}, {"info": {}}
    svc.ensure_fresh = lambda: False
    svc._seeds = lambda q: (dict(seeds), [])
    svc._ppr = lambda s: dict(rank)
    svc._rel = relevance.RelevanceFilter(config=dict(CFG), scorer=Scorer(scores), log=LOG)
    return svc


FACTS_DB = """
create table facts(fact_id integer primary key, content text not null, created_at text);
create table entities(entity_id integer primary key, name text);
create table entity_aliases(entity_id integer, alias text);
create table fact_embeddings(fact_id integer primary key, model text, text_hash text, vector blob, revision text, created_at text);
create virtual table facts_fts using fts5(content, content=facts, content_rowid=fact_id);
"""
FACT_ROWS = ((1, "The Calendar export is postponed for later"), (2, "Docker and redis: the images are built once a week"),
             (3, "The Staging cluster runs Kubernetes and is built again every night"))
ENTITIES = ((8, "Calendar"), (13, "Docker"), (14, "redis"), (27, "Staging"))
ENTITY_ALIASES = ((8, "agenda"), (13, "container"), (14, "cache"))
DOC_NODES = {"doc:notes/agenda.md": doc("doc:notes/agenda.md", "A note on the agenda"),
             "doc:tasks/v.md": doc("doc:tasks/v.md", "A task")}


def qmd_stub(home: Path, name: str, vector: bool = True, bm25: bool = True) -> str:
    """A stub qmd CLI: writes every call to <home>/<name>.log (the number of the arguments, then one argument per line)
    and answers one note to search (BM25), a task and the same note to vsearch; ``bm25`` / ``vector`` off — the verb
    exits 3."""
    log = f"{home}/{name}.log"
    body = f'#!/bin/sh\necho "$#" >> "{log}"\nprintf \'%s\\n\' "$@" >> "{log}"\ncase "$1" in\n'
    body += ('  search) echo \'[{"file": "qmd://notes/agenda.md", "title": "A note on the agenda"}]\' ;;\n' if bm25
             else "  search) echo 'index locked' >&2; exit 3 ;;\n")
    body += ('  vsearch) echo \'[{"file": "qmd://tasks/v.md", "title": "A task", "score": 0.8},'
             '{"file": "qmd://notes/agenda.md", "title": "A note on the agenda", "score": 0.7}]\' ;;\n' if vector
             else "  vsearch) echo 'vector index locked' >&2; exit 3 ;;\n")
    body += "esac\n"
    p = home / ("qmd-" + name)
    p.write_text(body, encoding="utf-8")
    os.chmod(p, 0o755)
    return str(p)


def qmd_calls(home: Path, name: str) -> list:
    """[[argv…]…] of the calls the stub qmd wrote, the arguments as they were (without the trailing «--format json»)."""
    p = home / (name + ".log")
    if not p.exists():
        return []
    lines = p.read_text(encoding="utf-8").splitlines()
    out, i = [], 0
    while i < len(lines):
        n = int(lines[i])
        out.append(lines[i + 1:i + 1 + n])
        i += 1 + n
    calls = [c[:-2] for c in out]
    assert all(c[-2:] == ["--format", "json"] for c in out), out
    return calls


def collections_of(call: list) -> list:
    """The collections of a stub call: the arguments behind every -c."""
    return [call[i + 1] for i, t in enumerate(call) if t == "-c"]


def chunk_stub(home: Path, name: str, hit: dict) -> str:
    """A stub qmd CLI for the chunk of the vector search: BM25 answers nothing, vsearch prints the one hit ``hit`` as JSON
    (its ``snippet`` carries the hunk header qmd prints before a chunk)."""
    line = json.dumps([hit], ensure_ascii=False)
    assert "'" not in line
    p = home / ("qmd-" + name)
    p.write_text("#!/bin/sh\ncase \"$1\" in\n  search) echo \"[]\" ;;\n  vsearch) printf '%s\\n' '" + line + "' ;;\nesac\n", encoding="utf-8")
    os.chmod(p, 0o755)
    return str(p)


def pending_stub(home: Path, name: str) -> str:
    """A stub qmd CLI as qmd behaves while documents have no vectors (qmd update ran, qmd embed did not): search answers one
    note as ever; vsearch answers code 1 with the tip of qmd — the whole vector channel is off. ``update`` prints "done";
    ``embed`` gives the document without a vector of ``pending_index`` (the hash h2) its vector in ``<home>/pending.sqlite``.
    Every call appends its verb to ``<home>/<name>.log``, a line per call."""
    body = f'''#!/usr/bin/env python3
import os, sqlite3, sys
verb, home = sys.argv[1], os.path.dirname(os.path.abspath(sys.argv[0]))
open(os.path.join(home, {name + ".log"!r}), "a", encoding="utf-8").write(verb + "\\n")
if verb == "search":
    print('[{{"file": "qmd://notes/agenda.md", "title": "A note on the agenda"}}]')
elif verb == "vsearch":
    print("Tip: 40 documents need embeddings. Run 'qmd embed' to index them.", file=sys.stderr)
    sys.exit(1)
else:
    if verb == "embed":
        c = sqlite3.connect(os.path.join(home, "pending.sqlite"))
        c.execute("insert or ignore into content_vectors values ('h2', 0, 0, 'm', '', 1, '2030-01-08')")
        c.commit()
        c.close()
    print("done")
'''
    p = home / ("qmd-" + name)
    p.write_text(body, encoding="utf-8")
    os.chmod(p, 0o755)
    return str(p)


PENDING_SCHEMA = ("create table documents(id integer primary key, collection text, path text, title text, hash text, active integer);"
                  "create table content(hash text primary key, doc text);"
                  "create table content_vectors(hash text not null, seq integer not null default 0, pos integer not null default 0,"
                  " model text not null, embed_fingerprint text not null default '', total_chunks integer not null default 1,"
                  " embedded_at text not null, primary key (hash, seq));")


def pending_index(home: Path, name: str = "pending") -> Path:
    """A qmd index of the shape qmd 2.9 keeps: one document with a vector, one active without (README rehashed by qmd update),
    one gone (active 0) without."""
    p = home / (name + ".sqlite")
    c = sqlite3.connect(p)
    c.executescript(PENDING_SCHEMA)
    c.executemany("insert into documents values (?, ?, ?, ?, ?, ?)",
                  [(1, "notes", "a.md", "A", "h1", 1), (2, "system", "README.md", "README", "h2", 1), (3, "tasks", "old.md", "Old", "h3", 0)])
    c.executemany("insert into content values (?, ?)", [("h1", "text"), ("h2", "README"), ("h3", "old")])
    c.execute("insert into content_vectors values ('h1', 0, 0, 'm', '', 1, '2030-01-07')")
    c.commit()
    c.close()
    return p


class EmbedServer:
    """A stub of an OpenAI-compatible embeddings endpoint ({model, input: [...]} → {data: [{embedding, index}]}) with vectors
    of ``dim`` dimensions — the words of a text hashed into the dimensions, so that texts sharing words are near — or the
    error ``status``. Every request is remembered as (path, headers lowercased, body)."""

    def __init__(self, dim: int, status: int = 200, fail_first: int = 0, rate_first: int = 0, retry_after: float = 3.0):
        """``fail_first`` — the first so many requests answer the error ``status`` (a cloud that fails once and answers then);
        ``rate_first`` — before them, so many requests answer 429 with ``retry_after`` seconds in the metadata of the error
        (a full queue of the provider: the call waits that long and asks again)."""
        self.dim, self.status, self.requests, self.fail_first = dim, status, [], fail_first
        self.rate_first, self.retry_after = rate_first, retry_after
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                outer.requests.append((self.path, {k.lower(): v for k, v in self.headers.items()}, body))
                if outer.rate_first > 0:                          # a full queue of the provider: the pause is named in the metadata
                    outer.rate_first -= 1
                    self.send_response(429)
                    self.end_headers()
                    self.wfile.write(json.dumps({"error": {"message": "too many concurrent hosted model requests",
                                                           "metadata": {"retry_after_seconds": outer.retry_after}}}).encode())
                    return
                if outer.fail_first > 0:                        # a blip: this one request fails, the cloud answers the next one
                    outer.fail_first -= 1
                    self.send_response(503)
                    self.end_headers()
                    self.wfile.write(b'{"error": {"message": "overloaded"}}')
                    return
                if outer.status != 200:
                    self.send_response(outer.status)
                    self.end_headers()
                    self.wfile.write(b'{"error": {"message": "down"}}')
                    return
                items = [{"embedding": outer.vector(text), "index": i} for i, text in enumerate(body["input"])]
                out = json.dumps({"data": items}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(out)

            def log_message(self, *args):
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    @property
    def url(self) -> str:
        return "http://127.0.0.1:%d/v1/embeddings" % self.server.server_address[1]

    def vector(self, text: str) -> list:
        v = [0.0] * self.dim
        for tok in set(re.findall(r"\w+", str(text).lower())):
            v[int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16) % self.dim] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def merged(settings=None) -> dict:
    """The settings of a Service as __init__ leaves them: the defaults, a part of the weights table over the whole one."""
    s = {**core.DEFAULTS, **(settings or {})}
    s["section_weights"] = {**core.SECTION_WEIGHTS, **(s["section_weights"] if isinstance(s["section_weights"], dict) else {})}
    return s


class Store(unittest.TestCase):
    """A Service on a synthetic facts store (no state.db, no qmd index), a stub qmd CLI and a stand-in reranker:
    the real home is not touched. ``svc`` builds a Service for one query."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="lim-core-store-")
        self.addCleanup(self._tmp.cleanup)
        self.home = Path(self._tmp.name)
        c = sqlite3.connect(self.home / "memory_store.db")
        c.executescript(FACTS_DB)
        for fid, text in FACT_ROWS:
            c.execute("insert into facts values (?, ?, '2030-01-05')", (fid, text))
            c.execute("insert into facts_fts (rowid, content) values (?, ?)", (fid, text))
        c.executemany("insert into entities values (?, ?)", ENTITIES)
        c.executemany("insert into entity_aliases values (?, ?)", ENTITY_ALIASES)
        c.commit()
        c.close()

    def svc(self, cli: str, settings=None) -> core.Service:
        s = core.Service.__new__(core.Service)
        s.s = merged({"qmd_cli": cli, **(settings or {})})
        s.p = {"facts_db": self.home / "memory_store.db", "state_db": self.home / "no-state.db",
               "qmd_index": self.home / "no-index.sqlite", "qmd_config": self.home / "no.yml", "graph_db": self.home / "no-graph.db"}
        s._lock = threading.RLock()
        s._nodes = {f"fact:{fid}": node("fact", text) for fid, text in FACT_ROWS}
        s._nodes.update({f"ent:{eid}": node("entity", name) for eid, name in ENTITIES})
        s._nodes.update(DOC_NODES)
        s._adj, s._meta = {}, {"info": {}}
        s._embed = lambda text: None
        s._rel = relevance.RelevanceFilter(config=dict(CFG), scorer=Scorer({}), log=LOG)
        return s


class RouteTable(unittest.TestCase):
    """The table of routes is data; a trigger is met by clear rules."""

    def test_the_table(self):
        table = {r[0]: r[2] for r in core.ROUTES}
        self.assertEqual({**table, core.UNCLEAR[0]: core.UNCLEAR[1]}, ROUTE_NOW)
        self.assertEqual([r[0] for r in core.ROUTES if r[3]], ["fact"])                       # only «fact» asks for an entity
        self.assertEqual([r[0] for r in core.ROUTES if "sources" in r[2]], ["documentation"])    # the only route with sources
        for rtype, triggers, sections, _ in core.ROUTES + (core.UNCLEAR[:1] + (("x",),) + core.UNCLEAR[1:] + (False,),):
            self.assertTrue(all(s in doclib.SECTIONS or s == F for s in sections), rtype)
            self.assertEqual(len(set(sections)), len(sections), rtype)
            self.assertTrue(triggers and all(t.strip() for t in triggers), rtype)
        self.assertEqual((len(core.ROUTES), core.MAX_ROUTE_TYPES), (8, 3))
        self.assertEqual(set(ALIASES) & {eid for eid, _ in ENTITIES}, {8, 13, 14, 27})         # the stub store below speaks of the same entities

    def test_how_a_trigger_is_met(self):
        m = core._word_match
        self.assertTrue(m("when", "when") and m("decided", "decide") and m("plans", "plan") and m("planning", "plan") and m("preferred", "prefer"))
        self.assertFalse(m("planet", "plan"))              # another word, not a form
        self.assertFalse(m("when-issued", "when"))         # a hyphen compound is another word
        self.assertTrue(m("readme", "README") and m("readmes", "README"))
        p = core._phrase_match
        toks = core._words("what do I have to look for in a desk lamp?")
        self.assertEqual(toks[:4], ["what", "do", "i", "have"])
        self.assertTrue(p(toks, "what to look for"))                                   # in this order, not side by side
        self.assertFalse(p(toks, "look for what"))                                     # the order is the trigger's
        self.assertFalse(p(toks, "what to look for in a charter"))                     # a word of the trigger is not in the question
        self.assertTrue(p(core._words("where does the printer live and how is it started?"), "how is started"))
        self.assertFalse(p(core._words("hello"), "when"))
        self.assertEqual(core._words("Shall we build a when-ever, raw?"), ["shall", "we", "build", "a", "when-ever", "raw"])

    def test_the_first_met_type_wins_and_nothing_or_three_is_unclear(self):
        al = {8: ALIASES[8]}
        self.assertEqual(core.route_of("when do we come back to the agenda?", al), ("time", ROUTE_NOW["time"]))       # time before decision
        self.assertEqual(core.route_of("what did I decide about the agenda?", al), ("decision", ROUTE_NOW["decision"]))   # decision before fact
        self.assertEqual(core.route_of("hello"), core.UNCLEAR)
        self.assertEqual(core.route_of(""), core.UNCLEAR)
        self.assertEqual(core.route_of("when did we decide that the stack is important?", ALIASES), core.UNCLEAR)   # four types met: unclear whatever the order

    def test_fact_asks_for_an_entity_of_the_store(self):
        q = "what was with the container?"
        self.assertEqual(core.route_of(q, {}), core.UNCLEAR)                                     # no entity: not a fact
        self.assertEqual(core.route_of(q, {13: ("Docker", "container")}), ("fact", ROUTE_NOW["fact"]))
        self.assertEqual(core.route_of("what is written in the docker manual?", {13: ("Docker",)}), ("documentation", ROUTE_NOW["documentation"]))   # documentation is checked first

    def test_aliases_none_reads_the_store_and_an_override_replaces_the_table(self):
        with tempfile.TemporaryDirectory() as d:
            home = Path(d)
            c = sqlite3.connect(home / "memory_store.db")
            c.executescript(FACTS_DB)
            c.executemany("insert into entities values (?, ?)", ENTITIES)
            c.executemany("insert into entity_aliases values (?, ?)", ENTITY_ALIASES)
            c.commit()
            c.close()
            with mock.patch.dict(os.environ, {"HERMES_HOME": str(home)}):
                self.assertEqual(core.route_of("what was with the container?"), ("fact", ROUTE_NOW["fact"]))   # the entities of the store, read-only
                self.assertEqual(core.route_of("what was with the browser?"), core.UNCLEAR)
            os.unlink(home / "memory_store.db")
            with mock.patch.dict(os.environ, {"HERMES_HOME": str(home)}):
                self.assertEqual(core.route_of("what was with the container?"), core.UNCLEAR)                  # no store: no entity, no fact
        table = [["own", ["cheese"], ["notes"], False], ["fact", ["what"], [F, "library"], True]]
        self.assertEqual(core.route_of("what about the cheese?", {}, table), ("own", ("notes",)))            # «own» needs no entity and comes first
        self.assertEqual(core.route_of("what about docker?", {13: ("docker",)}, table), ("fact", (F, "library")))
        self.assertEqual(core.route_of("what about docker?", {}, table), core.UNCLEAR)                  # no entity: «fact» is not met
        self.assertEqual(core.route_of("what about docker?", {}, [["fact", ["what"], [F]]]), ("fact", (F,)))   # three elements: no entity needed
        self.assertEqual(core.route_of("what about docker?", {}, []), core.UNCLEAR)


class Classifier(unittest.TestCase):
    """The classifier over the built-in mini-set: the type and the route of every question."""

    def test_the_mini_set(self):
        self.assertEqual({qid: core.route_of(text, ALIASES)[0] for qid, (text, _) in MINI.items()}, {qid: t for qid, (_, t) in MINI.items()})
        for qid, (text, rtype) in MINI.items():
            self.assertEqual(core.route_of(text, ALIASES)[1], ROUTE_NOW[rtype], qid)
        self.assertEqual({t for _, t in MINI.values()}, set(ROUTE_NOW))                    # every type is in the set


class Stemming(unittest.TestCase):
    """The light English stemming: the forms of a word meet in one start; qmd keeps one term (it takes no OR)."""

    def test_the_forms_of_a_word_have_one_stem(self):
        for stem, forms in {"configur": ("configure", "configures", "configured", "configuring", "configuration", "configurations"),
                            "batter": ("battery", "batteries"), "memor": ("memory", "memories"), "plan": ("plan", "plans", "planned", "planning"),
                            "decid": ("decide", "decided", "deciding"), "note": ("note", "notes")}.items():
            self.assertEqual({core.word_stem(w) for w in forms}, {stem})
        for whole in ("log", "gh", "string", "spring", "status", "class", "analysis", "process", "qwen3", "plan.md", "json-query", "docker"):
            self.assertEqual(core.word_stem(whole), whole)                                 # a short word, a word that only looks like a form, a name

    def test_the_terms_of_the_word_search(self):
        self.assertEqual(core._fts_forms("configured"), ("configur*",))
        self.assertEqual(core._fts_forms("memory"), ("memory*", "memori*"))               # no safe common prefix of the two spellings
        self.assertEqual(core._fts_forms("memories"), ("memori*", "memory*"))
        self.assertEqual(core._fts_forms("logs"), ('"logs"', '"log"'))                    # a short word is matched exactly, in both forms
        self.assertEqual((core._fts_forms("disk"), core._fts_forms("docker"), core._fts_forms("gpt-4")), (('"disk"',), ("docker*",), ('"gpt-4"',)))
        self.assertEqual((core._fts_any("memory"), core._fts_any("docker"), core._fts_any("disk")), ("(memory* OR memori*)", "docker*", '"disk"'))
        self.assertEqual((core._fts_term("memory"), core._fts_term("notes")), ("memory*", "note*"))     # qmd: one form (it takes no OR)
        self.assertEqual(core._fts_term('a"b'), '"a""b"')                                 # a quote never leaves its term
        self.assertEqual(core._fts_expr(["notes", "pantry"]), "note* AND pantry*")
        self.assertEqual(core._fts5_expr(["pantry", "disk"]), '(pantry* OR pantri*) AND "disk"')
        self.assertEqual(core._fts5_expr(["pantry"]), "(pantry* OR pantri*)")
        self.assertEqual(doclib.term("configured"), "configur*")
        self.assertEqual(doclib.expression(doclib.tokens("notes on the pantry")), "note* AND pantry*")
        self.assertEqual(core.query_tokens("what do you know about the office printer?"), ["know", "office", "printer"])

    def test_fts5_finds_the_other_form_and_the_one_prefix_did_not(self):
        c = sqlite3.connect(":memory:")
        c.execute("create virtual table t using fts5(content)")
        c.executemany("insert into t (rowid, content) values (?, ?)",
                      [(1, "A battery of tests runs at night"), (2, "The batteries are charged"), (3, "A bat sleeps in the attic")])
        self.assertEqual([r[0] for r in c.execute("select rowid from t where t match ?", (core._fts_term("battery"),))], [1])   # the one form of qmd
        self.assertEqual(sorted(r[0] for r in c.execute("select rowid from t where t match ?", (core._fts_any("battery"),))), [1, 2])
        self.assertEqual(sorted(r[0] for r in core._fts_hits(c, "t", ["battery"], 5)), [1, 2])            # a one-word query
        self.assertEqual(sorted(r[0] for r in core._fts_hits(c, "t", ["battery", "charge"], 5)), [2])       # two words: AND hits
        self.assertEqual(sorted(r[0] for r in core._fts_hits(c, "t", ["battery", "sleeping"], 5)), [1, 2, 3])  # AND misses → OR of the two words
        self.assertEqual(core._fts_hits(c, "t", ["battery", "charge", "course"], 5), [])                     # three words: AND only
        c.close()


class Settings(unittest.TestCase):
    """DEFAULTS holds the keys of the settings; the plugin's _service asks the configuration for every one of them."""

    def test_defaults(self):
        self.assertEqual(core.SECTION_WEIGHTS, {"notes": 1.0, "tasks": 0.9, "journal": 0.8, "system": 0.8, "research": 0.7,
                                                "library": 0.6, "owner": 0.5, "sources": 0.4, "archive": 0.4})
        d = core.DEFAULTS
        self.assertEqual((d["vector_k"], d["per_folder"], d["sections"], d["routes"], d["synonyms"], d["vector_routes"]), (10, 2, None, None, None, None))
        self.assertEqual(d["section_weights"], core.SECTION_WEIGHTS)
        self.assertIsNot(d["section_weights"], core.SECTION_WEIGHTS)
        self.assertEqual((d["knn_top"], d["knn_min_cos"], d["knn_para_top"], d["knn_para_min_cos"]), (4, 0.58, 3, 0.40))   # the edges of the graph; the paraphrase channel of the facts
        self.assertEqual(core.FLOOR_LABEL["qmd_short"], "documents (short question)")
        self.assertEqual(set(core.FLOOR_LABEL), set(relevance.FLOOR_KEYS))

    def test_service_merges_a_part_of_the_weights_and_refuses_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            paths = {"graph_db": Path(d) / "lim-graph" / "graph.db"}
            svc = core.Service(settings={"section_weights": {"tasks": 0.5}, "vector_k": 0, "per_folder": 0}, paths=paths)
            self.assertEqual((svc.s["section_weights"]["tasks"], svc.s["section_weights"]["notes"], svc.s["vector_k"], svc.s["per_folder"]), (0.5, 1.0, 0, 0))
            self.assertEqual(core.Service(settings={"section_weights": "nope"}, paths=paths).s["section_weights"], core.SECTION_WEIGHTS)

    def test_plugin_passes_every_key_to_the_service(self):
        """__init__.py of the plugin: _service(ctx) reads every key of DEFAULTS from the configuration of the plugin."""
        plugin = load_plugin()
        seen = []

        class Ctx:
            def get_config(self, key):
                seen.append(key)
                return {"vector_k": 4, "per_folder": 3, "vector_routes": ["time"], "synonyms": {"broker": "MQTT"},
                        "section_weights": {"notes": 0.95}}.get(key)

        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {"HERMES_HOME": d}), mock.patch.object(plugin, "_svc", None):
            svc = plugin._service(Ctx())
            self.assertEqual((svc.s["vector_k"], svc.s["per_folder"], svc.s["vector_routes"], svc.s["synonyms"]), (4, 3, ["time"], {"broker": "MQTT"}))
            self.assertEqual((svc.s["section_weights"]["notes"], svc.s["section_weights"]["tasks"]), (0.95, 0.9))
            self.assertEqual((svc.s["sections"], svc.s["routes"]), (None, None))
            self.assertEqual(svc.p["graph_db"], Path(d) / "lim-graph" / "graph.db")
        self.assertEqual(set(seen), set(core.DEFAULTS))                      # a key of DEFAULTS the plugin does not read would be dead
        self.assertTrue({"doc_groups", "note_collection", "embedding_url", "embedding_model", "knn_top", "knn_min_cos", "doc_entities_top",
                         "session_entities_top", "entity_doc_top", "hub_degree", "ppr_damping", "ppr_iters", "auto_rebuild",
                         "rebuild_cooldown_sec", "qmd_cli", "graph_db", "facts_db", "state_db", "qmd_index", "qmd_config"} <= set(seen))   # the keys of version 0.1

    def test_the_paths_and_the_old_groups_of_the_settings(self):
        with tempfile.TemporaryDirectory() as d:
            svc = core.Service(settings={"graph_db": d + "/own/graph.db", "facts_db": d + "/own/facts.db", "qmd_config": "",
                                         "doc_groups": [["notes", 0.6, 0.45, 5], ["journals", 0.5, 0.35, 3]]})
            self.assertEqual((svc.p["graph_db"], svc.p["facts_db"], svc.p["qmd_config"]),
                             (Path(d) / "own" / "graph.db", Path(d) / "own" / "facts.db", core.default_paths()["qmd_config"]))   # an empty value: the default
            self.assertEqual(svc._collections(("system", F)), ("notes", "journals"))                 # the collections of the old key whatever the route
            svc.s["sections"] = {"system": ["wiki"]}
            self.assertEqual(svc._collections(("system", F)), ("wiki",))                             # the sections win over the old key

    def test_nothing_remote_and_nothing_local_by_default(self):
        """Without a key and without a local pair there is no embedder: no request is made, the recall says what is missing."""
        self.assertEqual((core.DEFAULTS["embedding_url"], core.DEFAULTS["fallback_embedding_url"]), ("", ""))
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {KEY: ""}), \
                mock.patch.object(core.urllib.request, "urlopen", side_effect=AssertionError("no request")), \
                mock.patch.object(core.urllib.request, "build_opener", side_effect=AssertionError("no request")):
            svc = core.Service(settings={"qmd_cli": str(Path(d) / "no-qmd")}, paths={**core.default_paths(), "graph_db": Path(d) / "graph.db"})
            self.assertEqual((svc._embedders(), svc._local_pair(), svc._embed("a question")), ([], None, None))
            _, notes = svc._seeds("where to put the archive")
            note = "meaning search unavailable: no embedder is configured — word search only"
            self.assertIn(note, notes)
            self.assertIn(note, svc._degraded)

    def test_the_cloud_pair_is_resolved_behind_the_key_and_an_explicit_pair_stays(self):
        """The active pair: the pair the settings name; else the cloud when it is allowed and the key of api_key_env is found; else the fallback
        pair, which may be unset."""
        self.assertEqual((core.DEFAULTS["api_key_env"], core.DEFAULTS["cloud_embedding_url"], core.DEFAULTS["cloud_embedding_model"],
                          core.DEFAULTS["cloud_embedding_dim"]), (KEY, "https://openrouter.ai/api/v1/embeddings", "qwen/qwen3-embedding-8b", 4096))
        url = "http://127.0.0.1:9999/v1/embeddings"
        fallback = {"fallback_embedding_url": url, "fallback_embedding_model": LOCAL_MODEL, "fallback_embedding_dim": 768}
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {KEY: "***", "LIM_GRAPH_CLOUD": "1"}):
            paths = {"graph_db": Path(d) / "lim-graph" / "graph.db"}
            svc = core.Service(settings=fallback, paths=paths)
            self.assertEqual((svc.s["embedding_url"], svc.s["embedding_model"], svc.s["embedding_dim"]),
                             ("https://openrouter.ai/api/v1/embeddings", "qwen/qwen3-embedding-8b", 4096))
            self.assertEqual((svc._last_embed, svc._cloud_pause_until), (None, 0.0))
            explicit = core.Service(settings={"embedding_url": url, "embedding_model": LOCAL_MODEL, "embedding_dim": 768}, paths=paths)
            self.assertEqual((explicit.s["embedding_model"], explicit.s["embedding_dim"]), (LOCAL_MODEL, 768))   # named — a decision to stay on it
            self.assertEqual([e["kind"] for e in svc._embedders()], ["cloud", "local"])          # the cloud, then the local fallback
            self.assertEqual([e["kind"] for e in explicit._embedders()], ["local"])             # the cloud is not asked for embeddings
            self.assertEqual([e["kind"] for e in core.Service(paths=paths)._embedders()], ["cloud"])   # no local pair is named: none is called
            named = core.Service(settings={"api_key_env": "ANOTHER_KEY_NEVER_SET", **fallback}, paths=paths)
            self.assertEqual([e["kind"] for e in named._embedders()], ["local"])                # the key is looked up under the name of the settings
            off = core.Service(settings={"api_key_env": ""}, paths=paths)
            self.assertEqual(off._embedders(), [])                                              # an empty name turns the cloud off
            closed = core.Service(settings={"cloud": False, **fallback}, paths=paths)            # the setting wins over the variable
            self.assertEqual((closed.s["cloud"], [e["kind"] for e in closed._embedders()]), (False, ["local"]))
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {KEY: ""}):
            svc = core.Service(settings=fallback, paths={"graph_db": Path(d) / "lim-graph" / "graph.db"})
            self.assertEqual((svc.s["embedding_model"], svc.s["embedding_dim"]), (LOCAL_MODEL, 768))   # no key: the cloud is not an embedder
            self.assertEqual([e["kind"] for e in svc._embedders()], ["local"])


class Cli(unittest.TestCase):
    """limgraph/__main__.py on an empty home: the settings of a hand run, the codes of reembed and refresh."""

    def run_cli(self, *args, **env):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.dict(os.environ, {KEY: "", **env}), mock.patch("sys.stdout", out), mock.patch("sys.stderr", err):
            code = cli_main.main(list(args))
        return code, out.getvalue(), err.getvalue()

    def test_reembed_refresh_and_the_settings_file(self):
        with tempfile.TemporaryDirectory() as d:
            home = {"HERMES_HOME": d}
            code, out, _ = self.run_cli("reembed", **home)
            self.assertEqual((code, json.loads(out)["facts"]), (0, 0))
            settings = Path(d) / "settings.json"
            settings.write_text(json.dumps({"qmd_cli": d + "/no-qmd"}), encoding="utf-8")
            code, out, _ = self.run_cli("refresh", LIM_GRAPH_SETTINGS=str(settings), **home)
            self.assertEqual((code, json.loads(out)["update"]["code"]), (1, None))              # the qmd of the settings file: it is not there
            settings.write_text("[]", encoding="utf-8")
            code, _, err = self.run_cli("stats", LIM_GRAPH_SETTINGS=str(settings), **home)
            self.assertEqual((code, "not a JSON object" in err), (2, True))
            self.assertEqual(self.run_cli("--help", **home)[0], 0)


class Seeds(Store):
    """Service._seeds: the documents follow the route of the question; the expansion reaches the facts, the documents
    and the sessions; the vector channel is behind vector_k and vector_routes; a failure of qmd is a note."""

    def test_documents_follow_the_route_and_the_expansion_reaches_facts_and_qmd(self):
        cli = qmd_stub(self.home, "ok")
        svc = self.svc(cli)
        seeds, notes = svc._seeds("what did I decide about the agenda?")
        self.assertIn("route: decision — notes → tasks → facts → journal", notes)
        self.assertEqual(svc._expanded, ("what did I decide about the agenda?", "what did I decide about the agenda? Calendar"))
        self.assertEqual(set(seeds), {"fact:1", "ent:8", "doc:notes/agenda.md", "doc:tasks/v.md"})
        self.assertEqual((round(seeds["doc:notes/agenda.md"], 6), round(seeds["doc:tasks/v.md"], 6)), (0.6, 0.45))   # BM25 first, then the vector addition
        self.assertEqual(seeds["ent:8"], 0.7)
        self.assertIn("documents: qmd by collections, 2 hits", notes)
        self.assertTrue(any("1 on a single word" in n for n in notes))                                 # fact:1 came through the alias alone
        self.assertEqual(svc._stems, {"decid", "agenda"})
        calls = qmd_calls(self.home, "ok")
        searches = [c for c in calls if c[0] == "search"]
        # the BM25 expression of expand in every collection of the route, then every stem alone in every collection of the
        # route (the first one and the notes ahead of the rest), then the added word alone in every collection
        self.assertEqual([collections_of(c) for c in searches[:3]], [["notes"], ["tasks"], ["journal"]])
        self.assertEqual(searches[0], ["search", "decid* AND agenda* OR Calendar*", "-c", "notes", "-n", "20"])
        self.assertEqual(searches[3:9], [["search", stem, "-c", coll, "-n", "3"] for stem in ("decid*", "agenda*") for coll in ("notes", "tasks", "journal")])
        self.assertEqual(searches[9:], [["search", "Calendar*", "-c", coll, "-n", "3"] for coll in ("notes", "tasks", "journal")])
        self.assertFalse(any("owner" in c or "library" in c or "sources" in c for c in calls))     # outside the route — not asked
        self.assertEqual([c for c in calls if c[0] == "vsearch"],
                         [["vsearch", "what did I decide about the agenda? Calendar", "-c", "notes", "-c", "tasks", "-c", "journal", "-n", "10"]])

    def test_vector_k_zero_turns_the_vector_channel_off(self):
        cli = qmd_stub(self.home, "off")
        seeds, notes = self.svc(cli, {"vector_k": 0})._seeds("what did I decide about the agenda?")
        self.assertEqual([c[0] for c in qmd_calls(self.home, "off") if c[0] == "vsearch"], [])
        self.assertEqual({n for n in seeds if n.startswith("doc:")}, {"doc:notes/agenda.md"})
        self.assertIn("documents: qmd by collections, 1 hits", notes)

    def test_vector_routes_keeps_the_vector_channel_for_the_listed_types_only(self):
        cli = qmd_stub(self.home, "routes")
        svc = self.svc(cli, {"vector_routes": ["time"]})
        svc._seeds("what did I decide about the agenda?")                                     # decision: no vectors
        self.assertEqual([c[0] for c in qmd_calls(self.home, "routes") if c[0] == "vsearch"], [])
        seeds, notes = svc._seeds("when do we come back to the agenda?")                    # time: the collections of its own route
        self.assertEqual([collections_of(c) for c in qmd_calls(self.home, "routes") if c[0] == "vsearch"],
                         [["notes", "journal", "tasks", "system"]])
        self.assertIn("route: time — notes → journal → tasks → system → facts", notes)
        self.assertIn("doc:tasks/v.md", seeds)
        self.assertTrue(all("owner" not in c for c in qmd_calls(self.home, "routes")))

    def test_qmd_failure_is_a_note_not_an_empty_result_and_the_vector_failure_keeps_bm25(self):
        seeds, notes = self.svc(qmd_stub(self.home, "dead", bm25=False, vector=False))._seeds("what did I decide about the agenda?")
        self.assertNotIn("documents: qmd — 0 hits", notes)
        self.assertIn("documents: qmd unavailable", notes)
        self.assertFalse(any(n.startswith("documents: qmd by collections") for n in notes))
        self.assertEqual({n for n in seeds if n.startswith("doc:")}, set())
        self.assertIn("fact:1", seeds)                                               # the facts are searched as ever
        seeds, notes = self.svc(qmd_stub(self.home, "vdead", vector=False))._seeds("what did I decide about the agenda?")
        self.assertIn("doc:notes/agenda.md", seeds)                              # BM25 stays
        self.assertNotIn("doc:tasks/v.md", seeds)
        vector = [n for n in notes if n.startswith("documents: vector search failed")]
        self.assertEqual(len(vector), 1)
        self.assertIn("vector index locked", vector[0])
        self.assertNotIn("documents: qmd unavailable", notes)
        self.assertIn("documents: qmd by collections, 1 hits", notes)

    def test_the_added_names_of_the_entities_reach_the_facts_and_qmd(self):
        svc = self.svc(qmd_stub(self.home, "docker"))
        q = "what is new with the container and the cache?"
        seeds, notes = svc._seeds(q)
        self.assertIn("fact:2", seeds)
        self.assertEqual((seeds["ent:13"], seeds["ent:14"]), (0.7, 0.7))
        self.assertIn("route: fact — facts → notes → library → owner", notes)
        searched = [c[1] for c in qmd_calls(self.home, "docker") if c[0] == "search"]
        self.assertEqual(searched[-6:], ["Docker*"] * 3 + ["redis*"] * 3)   # each added word alone in every collection of the route
        self.assertEqual([collections_of(c) for c in qmd_calls(self.home, "docker") if c[0] == "search"][-6:],
                         [["notes"], ["library"], ["owner"]] * 2)
        self.assertEqual(svc._expanded[1], q + " Docker redis")
        self.assertTrue(any("on a single word" in n for n in notes))

    def test_synonyms_come_from_the_settings_and_from_relevance_json(self):
        cli = qmd_stub(self.home, "syn")
        base = dict(CFG, synonyms={"queue": ["MQTT"]})
        svc = self.svc(cli, {"synonyms": {"broker": "MQTT", "junk": 5}})
        svc._rel = relevance.RelevanceFilter(config=base, scorer=Scorer({}), log=LOG)
        q = "how to open the broker with this queue?"
        svc._seeds(q)
        self.assertEqual(svc._expanded[1], q + " MQTT")   # once: both sources name it
        calls = qmd_calls(self.home, "syn")
        self.assertEqual([c[1] for c in calls if c[0] == "vsearch"], [q + " MQTT"])
        self.assertEqual([(c[1], collections_of(c)) for c in [c for c in calls if c[0] == "search"][-6:]],
                         [('"MQTT"', [coll]) for coll in ("notes", "system", "tasks", "journal", "research", "owner")])   # the unclear route: the term alone in every collection
        builtins = relevance.DEFAULT_SYNONYMS
        self.assertEqual(core._synonyms({"b": ["x"], "bad": 1}, relevance.RelevanceFilter(config=base, scorer=Scorer({}), log=LOG)),
                         {**builtins, "queue": ["MQTT"], "b": ["x"]})
        self.assertEqual(core._synonyms(None, relevance.RelevanceFilter(config=dict(CFG), scorer=Scorer({}), log=LOG)), builtins)   # the built-ins alone
        file = relevance.RelevanceFilter(config=dict(CFG, synonyms={"postgres": [], "jira": ["tickets"]}), scorer=Scorer({}), log=LOG)   # as load_config hands it over
        self.assertEqual(core._synonyms(None, file), {**builtins, "postgres": [], "jira": ["tickets"]})     # the file replaces the same term; an empty list removes it
        self.assertEqual(doclib.added_words("what is left on postgres and ff with jira?", {}, core._synonyms({"ff": "FFMPEG"}, file)),
                         ("tickets", "FFMPEG"))                                                       # the setting over the file and the built-ins
        self.assertEqual(doclib.added_words("what is left on postgres?", {}, core._synonyms(None, file)), ())   # a removed term adds nothing

    def test_the_unclear_route_searches_notes_system_tasks_journal_research_and_the_owner(self):
        svc = self.svc(qmd_stub(self.home, "unclear"))
        seeds, notes = svc._seeds("hello")                                          # nothing met: the unclear route
        self.assertIn("route: unclear — notes → facts → system → tasks → journal → research → owner", notes)
        calls = qmd_calls(self.home, "unclear")
        searches = [c for c in calls if c[0] == "search"]
        order = ("notes", "system", "tasks", "journal", "research", "owner")
        self.assertEqual(searches[:6], [["search", "hello*", "-c", coll, "-n", "20"] for coll in order])   # the expression in every collection of the route
        self.assertEqual(searches[6:], [["search", "hello*", "-c", coll, "-n", "3"] for coll in order])    # the stem alone: in every collection of the route too
        self.assertEqual([c for c in calls if c[0] == "vsearch"],
                         [["vsearch", "hello", "-c", "notes", "-c", "system", "-c", "tasks", "-c", "journal", "-c", "research", "-c", "owner", "-n", "10"]])
        self.assertFalse(any({"sources", "library", "archive"} & set(c) for c in calls))   # still outside the route
        self.assertEqual(svc._collections(core.UNCLEAR[1]), order)

    def test_every_call_of_a_route_carries_all_its_collections(self):
        """The expression, the stems alone and vsearch: a collection of the route is missing from none of them."""
        for name, q, colls in (("research", "how many sources were in the report on heat pumps?", ["research", "notes", "tasks", "journal"]),
                               ("built", "how is the importer built?", ["system", "notes", "research", "tasks"]),
                               ("date", "since when is the changelog public?", ["notes", "journal", "tasks", "system"])):
            self.svc(qmd_stub(self.home, name))._seeds(q)
            calls = qmd_calls(self.home, name)
            searches = [c for c in calls if c[0] == "search"]
            self.assertEqual([collections_of(c)[0] for c in searches[:len(colls)]], colls, name)       # the expression, in the order of the route
            self.assertEqual([collections_of(c) for c in calls if c[0] == "vsearch"], [colls], name)
            alone = {collections_of(c)[0] for c in searches[len(colls):] if c[c.index("-n") + 1] == "3"}
            self.assertEqual(alone, set(colls), name)                                                  # the stems alone

    def test_a_section_the_index_does_not_hold_is_skipped(self):
        """An installation need not have every collection of a route: qmd is asked for those the index holds; with none of them
        the documents are not searched and the notes say why."""
        svc = self.svc(qmd_stub(self.home, "partial"))
        svc.p["qmd_index"] = pending_index(self.home)                                # notes and system; the task there is not active
        svc._seeds("what did I decide about the agenda?")                           # decision: notes, tasks, journal
        self.assertEqual({coll for c in qmd_calls(self.home, "partial") for coll in collections_of(c)}, {"notes"})
        svc = self.svc(qmd_stub(self.home, "none"), {"sections": {"notes": "wiki"}})
        svc.p["qmd_index"] = self.home / "pending.sqlite"
        seeds, notes = svc._seeds("what did I decide about the agenda?")
        self.assertEqual(qmd_calls(self.home, "none"), [])
        self.assertIn("documents: the qmd index holds no collection of the route (wiki)", notes)
        self.assertNotIn("documents: qmd — 0 hits", notes)
        self.assertIn("fact:1", seeds)

    def test_the_builtin_synonyms_reach_the_query_to_the_facts_and_to_qmd(self):
        """A jargon word → the spelling of the store, without a setting and without a file: the synonym is a term of the query
        to the facts store and is searched alone in every collection of the route; the expanded question carries it to the
        vector search and to the reranker."""
        svc = self.svc(qmd_stub(self.home, "syn-builtin"))
        terms: list[str] = []
        real = core._fts_any

        def recorded(tok):
            terms.append(tok)
            return real(tok)

        q = "what is left on k8s and postgres?"                                   # no common stem with fact 3
        with mock.patch.object(core, "_fts_any", recorded):
            seeds, notes = svc._seeds(q)
        self.assertEqual(terms[-2:], ["Kubernetes", "PostgreSQL"])                # the synonyms are the last terms asked of the facts store
        self.assertEqual((seeds["fact:3"], seeds.get("fact:1"), seeds.get("fact:2")), (0.8, None, None))   # «Kubernetes» alone: the weight of a hit on one word
        self.assertEqual(svc._expanded[1], q + " Kubernetes PostgreSQL")
        calls = qmd_calls(self.home, "syn-builtin")
        searches = [c for c in calls if c[0] == "search"]
        order = ("notes", "system", "tasks", "journal", "research", "owner")
        self.assertEqual(searches[0], ["search", '"left" AND "k8s" AND postgr* OR Kubernet* OR PostgreSQL*', "-c", "notes", "-n", "20"])
        self.assertEqual([(c[1], collections_of(c)) for c in searches[-12:]],
                         [(w, [coll]) for w in ("Kubernet*", "PostgreSQL*") for coll in order])   # each synonym alone in every collection of the route
        self.assertEqual([c[1] for c in calls if c[0] == "vsearch"], [q + " Kubernetes PostgreSQL"])

    def test_the_dictionary_is_one_and_lookup_sees_the_synonyms_without_a_file(self):
        """The built-ins live in relevance.DEFAULT_SYNONYMS alone; load_config lays the file over them term by term, so
        limgraph.docs.lookup gets the same terms without relevance.json, and core._synonyms adds the plugin setting on top."""
        cfg = relevance.load_config(HERE / "no-such-relevance.json")             # no file: the built-ins alone
        flt = relevance.RelevanceFilter(config=cfg, scorer=Scorer({}), log=LOG)
        self.assertEqual((cfg["synonyms"], flt.synonyms), (relevance.DEFAULT_SYNONYMS, relevance.DEFAULT_SYNONYMS))
        q = "what is left on k8s?"
        self.assertEqual(doclib.expand(q, None, flt.synonyms)[0], q + " Kubernetes")
        with tempfile.TemporaryDirectory() as d:
            doclib.lookup([qmd_stub(self.home, "lookup-syn")], q, collections=["notes"], n=3, flt=flt,
                          index=Path(d) / "no-index.sqlite")                     # no index: the texts are not read, the searches are made
        searches = [c for c in qmd_calls(self.home, "lookup-syn") if c[0] in ("search", "vsearch")]
        self.assertTrue(any(c[0] == "vsearch" and c[1] == q + " Kubernetes" for c in searches), searches)   # the expanded question
        self.assertTrue(any(c[0] == "search" and c[1] == "Kubernet*" for c in searches), searches)             # the synonym alone in the collection
        self.assertEqual(doclib.added_words("the k8sx tool", {}, flt.synonyms), ())                            # a short term is met as a whole word only

    def test_an_override_of_sections_decides_the_collections_and_the_weight(self):
        cli = qmd_stub(self.home, "sections")
        svc = self.svc(cli, {"sections": {"notes": ("notes", "decisions"), "tasks": "tasks"}, "section_weights": {"notes": 0.3}})
        self.assertEqual(svc._collections(("notes", F)), ("notes", "decisions"))
        self.assertEqual(svc._collections((F,)), ())
        self.assertEqual(svc._collections(("notes", "tasks", F, "journal")), ("notes", "decisions", "tasks"))   # journal is not in the override
        self.assertEqual((svc._section_weight("notes"), svc._section_weight("decisions"), svc._section_weight("tasks")), (0.3, 0.3, 0.9))
        shared = self.svc(cli)
        shared._rel = relevance.RelevanceFilter(config=dict(CFG, sections={"notes": ["wiki"]}), scorer=Scorer({}), log=LOG)
        self.assertEqual(shared._collections(("notes", "tasks")), ("wiki",))                                    # the key of relevance.json: the layout lim-docs and the lookup read too
        plain = self.svc(cli)
        self.assertEqual(plain._collections(("notes", "tasks", F, "journal")), ("notes", "tasks", "journal"))
        self.assertEqual(plain._collections(("unclear",)), ())
        self.assertEqual((plain._section_weight("notes"), plain._section_weight("owner"), plain._section_weight("archive"),
                          plain._section_weight("nope"), plain._section_weight("")), (1.0, 0.5, 0.4, 1.0, 1.0))

    def test_a_name_of_two_letters_is_a_search_word(self):
        """A short Latin name («jq», «rg») is often the only link between a question and its note; a one-letter word is not a
        token."""
        q = "what to use for the reports — jq or a script?"
        self.assertIn("jq", core.query_tokens(q))
        self.assertEqual((core.query_tokens("x and a"), core.query_tokens("agenda mcp")), ([], ["agenda", "mcp"]))
        self.assertEqual((core._fts_term("jq"), core._fts_any("jq")), ('"jq"', '"jq"'))        # a short word is matched exactly
        svc = self.svc(qmd_stub(self.home, "jq"))
        svc._seeds(q)
        calls = qmd_calls(self.home, "jq")
        self.assertIn(["search", '"jq"', "-c", "notes", "-n", "3"], calls)        # the stem alone reaches qmd as it is
        self.assertTrue(any(c[0] == "vsearch" and "jq" in c[1] for c in calls))


class Semantic(Store):
    """The paraphrase channel of the facts in Service._seeds: the best facts by cosine to the question from
    knn_para_min_cos — knn_para_top of them — become candidates with the weight of a hit on one word; the near channel
    (cos ≥ 0.6, the best 5) stays; in recall the reranker keeps them by the common floor of the seeds."""

    QUERY = "where to put the archive"            # shares no stem with any fact of the store: only the embeddings can reach them

    @staticmethod
    def blob(cos: float) -> bytes:
        """A unit vector at the cosine ``cos`` to the question vector [1, 0, 0], float32 as the store keeps them."""
        return struct.pack("<3f", cos, (1 - cos * cos) ** 0.5, 0.0)

    def svc(self, cli: str, settings=None, cosines=None) -> core.Service:
        s = super().svc(cli, settings)
        if cosines:
            c = s._vec_db(write=True)                                                # the plugin's own set of the facts' vectors (graph.db: fact_vectors)
            c.execute("delete from fact_vectors")
            for fid, cos in cosines.items():
                c.execute("insert or replace into fact_vectors values (?, 'embeddinggemma', 3, ?, ?, 'r1')", (fid, f"hash-{fid}", self.blob(cos)))
                s._nodes.setdefault(f"fact:{fid}", node("fact", f"fact {fid}"))
            c.commit()
            c.close()
        s._embed = lambda text: [1.0, 0.0, 0.0]
        s._last_embed = ("embeddinggemma", 3)                                       # as _embed leaves it: the set the facts are read from
        return s

    def test_the_best_facts_by_cosine_from_the_floor_are_candidates_with_the_weight_of_a_hit_on_one_word(self):
        cosines = {1: 0.55, 2: 0.45, 3: 0.41, 4: 0.39, 5: 0.30}
        svc = self.svc(qmd_stub(self.home, "para"), cosines=cosines)
        seeds, notes = svc._seeds(self.QUERY)
        self.assertEqual({n: round(w, 6) for n, w in seeds.items() if n.startswith("fact:")},
                         {f"fact:{fid}": round(svc._one_word_weight("facts_fts", r, core.FACTS_BY_WORDS), 6) for r, fid in enumerate((1, 2, 3))})
        self.assertEqual((round(seeds["fact:1"], 6), round(seeds["fact:2"], 6), round(seeds["fact:3"], 6)), (0.8, 0.765, 0.73))   # as a fact found by one stem
        self.assertNotIn("fact:4", seeds)                                            # 0.39: under the floor
        self.assertNotIn("fact:5", seeds)
        self.assertEqual([n for n in notes if "meaning" in n], ["meaning by paraphrase: 3 facts, best 0.55"])   # nothing near: the channel of the near meaning is silent
        one, notes = self.svc(qmd_stub(self.home, "para-top"), {"knn_para_top": 1}, cosines)._seeds(self.QUERY)
        self.assertEqual(({n for n in one if n.startswith("fact:")}, [n for n in notes if "meaning" in n]),
                         ({"fact:1"}, ["meaning by paraphrase: 1 facts, best 0.55"]))
        high, notes = self.svc(qmd_stub(self.home, "para-min"), {"knn_para_min_cos": 0.50}, cosines)._seeds(self.QUERY)
        self.assertEqual({n for n in high if n.startswith("fact:")}, {"fact:1"})    # 0.45 is under the raised floor
        off, notes = self.svc(qmd_stub(self.home, "para-off"), {"knn_para_top": 0}, cosines)._seeds(self.QUERY)
        self.assertEqual(({n for n in off if n.startswith("fact:")}, [n for n in notes if "meaning" in n]), (set(), []))   # 0: the channel is off

    def test_the_near_channel_stays_and_a_near_fact_of_the_triple_is_never_lowered(self):
        svc = self.svc(qmd_stub(self.home, "near"), cosines={1: 0.90, 2: 0.80, 3: 0.70, 4: 0.65, 5: 0.50})
        seeds, notes = svc._seeds(self.QUERY)
        self.assertEqual([round(seeds[n], 6) for n in ("fact:1", "fact:2", "fact:3", "fact:4")], [1.05, 0.765, 0.73, 0.3])   # 3·(cos − 0.55) where it is the greater; 0.3 = the fourth near fact beyond the triple
        self.assertNotIn("fact:5", seeds)                                           # the fifth by cosine: outside the triple
        self.assertEqual([n for n in notes if "meaning" in n], ["meaning: 4 facts, best 0.90"])   # the paraphrase channel adds nothing here
        mixed, notes = self.svc(qmd_stub(self.home, "near-mixed"), cosines={1: 0.90, 2: 0.50, 3: 0.45, 4: 0.42})._seeds(self.QUERY)
        self.assertEqual(([round(mixed[n], 6) for n in ("fact:1", "fact:2", "fact:3")], "fact:4" in mixed), ([1.05, 0.765, 0.73], False))
        self.assertEqual([n for n in notes if "meaning" in n], ["meaning: 1 facts, best 0.90", "meaning by paraphrase: 2 facts, best 0.50"])

    def test_a_crooked_value_of_the_paraphrase_settings_gives_the_default_and_a_note(self):
        """An empty or a non-numeric value of knn_para_min_cos must not break the recall, of knn_para_top — not turn the
        channel off silently: the default acts and the notes say it once."""
        cosines = {1: 0.55, 2: 0.45, 3: 0.41, 4: 0.39}
        for bad in ("", "abc"):
            seeds, notes = self.svc(qmd_stub(self.home, "bad-min-" + bad), {"knn_para_min_cos": bad}, cosines)._seeds(self.QUERY)
            self.assertEqual({n: round(w, 6) for n, w in seeds.items() if n.startswith("fact:")}, {"fact:1": 0.8, "fact:2": 0.765, "fact:3": 0.73})   # the default 0.40
            self.assertEqual([n for n in notes if "knn_para_min_cos" in n], [f"setting knn_para_min_cos is not a number ({bad!r}) — 0.4 acts"])
        seeds, notes = self.svc(qmd_stub(self.home, "bad-top"), {"knn_para_top": ""}, cosines)._seeds(self.QUERY)
        self.assertEqual(({n for n in seeds if n.startswith("fact:")}, [n for n in notes if "knn_para_top" in n]),
                         ({"fact:1", "fact:2", "fact:3"}, ["setting knn_para_top is not a number ('') — 3 acts"]))   # the default 3, not a silent off
        seeds, notes = self.svc(qmd_stub(self.home, "good-numbers"), {"knn_para_top": "1", "knn_para_min_cos": "0.5"}, cosines)._seeds(self.QUERY)
        self.assertEqual(({n for n in seeds if n.startswith("fact:")}, [n for n in notes if "setting" in n]), ({"fact:1"}, []))   # numbers as text are numbers

    def test_in_recall_the_paraphrase_candidates_pass_the_reranker_by_the_common_floor_of_the_seeds(self):
        svc = self.svc(qmd_stub(self.home, "para-rel"), cosines={1: 0.55, 2: 0.45, 3: 0.41})
        svc.ensure_fresh = lambda: False
        labels = [svc._nodes[n]["label"] for n in ("fact:1", "fact:2", "fact:3", "doc:notes/agenda.md", "doc:tasks/v.md")]
        svc._rel = relevance.RelevanceFilter(config=dict(CFG), scorer=Scorer(dict(zip(labels, (0.9, 0.5, 0.019, 0.0, 0.0)))), log=LOG)
        r = svc.recall(self.QUERY, limit=5)
        self.assertEqual(([n for _, n in r["seeds"]], r["relevance"], r["floors"]["seeds"]), (["fact:1", "fact:2"], {"fact:1": 0.9, "fact:2": 0.5}, 0.02))
        self.assertEqual(r["relevance_filter"], "on")                             # fact:3 — 0.019 under the floor of the seeds — is dropped as any fact found by words
        svc._rel = relevance.RelevanceFilter(config=dict(CFG), scorer=Scorer(RuntimeError("down")), log=LOG)
        r = svc.recall(self.QUERY, limit=5)
        self.assertEqual(([n for _, n in r["seeds"]][:3], r["relevance_filter"]), (["fact:1", "fact:2", "fact:3"], "unavailable"))   # without the reranker: unfiltered, said aloud
        self.assertIn("warning", r)


class FactVectors(unittest.TestCase):
    """The facts' vectors under the cloud pair (4096) and a local fallback (768): both sets live in the plugin's own table
    fact_vectors; a set is read by the model and the size of the question's vector alone; a rebuild builds the active set and
    maintains a started one; a missing key or a failure turns the Service to the local pair. The real home, the real key and
    the cloud are never reached: the key comes from os.environ alone (setUpModule), both endpoints are stubs."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="lim-core-vec-")
        self.addCleanup(self._tmp.cleanup)
        self.home = Path(self._tmp.name)
        c = sqlite3.connect(self.home / "memory_store.db")
        c.executescript(FACTS_DB + "create table fact_versions(fact_id integer, status text, src_origin text, valid_from text);"
                        "create table fact_entities(fact_id integer, entity_id integer);")
        for fid, text in FACT_ROWS + ((4, "Docker and redis: the images are built once a week again"),):   # 4 is near 2 by meaning: a knn edge
            c.execute("insert into facts values (?, ?, '2030-01-05')", (fid, text))
            c.execute("insert into facts_fts (rowid, content) values (?, ?)", (fid, text))
            c.execute("insert into fact_versions values (?, 'current', 'said', '2030-01-05')", (fid,))
        c.executemany("insert into entities values (?, ?)", ENTITIES)
        c.executemany("insert into entity_aliases values (?, ?)", ENTITY_ALIASES)
        c.commit()
        c.close()
        self.cloud = EmbedServer(4096)
        self.addCleanup(self.cloud.close)
        self.local = EmbedServer(768)
        self.addCleanup(self.local.close)

    def paths(self) -> dict:
        return {"facts_db": self.home / "memory_store.db", "state_db": self.home / "no-state.db", "qmd_index": self.home / "no-index.sqlite",
                "qmd_config": self.home / "no.yml", "graph_db": self.home / "graph.db"}

    def svc(self, key: str = "***", cloud: EmbedServer | None = None, **settings) -> core.Service:
        """A Service on the synthetic store with a dead qmd: the cloud pair is the stub ``cloud`` — the active one while ``key``
        is set — and the fallback pair is the stub ``local``. The key stays set for the life of the test (the last svc() wins)."""
        cloud = cloud or self.cloud
        patcher = mock.patch.dict(os.environ, {KEY: key})
        patcher.start()
        self.addCleanup(patcher.stop)
        return core.Service(settings={"cloud": True, "cloud_embedding_url": cloud.url, "qmd_cli": qmd_stub(self.home, "dead-" + self.id()[-12:], bm25=False, vector=False),
                                      "fallback_embedding_url": self.local.url, "fallback_embedding_model": LOCAL_MODEL, "fallback_embedding_dim": 768,
                                      **settings}, paths=self.paths())

    def rows(self, svc) -> list:
        c = svc._vec_db()
        try:
            return c.execute("select fact_id, model, dim from fact_vectors order by model, fact_id").fetchall()
        finally:
            c.close()

    def test_the_cloud_answers_4096_with_the_key_and_the_local_pair_768_without_it(self):
        svc = self.svc()
        self.assertEqual((svc.s["embedding_model"], svc.s["embedding_dim"]), ("qwen/qwen3-embedding-8b", 4096))
        v = svc._embed("a check of the link")
        self.assertEqual((len(v), round(sum(x * x for x in v), 3), svc._last_embed), (4096, 1.0, ("qwen/qwen3-embedding-8b", 4096)))
        path, headers, body = self.cloud.requests[0]
        self.assertEqual((path, body, headers["authorization"]),
                         ("/v1/embeddings", {"model": "qwen/qwen3-embedding-8b", "input": ["a check of the link"]}, "Bearer ***"))   # the router picks the provider
        pinned = self.svc(embed_provider_order=["vendor-a", "vendor-b"])
        pinned._embed("a check of the pin")
        self.assertEqual(self.cloud.requests[-1][2]["provider"], {"order": ["vendor-a"], "allow_fallbacks": False})   # one name, no fallback
        self.assertEqual(self.local.requests, [])                                    # the cloud answered: the local server is not asked
        plain = self.svc(key="")                                                     # no key: the cloud is not an embedder at all
        self.assertEqual((plain.s["embedding_model"], plain.s["embedding_dim"]), ("embeddinggemma", 768))
        v = plain._embed("a check of the link")
        self.assertEqual((len(v), plain._last_embed), (768, ("embeddinggemma", 768)))
        self.assertEqual(len(self.cloud.requests), 2)                                # still the two requests of before
        path, headers, body = self.local.requests[0]
        self.assertEqual((body, "authorization" in headers), ({"model": "embeddinggemma", "input": ["a check of the link"]}, False))

    def test_a_failure_of_the_cloud_falls_back_to_the_local_pair_and_pauses_the_cloud(self):
        down = EmbedServer(4096, status=500)
        self.addCleanup(down.close)
        svc = self.svc(cloud=down)
        v = svc._embed("a check")
        self.assertEqual((len(v), svc._last_embed, len(down.requests), len(self.local.requests)), (768, ("embeddinggemma", 768), 6, 1))   # the cloud is asked six times (three attempts, twice), then the local pair answers
        self.assertEqual(svc._embed_switched, "embeddinggemma")
        svc._embed("once more")
        self.assertEqual((len(down.requests), len(self.local.requests)), (6, 2))    # the cloud is left alone for a while
        self.assertEqual([e["kind"] for e in svc._embedders()], ["local"])
        self.assertEqual([e["kind"] for e in svc._embedders(paused=False)], ["cloud", "local"])   # a set asked for by name is tried now
        self.assertEqual(svc._embed_with({"kind": "cloud", "url": down.url, "model": "m", "headers": {}, "timeout": 6}, ["x"]), None)

    def test_an_answer_200_without_the_list_of_vectors_is_a_failure_of_the_cloud(self):
        """The cloud answers HTTP 200 with «data: null» (an object, a string): a failure of the cloud like any other — None, the
        cloud is paused, the local pair answers, and the recall of the question is marked degraded; never a TypeError out of the
        parsing. An empty list is a failure too (no vector for the text)."""
        answered = []

        class NoVectors(http.server.BaseHTTPRequestHandler):
            body = {"data": None}

            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                answered.append(self.body)
                out = json.dumps(self.body).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

            def log_message(self, *args):
                pass

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), NoVectors)
        threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        url = "http://127.0.0.1:%d/v1/embeddings" % srv.server_address[1]
        svc = self.svc(cloud=mock.Mock(url=url))
        emb = {"kind": "cloud", "url": url, "model": "m", "headers": {"Authorization": "Bearer x"}, "timeout": 6}
        for body, paused in (({"data": None}, True), ({"data": {}}, True), ({"data": "abc"}, True), ({"data": []}, False)):
            NoVectors.body = body
            svc._cloud_pause_until = 0.0
            self.assertEqual(svc._embed_with(emb, ["text"]), None)                 # no exception whatever the answer
            self.assertEqual(svc._cloud_pause_until > time.time(), paused)          # a non-list answer pauses the cloud like any failure; an empty list is «no vector for the text» as before
        NoVectors.body = {"data": [{"embedding": [0.1, 0.2]}]}
        svc._cloud_pause_until = 0.0
        self.assertEqual(svc._embed_with(emb, ["text"]), [[0.1, 0.2]])              # a list with a vector for the text is the vector
        self.assertEqual(svc._cloud_pause_until, 0.0)
        self.assertEqual(len(answered), 5)
        NoVectors.body = {"data": None}
        v = svc._embed("a check")                                                    # through _embed: the local pair answers
        self.assertEqual((len(v), svc._last_embed, svc._embed_switched), (768, ("embeddinggemma", 768), "embeddinggemma"))
        self.assertEqual(len(self.cloud.requests), 0)                                 # the cloud stub was not asked: the stand-in was
        self.assertGreater(svc._cloud_pause_until, time.time())                      # …and it is paused: the next question goes to the local pair at once
        self.assertEqual((len(answered), len(self.local.requests)), (7, 1))          # two asks for the first text (the retry), then the local pair
        svc._embed("once more")
        self.assertEqual((len(answered), len(self.local.requests)), (7, 2))          # the cloud is not asked again inside the pause

    def test_a_cut_answer_of_the_cloud_falls_back_to_the_local_pair_without_a_traceback(self):
        """The stub announces 100 bytes, sends 10 and closes — http.client raises IncompleteRead (an HTTPException: neither
        OSError nor ValueError). The cloud is a failure like any other: the local pair answers, the cloud is paused, nothing
        escapes to the recall."""
        requests = []

        class Cut(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                requests.append(self.path)
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", "100")             # a lie: 9 bytes follow
                self.end_headers()
                self.wfile.write(b'{"data": [')
                self.close_connection = True

            def log_message(self, *args):
                pass

        cut = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Cut)
        threading.Thread(target=cut.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True).start()
        self.addCleanup(cut.server_close)
        self.addCleanup(cut.shutdown)
        url = "http://127.0.0.1:%d/v1/embeddings" % cut.server_address[1]
        svc = self.svc(cloud=mock.Mock(url=url))
        v = svc._embed("a check")
        self.assertEqual((len(v), svc._last_embed), (768, ("embeddinggemma", 768)))     # the local pair answered
        self.assertGreater(svc._cloud_pause_until, time.time())                           # the cloud is paused
        self.assertEqual([e["kind"] for e in svc._embedders()], ["local"])
        self.assertEqual(svc._embed_with({"kind": "cloud", "url": url, "model": "m",
                                          "headers": {"Authorization": "Bearer x"}, "timeout": 6}, ["x"]), None)   # the branch itself
        self.assertEqual((len(requests), len(self.cloud.requests), len(self.local.requests)), (3, 0, 1))   # the cut answer twice (the retry), then the local pair

    def test_both_sets_are_stored_side_by_side_and_read_by_model_and_size_only(self):
        svc = self.svc()
        first = svc.reembed()
        self.assertEqual((first["model"], first["facts"], first["made"], first["kept"], first["dim"], first["error"]),
                         ("qwen/qwen3-embedding-8b", 4, 4, 0, 4096, None))
        again = svc.reembed()
        self.assertEqual((again["made"], again["kept"], len(self.cloud.requests)), (0, 4, 1))   # one batch; the text did not change: nothing is asked again
        local = svc.reembed(model="embeddinggemma")
        self.assertEqual((local["model"], local["made"], local["dim"]), ("embeddinggemma", 4, 768))
        cloud_rows = [(fid, "qwen/qwen3-embedding-8b", 4096) for fid in (1, 2, 3, 4)]
        self.assertEqual(self.rows(svc), [(fid, "embeddinggemma", 768) for fid in (1, 2, 3, 4)] + cloud_rows)
        cloud = svc._fact_vectors(None, "qwen/qwen3-embedding-8b", 4096)
        self.assertEqual((sorted(cloud), {len(v) for v in cloud.values()}), ([1, 2, 3, 4], {4096}))
        self.assertEqual((svc._fact_vectors(None, "qwen/qwen3-embedding-8b", 768), svc._fact_vectors(None, "embeddinggemma", 4096)), ({}, {}))
        self.assertEqual(sorted(svc._fact_vectors(None, "embeddinggemma", 768)), [1, 2, 3, 4])
        self.assertEqual((svc._fact_vectors(None, None, 4096), svc._fact_vectors(None, "no-such-model", 4096)), ({}, {}))
        self.assertEqual(svc.reembed(force=True)["made"], 4)                           # force: every fact again, under the active model alone
        self.assertEqual((len(self.cloud.requests), len(self.local.requests)), (2, 1))
        self.assertEqual(svc.reembed(model="qwen/qwen3-embedding-8b")["made"], 0)

    def test_without_the_key_the_cloud_stub_is_never_asked_by_the_rebuild(self):
        """No key: the active pair is the local one end to end — the counter of the cloud stub stays empty through a
        recalculation and a rebuild, the vectors of the graph are the local ones."""
        plain = self.svc(key="")
        plain.reembed()
        info = plain.rebuild()
        self.assertEqual((info["embedding_model"], info["fact_vectors"], self.cloud.requests, len(self.local.requests)),
                         ("embeddinggemma", 4, [], 1))

    def test_without_the_key_the_cloud_set_is_not_made_and_the_error_names_it(self):
        plain = self.svc(key="")
        r = plain.reembed(model="qwen/qwen3-embedding-8b")
        self.assertEqual((r["facts"], r["made"], r["failed"], r["error"]), (4, 0, 4, "embedder unavailable: no key for the cloud pair"))
        self.assertEqual((self.cloud.requests, self.local.requests), ([], []))
        self.assertEqual(self.rows(plain), [])

    def test_a_changed_text_is_made_again_and_a_gone_fact_loses_its_row(self):
        svc = self.svc()
        svc.reembed()
        c = sqlite3.connect(self.home / "memory_store.db")
        c.execute("update facts set content = 'The Calendar export is dropped' where fact_id = 1")
        c.execute("delete from fact_versions where fact_id = 3")                      # ended: history, not a fact to recall
        c.commit()
        c.close()
        r = svc.reembed()
        self.assertEqual((r["facts"], r["made"], r["kept"]), (3, 1, 2))
        self.assertEqual([fid for fid, m, d in self.rows(svc) if m.startswith("qwen")], [1, 2, 4])
        self.assertEqual((len(self.cloud.requests), self.cloud.requests[-1][2]["input"]), (2, ["The Calendar export is dropped"]))

    def test_rebuild_builds_the_active_set_and_maintains_a_started_one(self):
        svc = self.svc()
        info = svc.rebuild()
        self.assertEqual((info["embedding_model"], info["fact_vectors"], info["facts"]), (None, 0, 4))   # nothing has started: a rebuild does not start the cloud set
        self.assertEqual((self.cloud.requests, self.local.requests), ([], []))
        svc.reembed()
        c = sqlite3.connect(self.home / "memory_store.db")
        c.execute("insert into facts values (5, 'Docker and redis: the images are built once a week, this week too', '2030-01-05')")
        c.execute("insert into fact_versions values (5, 'current', 'said', '2030-01-05')")
        c.commit()
        c.close()
        info = svc.rebuild()
        self.assertEqual((info["embedding_model"], info["fact_vectors"], info["facts"]), ("qwen/qwen3-embedding-8b", 5, 5))
        self.assertEqual(len(self.cloud.requests), 2)                                 # the started set is completed: the new fact alone
        knn = {(a, b) for a, outs in svc._adj.items() for b, rel, _w in outs if rel == "knn"}
        self.assertIn(("fact:2", "fact:4"), knn)                                      # near by meaning under the cloud model
        self.assertEqual([m for m, d in svc._vec_db().execute("select distinct model, dim from fact_vectors")], ["qwen/qwen3-embedding-8b"])
        plain = self.svc(key="")                                                      # no key: the local pair; the local set has not started either
        info = plain.rebuild()
        self.assertEqual((info["embedding_model"], info["fact_vectors"]), (None, 0))
        plain.reembed()
        info = plain.rebuild()
        self.assertEqual((info["embedding_model"], info["fact_vectors"]), ("embeddinggemma", 5))
        self.assertEqual(len(self.rows(plain)), 10)                                   # both sets side by side: five cloud rows and five local ones
        self.assertEqual(len(self.local.requests), 1)

    def test_the_local_set_takes_the_vectors_of_the_facts_store_and_the_seeds_never_mix_the_sizes(self):
        """The facts store (holographic) holds vectors of the local model: they stand for the local set — a copy into the
        plugin's table, no call. In _seeds the question is compared with the set of its own model and size alone."""
        c = sqlite3.connect(self.home / "memory_store.db")
        for fid, text in FACT_ROWS:
            vec = self.local.vector(text)
            c.execute("insert into fact_embeddings values (?, 'http://127.0.0.1:9999/v1/embeddinggemma', ?, ?, 'r1', '2030-01-05')",
                      (fid, core._text_hash(text), struct.pack("<768f", *vec)))
        c.commit()
        c.close()
        plain = self.svc(key="")
        self.assertEqual((plain.s["embedding_model"], sorted(plain._fact_vectors(sqlite3.connect(self.home / "memory_store.db"), "embeddinggemma", 768))),
                         ("embeddinggemma", [1, 2, 3]))                              # read time: the rows of the store are the set until the plugin has its own
        r = plain.reembed()
        self.assertEqual((r["facts"], r["adopted"], r["made"], r["dim"], len(self.local.requests)), (4, 3, 1, 768, 1))
        self.assertEqual(len(self.rows(plain)), 4)
        svc = self.svc()                                                              # the cloud active; both sets in the table, another size under the same model too
        c = svc._vec_db(write=True)
        c.execute("insert or replace into fact_vectors values (1, 'qwen/qwen3-embedding-8b', 4096, 'h1', ?, 'r1')", (core._blob([0.5, 0.87] + [0.0] * 4094),))
        c.execute("insert or replace into fact_vectors values (2, 'embeddinggemma', 768, 'h2', ?, 'r1')", (core._blob([0.9, 0.44] + [0.0] * 766),))
        c.execute("insert or replace into fact_vectors values (3, 'qwen/qwen3-embedding-8b', 100, 'h3', ?, 'r1')", (core._blob([0.99, 0.1] + [0.0] * 98),))
        c.commit()
        c.close()
        svc._nodes = {f"fact:{fid}": node("fact", text) for fid, text in FACT_ROWS}
        svc._embed = lambda text: [1.0] + [0.0] * 4095
        svc._last_embed = ("qwen/qwen3-embedding-8b", 4096)
        seeds, notes = svc._seeds("where to put the archive")
        self.assertEqual({n: round(w, 6) for n, w in seeds.items() if n.startswith("fact:")}, {"fact:1": 0.8})   # the cloud row alone: 0.5 by cosine, the first of the triple
        self.assertIn("meaning by paraphrase: 1 facts, best 0.50", notes)
        svc._embed = lambda text: [1.0] + [0.0] * 767
        svc._last_embed = ("embeddinggemma", 768)
        seeds, notes = svc._seeds("where to put the archive")
        self.assertEqual({n for n in seeds if n.startswith("fact:")}, {"fact:2"})     # the local row alone; the cloud rows are of another size

    def test_the_notes_name_the_unbuilt_set_and_the_embedders_that_did_not_answer(self):
        svc = self.svc()
        svc._nodes = {f"fact:{fid}": node("fact", text) for fid, text in FACT_ROWS}
        svc._embed = lambda text: [1.0] + [0.0] * 4095
        svc._last_embed = ("qwen/qwen3-embedding-8b", 4096)
        _, notes = svc._seeds("where to put the archive")
        self.assertEqual([n for n in notes if "are not built" in n], ["fact vectors (qwen/qwen3-embedding-8b) are not built: run reembed"])
        svc._embed = lambda text: None
        svc._last_embed = None
        _, notes = svc._seeds("where to put the archive")
        self.assertEqual([n for n in notes if "meaning search unavailable" in n],
                         ["meaning search unavailable: no answer from qwen/qwen3-embedding-8b, embeddinggemma — word search only"])

    def test_the_cloud_alone_and_the_vectors_of_the_facts_store_without_an_embedder(self):
        """No local pair is named: a cloud that is down leaves the words, said aloud, and nothing local is called. Without any
        embedder the graph still takes the vectors the facts store holds: the edges between the facts need no call."""
        down = EmbedServer(4096, status=500)
        self.addCleanup(down.close)
        svc = self.svc(cloud=down, fallback_embedding_url="", fallback_embedding_model="")
        self.assertIsNone(svc._embed("a check"))
        self.assertEqual((svc._embedders(), len(self.local.requests)), ([], 0))      # the cloud is paused, there is nobody else
        _, notes = svc._seeds("where to put the archive")
        self.assertIn("meaning search unavailable: no answer from qwen/qwen3-embedding-8b — word search only", notes)
        c = sqlite3.connect(self.home / "memory_store.db")
        for fid, text in c.execute("select fact_id, content from facts").fetchall():
            c.execute("insert into fact_embeddings values (?, 'http://127.0.0.1:9999/v1/some-model', ?, ?, 'r1', '2030-01-05')",
                      (fid, core._text_hash(text), struct.pack("<768f", *self.local.vector(text))))
        c.commit()
        c.close()
        bare = self.svc(key="", fallback_embedding_url="", fallback_embedding_model="")
        info = bare.rebuild()
        self.assertEqual((info["embedding_model"], info["fact_vectors"]), ("some-model", 4))
        self.assertIn(("fact:2", "fact:4"), {(a, b) for a, outs in bare._adj.items() for b, rel, _w in outs if rel == "knn"})
        self.assertIsNone(bare._vec_db())                                             # no set of vectors of its own is begun
        self.assertEqual((len(self.local.requests), bare.reembed()["error"]), (0, "no embedder is configured"))


class LongDocument(Store):
    """A document longer than DOC_CHARS that the vector channel found is scored by its chunk in the full channel (Service.recall →
    _recall_texts), as in limgraph.docs.lookup; a short document — by the head as before; the status — from the head."""

    HEAD = "general words on the stack " * 60                                         # longer than DOC_CHARS: the place of the hit lies deeper than the head
    CHUNK = "deep in the document lies the answer on the weekly digest"
    TITLE = "The memory stack"

    def svc_chunk(self, name: str, body: str, snippet: bool = True, vectors: list | None = None) -> core.Service:
        """A Service over a synthetic qmd index with one document, system/README.md, whose body is ``body``; the stub qmd finds it by
        the vector channel alone — with its chunk, or without a snippet; ``vectors`` — where the chunks of the document start in its
        body (the table content_vectors of qmd), absent — an index without it."""
        hit = {"file": "qmd://system/README.md", "title": self.TITLE, "score": 0.8}
        if snippet:
            hit["snippet"] = "@@ -40,6 @@ (9 before, 19 after)\n" + self.CHUNK
        svc = self.svc(chunk_stub(self.home, name, hit))
        p = self.home / (name + ".sqlite")
        c = sqlite3.connect(p)
        c.executescript("create table documents(collection text, path text, title text, hash text, active integer);"
                        "create table content(hash text, content text);")
        c.execute("insert into documents values ('system', 'README.md', ?, 'h1', 1)", (self.TITLE,))
        c.execute("insert into content values ('h1', ?)", (body,))
        if vectors is not None:
            c.execute("create table content_vectors(hash text not null, seq integer not null, pos integer not null, primary key (hash, seq))")
            c.executemany("insert into content_vectors values ('h1', ?, ?)", list(enumerate(vectors)))
        c.commit()
        c.close()
        svc.p["qmd_index"] = p
        svc._nodes["doc:system/README.md"] = doc("doc:system/README.md", self.TITLE)
        svc.ensure_fresh = lambda: False
        return svc

    @staticmethod
    def by_chunk(seen: dict):
        """A stand-in reranker that answers by the chunk — and remembers every text it was given, by title."""
        class ByChunk:
            def score(self, query, texts):
                seen.update({t.partition("\n")[0]: t for t in texts})
                return [0.9 if LongDocument.CHUNK in t else 0.0 for t in texts]
        return ByChunk()

    def test_the_chunk_acts_in_the_sections_of_the_filter_alone(self):
        """The sections of the chunk are those of the relevance filter of the recall — the same key as in limgraph.docs.lookup:
        a document of a section outside chunk_sections is scored by its head even with a chunk in hand, inside — by the chunk."""
        seen: dict = {}
        svc = self.svc_chunk("sections", self.HEAD)
        svc._rel = relevance.RelevanceFilter(config=dict(CFG, chunk_sections=["journal"]), scorer=self.by_chunk(seen), log=LOG)
        svc.recall("what about the phone", limit=5)
        self.assertEqual(seen, {self.TITLE: (self.TITLE + "\n" + self.HEAD[:core.doclib.DOC_CHARS]).strip()})   # system/ is outside: the head, the chunk is not used
        seen.clear()
        svc._rel = relevance.RelevanceFilter(config=dict(CFG, chunk_sections=["system", "journal"]), scorer=self.by_chunk(seen), log=LOG)
        svc.recall("what about the phone", limit=5)
        self.assertEqual(seen, {self.TITLE: self.TITLE + "\n" + self.CHUNK})                         # inside the sections: by the chunk

    def test_a_long_document_is_scored_by_its_chunk_a_short_one_by_the_head_the_status_by_the_head(self):
        seen: dict = {}
        long = self.svc_chunk("long", self.HEAD)
        long._rel = relevance.RelevanceFilter(config=dict(CFG), scorer=self.by_chunk(seen), log=LOG)
        r = long.recall("what about the phone", limit=5)
        self.assertEqual(long._chunks, {"system/README.md": self.CHUNK})            # the chunk of the vector search reached the Service
        self.assertEqual(seen, {self.TITLE: self.TITLE + "\n" + self.CHUNK})        # the reranker read title + the chunk, not the head
        self.assertEqual(([n for _, n in r["seeds"]], r["relevance"]), (["doc:system/README.md"], {"doc:system/README.md": 0.9}))
        seen.clear()
        short = self.svc_chunk("short", "a short body")
        short._rel = relevance.RelevanceFilter(config=dict(CFG), scorer=self.by_chunk(seen), log=LOG)
        r = short.recall("what about the phone", limit=5)
        self.assertEqual(seen, {self.TITLE: self.TITLE + "\na short body"})        # a short document: the head as before, the chunk is not used
        self.assertEqual((r["seeds"], r["nothing_found"]), ([], True))             # 0.0 by the head: under the floor of the documents
        seen.clear()
        nochunk = self.svc_chunk("nochunk", self.HEAD, snippet=False)
        nochunk._rel = relevance.RelevanceFilter(config=dict(CFG), scorer=self.by_chunk(seen), log=LOG)
        r = nochunk.recall("what about the phone", limit=5)
        self.assertEqual((nochunk._chunks, self.CHUNK in seen[self.TITLE], len(seen[self.TITLE]) <= len(self.TITLE) + 1 + 600),
                         ({}, False, True))                                         # no chunk: the first DOC_CHARS characters, as before
        self.assertEqual((r["seeds"], r["nothing_found"]), ([], True))
        seen.clear()
        retired = self.svc_chunk("retired", "Status: no longer valid\n" + self.HEAD)
        retired._rel = relevance.RelevanceFilter(config=dict(CFG), scorer=self.by_chunk(seen), log=LOG)
        r = retired.recall("what about the phone", limit=5)
        self.assertIn(self.CHUNK, seen[self.TITLE])                                # scored by the chunk…
        self.assertEqual((r["seeds"], r["nothing_found"], [(x["node"], x["relevance"]) for x in r["retired"]]),
                         ([], True, [("doc:system/README.md", 0.9)]))              # …and retired by the head: never a «found»
        seen.clear()
        full = self.svc_chunk("full", self.HEAD, snippet=False, vectors=[0])  # no snippet and no positions beyond the first: the head, as ever
        full._rel = relevance.RelevanceFilter(config=dict(CFG), scorer=self.by_chunk(seen), log=LOG)
        r = full.recall("what about the phone", limit=5)
        self.assertEqual(seen, {self.TITLE: (self.TITLE + "\n" + self.HEAD[:core.doclib.DOC_CHARS]).strip()})

    def test_a_long_document_is_scored_by_the_full_chunk_of_the_index_that_holds_the_window_of_the_vector_search(self):
        """The vector search prints a window of a chunk; the reranker reads the whole chunk of the index the window lies in:
        the window alone often lacks the words of the answer."""
        seen: dict = {}
        advice = "### The weekly digest\n" + self.CHUNK + ". " + "The digest comes out on Fridays: the readers pick the articles of it. " * 20
        tail = " ".join(f"After the digest comes the review of line number {i}." for i in range(40))
        whole = self.svc_chunk("whole", self.HEAD + advice + tail, vectors=[0, len(self.HEAD), len(self.HEAD) + len(advice)])
        whole._rel = relevance.RelevanceFilter(config=dict(CFG), scorer=self.by_chunk(seen), log=LOG)
        r = whole.recall("what about the phone", limit=5)
        self.assertEqual(seen, {self.TITLE: self.TITLE + "\n" + advice.strip()})   # the reranker read the whole second chunk, not the one-line window of it
        self.assertEqual(([n for _, n in r["seeds"]], r["relevance"]), (["doc:system/README.md"], {"doc:system/README.md": 0.9}))


class Recall(unittest.TestCase):
    """Service.recall: the prior of a document × the weight of its section, the diversification of the results by folder,
    the floor qmd_short for the documents of notes under a short question, the expanded question as a variant."""

    N, P, T, S = "doc:notes/a.md", "doc:owner/p.md", "doc:tasks/t.md", "doc:sources/pkg/s.md"

    def test_the_prior_of_a_document_is_multiplied_by_the_weight_of_its_section(self):
        nodes = {self.N: doc(self.N, self.N), self.P: doc(self.P, self.P), self.T: doc(self.T, self.T), self.S: doc(self.S, self.S),
                 "fact:1": node("fact", "fact:1"), "ent:1": node("entity", "ent:1")}
        rank = {self.N: 0.1, self.P: 0.1, self.T: 0.1, self.S: 0.1, "fact:1": 0.1}
        scores = {n: 0.9 for n in rank}
        svc = service(nodes, {"ent:1": 0.5}, rank, scores)
        r = svc.recall("a question about the memory and the notes", limit=8)
        got = {x["node"]: x["score"] for x in r["results"]}
        self.assertEqual(got, {"fact:1": 0.13, self.N: 0.08, self.T: 0.072, self.P: 0.04, self.S: 0.032})   # 0.8 × 1.0 / 0.9 / 0.5 / 0.4
        self.assertEqual([x["node"] for x in r["results"]], ["fact:1", self.N, self.T, self.P, self.S])
        self.assertTrue(all(x["relevance"] == 0.9 for x in r["results"]))            # the floor is not the weight
        svc = service(nodes, {"ent:1": 0.5}, rank, scores, {"section_weights": {"notes": 0.4, "owner": 1.0}})
        got = {x["node"]: x["score"] for x in svc.recall("a question about the memory and the notes", limit=8)["results"]}
        self.assertEqual((got[self.N], got[self.P], got[self.S]), (0.032, 0.08, 0.032))
        svc = service(nodes, {"ent:1": 0.5}, rank, scores, {"section_weights": {"notes": "a lot"}})
        self.assertEqual({x["node"]: x["score"] for x in svc.recall("what about the phone", limit=8)["results"]}[self.N], 0.08)   # not a number: 1.0

    def test_no_more_than_per_folder_documents_of_one_folder_in_the_results(self):
        a, b, c, d = "doc:notes/topic/a.md", "doc:notes/topic/b.md", "doc:notes/topic/c.md", "doc:notes/other/d.md"
        e = "doc:research/topic/x/y.md"
        nodes = {n: doc(n, n) for n in (a, b, c, d, e)}
        rank = {a: 0.14, b: 0.13, c: 0.12, d: 0.11, e: 0.10}
        scores = {n: 0.9 for n in rank}
        svc = service(nodes, {}, rank, scores)
        r = svc.recall("a question about the memory and the notes", limit=5)
        self.assertEqual([x["node"] for x in r["results"]], [a, b, d, e])              # c freed its place to d
        self.assertEqual(len(svc._rel.scorer.calls), 1)
        self.assertEqual([x["relevance"] for x in r["results"]], [0.9] * 4)
        off = service(nodes, {}, rank, scores, {"per_folder": 0})
        self.assertEqual([x["node"] for x in off.recall("a question about the memory and the notes", limit=5)["results"]], [a, b, c, d, e])
        one = service(nodes, {}, rank, scores, {"per_folder": 1})
        self.assertEqual([x["node"] for x in one.recall("a question about the memory and the notes", limit=5)["results"]], [a, d, e])
        two = service(nodes, {}, rank, scores, {"per_folder": 2})
        self.assertEqual([x["node"] for x in two.recall("a question about the memory and the notes", limit=3)["results"]], [a, b, d])   # the cut after the diversification
        # a file in the root of its collection has no folder and is not limited; seeds are not diversified
        root = "doc:notes/r.md"
        nodes[root] = doc(root, root)
        svc = service(nodes, {a: 0.9}, {**rank, root: 0.15}, scores)
        r = svc.recall("a question about the memory and the notes", limit=5)
        self.assertEqual([x["node"] for x in r["results"]], [root, b, c, d, e])
        self.assertEqual([n for _, n in r["seeds"]], [a])

    def test_a_short_question_lowers_the_floor_for_the_documents_of_notes_only(self):
        nodes = {self.N: doc(self.N, self.N), self.T: doc(self.T, self.T)}
        scores = {self.N: 0.27, self.T: 0.27}
        svc = service(nodes, {}, {self.N: 0.1, self.T: 0.1}, scores)
        short = svc.recall("agenda?", limit=5)
        self.assertEqual([x["node"] for x in short["results"]], [self.N])               # 0.27 ≥ qmd_short 0.25; the tasks document — by 0.30
        self.assertEqual(short["floors"]["qmd_short"], 0.25)
        text = core.render_recall(short, svc)
        self.assertIn("floors: seeds 0.02, graph 0.03, documents 0.30, sessions 0.30, documents (short question) 0.25", text)
        self.assertEqual(svc.recall("when do we come back to the agenda?", limit=5)["results"], [])                 # a longer question: 0.30
        self.assertEqual([x["node"] for x in svc.recall("agenda — stop", limit=5)["results"]], [self.N])   # two words: short
        self.assertEqual(service(nodes, {}, {self.N: 0.1, self.T: 0.1}, scores).recall("agenda?", limit=5)["results"], short["results"])

    def test_the_expanded_question_is_scored_as_a_variant_of_the_question(self):
        q = "which linters run in your editor?"
        expanded = q + " ruff pylint"

        class Variant:
            def __init__(self):
                self.calls = []

            def score(self, query, texts):
                self.calls.append(query)
                return [0.9 if query == expanded else 0.1 for _ in texts]

        nodes = {self.N: doc(self.N, self.N)}
        svc = service(nodes, {}, {self.N: 0.1}, {})
        scorer = Variant()
        svc._rel = relevance.RelevanceFilter(config=dict(CFG), scorer=scorer, log=LOG)
        svc._seeds = lambda text: (setattr(svc, "_expanded", (text, expanded)) or ({"ent:0": 0.5}, []))   # the expansion as _seeds leaves it
        r = svc.recall(q, limit=5)
        self.assertEqual([x["node"] for x in r["results"]], [self.N])                 # 0.9 by the expanded question
        self.assertEqual(scorer.calls, [q, expanded])
        self.assertEqual(r["relevance"], {"ent:0": None})                             # the entity is not scored; the results carry their own
        self.assertEqual([x["relevance"] for x in r["results"]], [0.9])
        svc2 = service(nodes, {}, {self.N: 0.1}, {})
        svc2._expanded = (q, q)
        svc2._rel = relevance.RelevanceFilter(config=dict(CFG), scorer=Variant(), log=LOG)
        self.assertEqual(svc2.recall(q, limit=5)["results"], [])                        # without an expansion: one ask, 0.1
        self.assertEqual(svc2._rel.scorer.calls, [q])


class Determinism(Store):
    """Determinism of the recall: one question gives one pool and one output under one set of answers, whatever the hash seed.
    What could move them silently is a change of scale: one failure of the cloud of the embeddings would send that question —
    and every question of the next CLOUD_PAUSE seconds — to the local model, whose vectors rank the facts differently. So a
    single failure is asked once more, and a real switch is said aloud."""

    NOTE = ("meaning seeds: the vector of the question was made by the local model embeddinggemma — the cloud of the embeddings did not "
            "answer, the paraphrases are on the local scale")

    def svc_det(self, cloud: EmbedServer, local: EmbedServer, name: str = "det") -> core.Service:
        """A Service of the stub store whose embedders are two stub endpoints — the cloud pair and the local one — and whose
        reranker is a stand-in; nothing is rebuilt, nothing is asked outside this machine."""
        svc = self.svc(qmd_stub(self.home, name))
        del svc._embed                                             # the method of the class again: the stubs answer through it
        svc.ensure_fresh = lambda: False
        svc._embedders = lambda paused=True: [
            {"kind": "cloud", "url": cloud.url, "model": core.CLOUD_EMBEDDING["model"], "dim": cloud.dim, "headers": {}, "timeout": 6},
            {"kind": "local", "url": local.url, "model": LOCAL_MODEL, "dim": local.dim, "headers": {}, "timeout": 6}]
        svc._rel = relevance.RelevanceFilter(config=dict(CFG), scorer=Scorer(defaultdict(float)), log=LOG)
        return svc

    def test_the_hash_seed_changes_neither_the_regex_of_the_mentions_nor_the_order_of_the_pool(self):
        code = r'''
import json, sys
sys.path.insert(0, sys.argv[1])
from limgraph import core
entities = {7: ["redis", "Redis Server", "orion"], 3: ["Docker", "docker-compose", "Podman"], 12: ["vega", "vegas", "V.EGA"], 5: ["Orion", "Lyra"]}
rx, groups = core.Service._mentions_regex(entities)
order = ["fact:%d" % i for i in range(1, 40)][::-1] + ["doc:a/%d.md" % i for i in range(5)][::-1]
print(json.dumps([rx.pattern, sorted(groups.items()), core.query_tokens("which linters run in the editor and qmd"),
                  core._quota_pool(order, lambda n: "doc" if n.startswith("doc:") else "fact")], ensure_ascii=False))
'''
        outs = set()
        for seed in ("0", "1", "2", "12345", "random"):
            p = subprocess.run([sys.executable, "-c", code, str(Path(core.__file__).resolve().parent.parent)],
                               env=dict(os.environ, PYTHONHASHSEED=seed), capture_output=True, text=True, timeout=120)
            self.assertEqual(p.returncode, 0, p.stderr)
            outs.add(p.stdout)
        self.assertEqual(len(outs), 1, outs)                        # the alternation of equal-length names never depends on the hashes

    def test_equal_weights_are_ordered_by_the_identifier(self):
        nodes = {n: node("fact", n) for n in ("fact:9", "fact:10", "fact:2")}
        nodes.update({n: doc(n, n) for n in ("doc:b.md", "doc:a.md")})
        svc = service(nodes, {n: 0.8 for n in nodes}, {}, defaultdict(float))
        svc.recall("what about the phone", limit=8)
        self.assertEqual(svc._rel.scorer.calls[0][1], ["doc:a.md", "doc:b.md", "fact:10", "fact:2", "fact:9"])

    def test_the_same_question_twice_is_one_and_the_same_pool_and_output(self):
        cloud, local = EmbedServer(4096), EmbedServer(768)
        self.addCleanup(cloud.close)
        self.addCleanup(local.close)
        svc = self.svc_det(cloud, local)
        first = svc.recall("what did I decide about the agenda?", limit=5)
        second = svc.recall("what did I decide about the agenda?", limit=5)
        self.assertEqual(svc._rel.scorer.calls[0][1], svc._rel.scorer.calls[1][1])     # one pool, in one order
        self.assertEqual(first, second)
        self.assertEqual((len(cloud.requests), svc._degraded), (1, []))                 # the vector of the question is made once
        other = self.svc_det(cloud, local)                                                # another process: the nodes come in another order
        other._nodes = dict(reversed(list(other._nodes.items())))
        again = other.recall("what did I decide about the agenda?", limit=5)
        self.assertEqual(other._rel.scorer.calls[0][1], svc._rel.scorer.calls[0][1])
        self.assertEqual(again["seeds"], first["seeds"])
        self.assertEqual([x["node"] for x in again["results"]], [x["node"] for x in first["results"]])

    def test_one_failure_of_the_cloud_is_asked_once_more_and_the_question_keeps_its_scale(self):
        cloud, local = EmbedServer(4096, fail_first=1), EmbedServer(768)              # one blip, then the cloud answers
        self.addCleanup(cloud.close)
        self.addCleanup(local.close)
        svc = self.svc_det(cloud, local)
        seeds, notes = svc._seeds("what did I decide about the agenda?")
        self.assertEqual((len(cloud.requests), len(local.requests), svc._embed_switched, svc._last_embed[0]), (2, 0, None, core.CLOUD_EMBEDDING["model"]))
        self.assertNotIn(self.NOTE, notes)
        self.assertEqual(svc._degraded, [])

    def test_a_real_outage_switches_the_scale_said_aloud_and_the_question_keeps_its_vector(self):
        cloud, local = EmbedServer(4096, status=503), EmbedServer(768)                # the cloud is down
        self.addCleanup(cloud.close)
        self.addCleanup(local.close)
        svc = self.svc_det(cloud, local)
        with self.assertLogs("lim-graph", level="WARNING") as logged:
            r = svc.recall("what did I decide about the agenda?", limit=5)
        self.assertEqual((len(cloud.requests), len(local.requests)), (6, 1))          # three attempts, asked twice, then the local pair
        self.assertEqual((svc._embed_switched, svc._last_embed), ("embeddinggemma", ("embeddinggemma", 768)))
        self.assertEqual(svc._degraded, [self.NOTE])
        self.assertIn(self.NOTE, r["notes"])
        self.assertEqual(r["degraded"], [self.NOTE])
        self.assertIn("WARNING (the search works partially): " + self.NOTE, core.render_recall(r, svc))
        self.assertTrue(any(self.NOTE in line for line in logged.output))
        self.assertNotIn("meaning search unavailable", " ".join(r["notes"]))                  # the wording of a channel that did not answer at all
        svc.recall("what did I decide about the agenda?", limit=5)
        self.assertEqual((len(cloud.requests), len(local.requests), svc._degraded), (6, 1, [self.NOTE]))   # the same question: its vector is kept on the scale it was made, and it is said again
        svc._seeds("when do we come back to the agenda?")                                        # another question inside the pause: the local pair, on the same scale
        self.assertEqual((len(cloud.requests), len(local.requests), svc._last_embed), (6, 2, ("embeddinggemma", 768)))
        down = EmbedServer(4096, fail_first=6)                                           # another process, another cloud: down for the first six asks (three attempts, asked twice), then it answers
        self.addCleanup(down.close)
        svc = self.svc_det(down, local, name="det2")
        svc._seeds("what did I decide about the agenda?")
        self.assertEqual((len(down.requests), len(local.requests), svc._last_embed[0]), (6, 3, "embeddinggemma"))
        svc._cloud_pause_until = 0.0                                                     # the pause is over: the cloud is asked again and the scale is the cloud one
        svc._seeds("what did I decide about the agenda?")
        self.assertEqual((len(down.requests), len(local.requests), svc._last_embed[0], svc._embed_switched, svc._degraded),
                         (7, 3, core.CLOUD_EMBEDDING["model"], None, []))

    def test_an_answer_200_with_data_null_degrades_the_recall_and_pauses_the_cloud(self):
        """The whole path: the cloud answers HTTP 200 with «data: null». The recall answers — on the local scale, with the note
        of the degradation — and the cloud is paused like after any failure."""
        answered = []

        class NoVectors(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                answered.append(1)
                out = b'{"data": null}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

            def log_message(self, *args):
                pass

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), NoVectors)
        threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        local = EmbedServer(768)
        self.addCleanup(local.close)
        svc = self.svc_det(mock.Mock(url="http://127.0.0.1:%d/v1/embeddings" % srv.server_address[1], dim=4096), local, name="null-data")
        with self.assertLogs("lim-graph", level="WARNING"):
            r = svc.recall("what did I decide about the agenda?", limit=5)
        self.assertEqual((r["degraded"], svc._embed_switched, svc._last_embed), ([self.NOTE], "embeddinggemma", ("embeddinggemma", 768)))
        self.assertIn(self.NOTE, r["notes"])
        self.assertEqual((len(answered), len(local.requests)), (2, 1))                # the cloud asked twice (the retry of one failure), then the local pair
        self.assertGreater(svc._cloud_pause_until, time.time())
        svc.recall("what did I decide about the agenda?", limit=5)
        self.assertEqual((len(answered), len(local.requests), r["degraded"]), (2, 1, [self.NOTE]))   # the pause holds; the answer is the same

    def test_the_whole_recall_is_one_and_the_same_under_any_hash_seed(self):
        """One and the same question under PYTHONHASHSEED 0, 1, 2 and random, and twice in one process: one pool in one order
        and one output. The world is full of equal weights — twenty-four facts by one word (0.80 and 0.765), six documents
        (0.60), three sessions (0.50) and a graph of two equal ranks — and the seeds, the nodes and the ranks are given in the
        order opposite to the identifiers, so that the order of insertion and the order by the identifier disagree: every place
        where a set or a dict could decide by the order of its hashes is taken here, from the seeds to the output."""
        code = r'''
import json, sys
from collections import defaultdict
sys.path.insert(0, sys.argv[1])
import test_core as T
from limgraph import relevance

class Scorer:
    keep = {"fact 1", "fact 2", "document 0", "fact 39"}
    calls = []
    def score(self, query, texts):
        self.calls.append(list(texts))
        return [0.9 if t in self.keep else 0.01 for t in texts]

facts = ["fact:%d" % i for i in range(1, 41)]
nodes = {}
for n in reversed(facts[24:] + facts[:24]):
    nodes[n] = T.node("fact", "fact " + n.split(":")[1])
for i in reversed(range(6)):
    nodes["doc:notes/d%d.md" % i] = T.doc("doc:notes/d%d.md" % i, "document %d" % i)
for i in reversed(range(3)):
    nodes["ses:s%d" % i] = T.node("session", "session %d" % i, date="2030-01-08", source="test")
seeds = {}
for n in reversed(facts[:14]):
    seeds[n] = 0.8
for n in reversed(facts[14:24]):
    seeds[n] = 0.765
for n in reversed([n for n in nodes if n.startswith("doc:")]):
    seeds[n] = 0.6
for n in ("ses:s2", "ses:s0", "ses:s1"):
    seeds[n] = 0.5
rank = {n: (0.02 if i % 3 else 0.01) for i, n in enumerate(reversed(facts[24:]))}
svc = T.service(nodes, seeds, rank, defaultdict(float))
svc._rel = relevance.RelevanceFilter(config=dict(T.CFG), scorer=Scorer(), log=T.LOG)
outs = [svc.recall("what about the phone", limit=8), svc.recall("what about the phone", limit=8)]
print(json.dumps({"calls": Scorer.calls, "seeds": [r["seeds"] for r in outs], "results": [[x["node"] for x in r["results"]] for r in outs],
                  "sessions": [r["sessions"] for r in outs], "relevance": [r["relevance"] for r in outs]}, ensure_ascii=False))
'''
        outs = set()
        for seed in ("0", "1", "2", "random"):
            p = subprocess.run([sys.executable, "-c", code, str(HERE)],
                               env=dict(os.environ, PYTHONHASHSEED=seed), capture_output=True, text=True, timeout=180)
            self.assertEqual(p.returncode, 0, p.stderr)
            outs.add(p.stdout)
        self.assertEqual(len(outs), 1, outs)                        # four hash seeds: one pool in one order, one output
        first = json.loads(next(iter(outs)))
        self.assertEqual(first["calls"][0], first["calls"][1])     # the same question twice in one process: one pool
        pool = first["calls"][0]
        by_id = sorted("fact:%d" % i for i in range(1, 15))       # the facts of 0.80 by the identifier: fact:1, fact:10 … fact:14, fact:2 …
        self.assertEqual(pool[:12], ["fact " + n.split(":")[1] for n in by_id[:12]])   # the quota of twelve: the first twelve by the identifier
        self.assertEqual(pool[12:18], ["document %d" % i for i in range(6)])         # then the documents in the order of their identifiers
        self.assertEqual(pool[18:20], ["session %d" % i for i in range(2)])           # the sessions take the last two places; the third stays behind
        self.assertEqual([n for _, n in first["seeds"][0]], ["fact:1", "fact:2", "doc:notes/d0.md"])
        self.assertEqual(first["seeds"][0], first["seeds"][1])                        # one output
        self.assertEqual(first["results"][0], first["results"][1])
        self.assertEqual(first["results"][0][:1], ["fact:39"])                        # the graph list: the higher rank first, then the identifier descending

    def test_the_fallback_of_the_reranker_is_marked_degraded(self):
        note = "cloud reranker mongodb/rerank-3 unavailable (timeout: timed out) — fallback to the local reranker http://127.0.0.1:9999/v1/rerank, its floors act"

        class Fallback:
            used, note = relevance.LOCAL, None

            def reset(self):
                self.used = relevance.CLOUD

            def score(self, query, texts):
                self.used, self.note = relevance.LOCAL, note
                return [0.9] * len(texts)

        nodes = {"fact:1": node("fact", "a fact"), "doc:notes/a.md": doc("doc:notes/a.md", "a document")}
        svc = service(nodes, {"fact:1": 0.8, "doc:notes/a.md": 0.6}, {}, {})
        svc._rel = relevance.RelevanceFilter(config=dict(CFG), scorer=Fallback(), log=LOG)
        r = svc.recall("what about the phone", limit=5)
        self.assertEqual(r["degraded"], ["relevance: " + note])
        self.assertIn(note, r["notes"])

    def test_a_full_queue_of_the_provider_names_its_pause_and_the_call_is_asked_again(self):
        """A 429 of the cloud with ``retry_after_seconds`` in the metadata of its error: the call waits that long (1-5 s) and asks
        again inside CLOUD_EMBED_ATTEMPTS — no switch of the scale while the cloud answers. Three 429 in a row: the vector is not
        made, the cloud is paused, the question is asked once more (three attempts more) and then goes to the local pair — the
        scale changes and it is said."""
        cloud, local = EmbedServer(4096, rate_first=1, retry_after=3.0), EmbedServer(768)   # one full queue, then the cloud answers
        self.addCleanup(cloud.close)
        self.addCleanup(local.close)
        svc = self.svc_det(cloud, local)
        with mock.patch("time.sleep") as slept:
            seeds, notes = svc._seeds("what did I decide about the agenda?")
        self.assertEqual((len(cloud.requests), len(local.requests), [c.args for c in slept.call_args_list],
                          svc._embed_switched, svc._degraded, svc._last_embed[0]),
                         (2, 0, [(3.0,)], None, [], core.CLOUD_EMBEDDING["model"]))
        self.assertNotIn(self.NOTE, notes)
        # the pause is bounded: 0.2 s named by the provider is a second, 40 s is five
        self.assertEqual([core._retry_after(type("E", (Exception,), {"code": 429, "read": lambda self, n=0: json.dumps(
            {"error": {"metadata": {"retry_after_seconds": x}}}).encode()})()) for x in (0.2, 40, "x")], [1.0, 5.0, 2.0])
        down, other = EmbedServer(4096, rate_first=99, retry_after=2.0), EmbedServer(768)   # the queue is full all along
        self.addCleanup(down.close)
        self.addCleanup(other.close)
        svc = self.svc_det(down, other, name="det-429")
        with mock.patch("time.sleep") as slept, self.assertLogs("lim-graph", level="WARNING") as logged:
            r = svc.recall("what did I decide about the agenda?", limit=5)
        self.assertEqual((len(down.requests), len(other.requests), [c.args for c in slept.call_args_list]), (6, 1, [(2.0,)] * 4))   # three attempts, asked twice
        self.assertGreater(svc._cloud_pause_until, time.time())                # the cloud is left alone for a minute
        self.assertEqual((svc._embed_switched, svc._degraded, r["degraded"]), ("embeddinggemma", [self.NOTE], [self.NOTE]))
        self.assertTrue(any(self.NOTE in line for line in logged.output))


class PoolQuota(unittest.TestCase):
    """The pool of the seeds before the reranker under the quotas by kind. A fact found by one word weighs 0.80-0.73 and an
    entity 0.7, a document 0.60-0.45: by the plain cut of 20 a crowd of short facts stands ahead of every document and a
    correct document stays behind the pool. ``_quota_pool`` and ``_graph_places`` are the rule; recall applies it."""

    @staticmethod
    def kind(n: str) -> str:
        return {"fact": "fact", "ent": "entity", "doc": "doc", "ses": "session"}[n.split(":", 1)[0]]

    @staticmethod
    def order(n_facts: int, n_docs: int, n_entities: int = 0, n_sessions: int = 0) -> list:
        """The native order of the seeds by their weight: the facts 0.80 → 0.73, the entities 0.7, the documents 0.60 → 0.45,
        the sessions 0.5 — as Service._seeds weighs them."""
        return ([f"fact:{i}" for i in range(1, n_facts + 1)] + [f"ent:{i}" for i in range(1, n_entities + 1)]
                + [f"doc:notes/d{i}.md" for i in range(1, n_docs + 1)] + [f"ses:s{i}" for i in range(1, n_sessions + 1)])

    @staticmethod
    def facts(pool: list) -> list:
        return [n for n in pool if n.startswith(("fact:", "ent:"))]

    def test_short_facts_do_not_push_the_documents_out_of_the_pool(self):
        order = self.order(14, 16)          # more facts than the quota ahead of the documents
        self.assertNotIn("doc:notes/d10.md", order[:core.RERANK_POOL])                 # behind the plain cut
        pool = core._quota_pool(order, self.kind)
        self.assertEqual(pool, order[:12] + [f"doc:notes/d{i}.md" for i in range(1, 17)])   # the first twelve facts, then every document
        self.assertEqual(pool, [n for n in order if n in pool])                                # the native order is kept
        self.assertEqual(len(pool), 28)                                                        # 20 places + 8 of the reserve: no more documents wait
        # fewer facts than the quota, an entity behind them: every document enters
        pool = core._quota_pool(self.order(8, 17, n_entities=1), self.kind)
        self.assertIn("doc:notes/d12.md", pool)
        self.assertEqual(pool[8], "ent:1")
        self.assertEqual(len(pool), 26)
        # the quota full of facts and entities, more documents than places: the documents beyond the pool are cut
        pool = core._quota_pool(self.order(9, 24, n_entities=3), self.kind)
        self.assertEqual((len(self.facts(pool)), "ent:3" in pool, "doc:notes/d22.md" in pool, "doc:notes/d23.md" in pool),
                         (12, True, True, False))
        self.assertEqual(len(pool), 34)                                               # 12 facts + 8 places + 14 of the reserve: one request of the reranker with the graph list of 6
        # facts under the quota: the last of them — a paraphrase may bring it — stays in
        pool = core._quota_pool(self.order(10, 6), self.kind)
        self.assertEqual((self.facts(pool), len(pool)), ([f"fact:{i}" for i in range(1, 11)], 16))

    def test_few_documents_leave_the_pool_as_big_as_the_plain_cut_and_sessions_take_no_reserve(self):
        # twenty facts and two documents: the documents take two places, the facts beyond the quota give way — the pool holds 20 as before
        self.assertEqual(core._quota_pool(self.order(20, 2), self.kind), self.order(18, 2))
        self.assertEqual(core._quota_pool(self.order(15, 2), self.kind), self.order(15, 2))     # fewer candidates than places: all of them
        # not one document among the first twenty: twelve facts, then twenty-two documents
        self.assertEqual(core._quota_pool(self.order(20, 30), self.kind), self.order(12, 22))
        self.assertEqual(core._quota_pool(self.order(4, 10, n_sessions=3), self.kind), self.order(4, 10, n_sessions=3))
        pool = core._quota_pool(self.order(4, 30, n_sessions=3), self.kind)                   # the sessions behind the pool are not reserved
        self.assertEqual(pool, self.order(4, 30))                                            # 4 facts + 16 places + 14 of the reserve
        self.assertEqual(core._quota_pool([], self.kind), [])

    def test_the_graph_list_gives_the_places_away_and_keeps_its_minimum(self):
        self.assertEqual((core.RERANK_POOL, core.RERANK_FACT_QUOTA, core.RERANK_DOC_RESERVE, core.RERANK_GRAPH_MIN, relevance.BATCH), (20, 12, 14, 6, 40))
        g = core._graph_places
        self.assertEqual([g(n) for n in (0, 12, 17, 20, 25, 28, 32, 34)], [20, 20, 20, 20, 15, 12, 8, 6])
        for n in range(0, core.RERANK_POOL + core.RERANK_DOC_RESERVE + 1):
            self.assertTrue(core.RERANK_GRAPH_MIN <= g(n) <= core.RERANK_POOL, n)
            self.assertLessEqual(n + g(n), relevance.BATCH, n)            # one request of the reranker, whatever the documents took

    def test_in_recall_the_document_behind_the_plain_cut_reaches_the_reranker(self):
        nodes = {f"fact:{i}": node("fact", f"fact {i}") for i in range(1, 16)}
        nodes.update({f"doc:notes/d{i}.md": doc(f"doc:notes/d{i}.md", f"document {i}") for i in range(1, 25)})
        seeds = {**{f"fact:{i}": 0.8 - 0.02 * (i - 1) for i in range(1, 16)}, **{f"doc:notes/d{i}.md": 0.6 - 0.01 * (i - 1) for i in range(1, 25)}}
        svc = service(nodes, seeds, {}, defaultdict(float))
        r = svc.recall("the outcome of the move to the new printer", limit=8)
        texts = svc._rel.scorer.calls[0][1]                 # what the reranker was asked: the pool of the seeds, the graph list is empty
        self.assertEqual(len(texts), 34)                    # the plain cut of 20 would hold the fifteen facts and five documents
        self.assertEqual([t for t in texts if t.startswith("fact ")], [f"fact {i}" for i in range(1, 13)])
        self.assertEqual([t for t in texts if t.startswith("document ")], [f"document {i}" for i in range(1, 23)])
        self.assertIn("reranker candidates: seeds 34 (facts 12, entities 0, documents 22, sessions 0), graph 0", r["notes"])   # no graph: nothing scored behind the seeds
        # with the graph list: the seeds 34 and the graph 6 — one request of the reranker as before
        rank = {f"fact:{100 + i}": 0.01 for i in range(60)}
        nodes.update({n: node("fact", f"graph {n}") for n in rank})
        svc = service(nodes, seeds, rank, defaultdict(float))
        svc.recall("the outcome of the move to the new printer", limit=8)
        texts = svc._rel.scorer.calls[0][1]
        self.assertEqual((len(texts), sum(t.startswith("graph ") for t in texts), sum(t.startswith("document ") for t in texts)), (40, 6, 22))
        # a question of facts alone: nothing changes against the plain cut — all fifteen facts and the graph list of twenty
        svc = service({n: v for n, v in nodes.items() if not n.startswith("doc:")}, {n: w for n, w in seeds.items() if n.startswith("fact:")}, rank, defaultdict(float))
        svc.recall("the outcome of the move to the new printer", limit=8)
        texts = svc._rel.scorer.calls[0][1]
        self.assertEqual((len(texts), sum(t.startswith("graph ") for t in texts)), (35, 20))


class DegradedVector(Store):
    """qmd vsearch answers code 1 while documents have no vectors (qmd update ran, qmd embed did not): not a broken channel —
    the recall goes on by the word pool and says so in its notes, in ``degraded`` and in the rendered text."""

    NOTE = "documents: vector search is off: 40 documents without vectors (qmd update must be followed by qmd embed) — word search only"

    def svc_degraded(self, cli: str) -> core.Service:
        svc = self.svc(cli)
        svc.ensure_fresh = lambda: False
        svc._rel = relevance.RelevanceFilter(config=dict(CFG), scorer=Scorer(defaultdict(float)), log=LOG)
        svc._embed, svc._last_embed = (lambda text: [1.0, 0.0, 0.0]), ("stub", 3)      # the embedder works: the vector search of qmd alone is off
        return svc

    def test_the_vector_search_off_by_pending_documents_is_a_degradation_not_a_failure(self):
        svc = self.svc_degraded(pending_stub(self.home, "pending"))
        seeds, notes = svc._seeds("what did I decide about the agenda?")
        self.assertIn("doc:notes/agenda.md", seeds)                               # the word pool stays
        self.assertNotIn("doc:tasks/v.md", seeds)                                     # nothing from the vector channel
        self.assertEqual((notes.count(self.NOTE), svc._degraded), (1, [self.NOTE]))
        self.assertNotIn("documents: qmd unavailable", notes)                           # the word of a channel that did not run is not used
        self.assertIn("documents: qmd by collections, 1 hits", notes)
        r = svc.recall("what did I decide about the agenda?", limit=5)
        self.assertEqual(r["degraded"], [self.NOTE])
        self.assertEqual((r["notes"].count(self.NOTE), r["relevance_filter"], "warning" in r), (1, "on", False))
        self.assertIn("WARNING (the search works partially): " + self.NOTE, core.render_recall(r, svc))
        self.assertEqual(svc.recall("agenda?", limit=5)["degraded"], [self.NOTE])   # every call: not a note left from the previous one only
        # any other failure of vsearch is the same degradation with the text of the error; without a failure — no mark at all
        svc = self.svc_degraded(qmd_stub(self.home, "vdead", vector=False))
        seeds, notes = svc._seeds("what did I decide about the agenda?")
        self.assertEqual(len(svc._degraded), 1)
        self.assertTrue(svc._degraded[0].startswith("documents: vector search failed: ") and "vector index locked" in svc._degraded[0])
        self.assertIn(svc._degraded[0], notes)
        svc = self.svc_degraded(qmd_stub(self.home, "alive"))
        svc._seeds("what did I decide about the agenda?")
        self.assertEqual(svc._degraded, [])

    def test_lookup_and_the_measurement_do_not_break_on_it(self):
        """A measurement that reads the status of limgraph.docs.lookup: the word pool is answered, the degradation is the
        warning, the channel is not down."""
        stub = pending_stub(self.home, "lookup")
        index = pending_index(self.home)                                 # the texts of the pool are read as ever: only the vector pool is missing
        out = doclib.lookup([stub], "notes on the agenda", sections=["notes"], n=5, flt=relevance.RelevanceFilter(config=dict(CFG), scorer=Scorer(defaultdict(float)), log=LOG),
                            index=index)
        self.assertEqual((out["status"], out["vector"], out["candidates"]), ("on", {}, 1))
        self.assertEqual(out["vector_error"], "vector search is off: 40 documents without vectors (qmd update must be followed by qmd embed) — word search only")
        self.assertEqual(out["warning"], out["vector_error"])


class Freshness(unittest.TestCase):
    """The freshness of the index: qmd update rehashes a changed document and until qmd embed runs it has no vector — qmd vsearch
    answers code 1 to every question. The graph must notice it although the number of active documents has not moved."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="lim-core-fresh-")
        self.addCleanup(self._tmp.cleanup)
        self.home = Path(self._tmp.name)
        self.index = pending_index(self.home)

    def bare(self, cli: str = "qmd") -> core.Service:
        """A Service without __init__: the paths and an empty graph — what _fingerprints, stale, stats and refresh_index read."""
        svc = core.Service.__new__(core.Service)
        svc.s = merged({"qmd_cli": cli})
        svc.p = {"facts_db": self.home / "no-facts.db", "state_db": self.home / "no-state.db", "qmd_index": self.index,
                 "qmd_config": self.home / "no.yml", "graph_db": self.home / "graph.db"}
        svc._lock = threading.RLock()
        svc._nodes, svc._adj, svc._links, svc._meta = {}, {}, [], {"info": {}}
        svc._rebuilding = False
        return svc

    @staticmethod
    def embed(c: sqlite3.Connection, hash_: str) -> None:
        c.execute("insert or ignore into content_vectors values (?, 0, 0, 'm', '', 1, '2030-01-08')", (hash_,))
        c.commit()

    def test_documents_without_vectors_are_counted(self):
        c = sqlite3.connect(self.index)
        self.addCleanup(c.close)
        self.assertEqual(doclib.pending(c), 1)                 # the README: active, no vector; the gone document is not counted
        self.embed(c, "h2")
        self.assertEqual(doclib.pending(c), 0)
        c.execute("update documents set hash='h9' where id=1")  # qmd update hashed the file again: the old vector is not its own
        c.commit()
        self.assertEqual(doclib.pending(c), 1)
        c.execute("drop table content_vectors")
        c.commit()
        self.assertEqual(doclib.pending(c), 0)                 # an older qmd without the table: the count is a hint, never a failure
        self.index.write_bytes(b"not a database " * 20)
        self.assertEqual((doclib.pending_docs(self.index), doclib.pending_docs(self.home / "no.sqlite")), (0, 0))

    def test_the_graph_is_stale_when_a_document_loses_or_gets_its_vector(self):
        svc = self.bare()
        fp = svc._fingerprints()
        self.assertEqual((len(fp), fp[1], fp[2], fp[5]), (6, 2, 1, 0))   # facts, documents, documents without vectors, messages, sessions, links
        svc._meta = {"info": {"fingerprint": fp}}
        self.assertFalse(svc.stale())
        c = sqlite3.connect(self.index)
        self.addCleanup(c.close)
        self.embed(c, "h2")                                             # qmd embed ran: the number of active documents has not moved
        self.assertTrue(svc.stale())
        svc._meta = {"info": {"fingerprint": svc._fingerprints()}}
        self.assertFalse(svc.stale())
        c.execute("update documents set hash='h4' where id=2")          # qmd update rehashed the document
        c.commit()
        self.assertTrue(svc.stale())
        self.assertEqual(svc.stats()["docs_without_vectors"], 1)

    def test_refresh_runs_update_and_at_once_embed(self):
        out = self.bare(pending_stub(self.home, "fresh")).refresh_index()
        self.assertEqual([out[k]["code"] for k in ("update", "embed")], [0, 0])
        self.assertEqual((out["pending_before"], out["pending_after"]), (1, 0))
        self.assertEqual((self.home / "fresh.log").read_text(encoding="utf-8").splitlines(), ["update", "embed"])
        self.assertEqual(self.bare()._fingerprints()[2], 0)            # the graph sees the vectors by the fingerprint: not stale for their lack
        gone = self.bare(str(self.home / "no-qmd")).refresh_index()     # qmd itself is not there: nothing runs, nothing breaks, embed is not tried
        self.assertEqual((gone["update"]["code"], gone["embed"], gone["pending_before"], gone["pending_after"]), (None, None, 0, 0))
        self.assertIn("qmd update failed", gone["update"]["output"])
        self.assertEqual((self.home / "fresh.log").read_text(encoding="utf-8").splitlines(), ["update", "embed"])


class Gate(Store):
    """The gate of the recall: a text that is not a question to the memory does not start the search — the recall and the
    document search answer empty without one call and say so, in the notes and in the log. The rules are narrow: a gate that
    closes one right question costs more than a false hit the floor has to drop."""

    CLOSED = {"hello": "greeting", "hi there": "greeting", "hey everyone, how is it going?": "greeting", "how are you doing today?": "greeting", "what's up?": "greeting",
              "cheers, see you later": "thanks", "ok, got it": "thanks", "great, thank you very much": "thanks", "good night": "thanks",
              "enough, quiet": "command", "go on": "command", "continue": "command",
              "what is the forecast for Sunday?": "outside world", "what is the population of Iceland?": "outside world",
              "a recipe of pancakes": "outside world", "what day is it?": "outside world",
              "what is a good umbrella for windy days?": "advice request", "recommend a kettle": "advice request", "which one to buy?": "advice request"}
    # right questions, most of them without a personal reference: «no I or you in the text» is not a rule
    OPEN = ("since when does the nightly job run on another host?", "how many sources were in the report on heat pumps?", "who is the maintainer?", "where is the spare charger?",
            "which editor turned out better?", "is the work closed", "is that all done?", "what was recommended for the printer?", "stop the sync on Sundays?",
            "what day did the printer move?", "is it up", "the good night mode", "what is new in the stack?", "",
            "what is the best umbrella I tried?", "is the weather station of ours connected?", "do you remember the pancake recipe?", "what is the best threshold?")

    def test_what_is_closed_and_what_is_not(self):
        self.assertEqual({q: core.not_a_question(q) for q in self.CLOSED}, self.CLOSED)
        self.assertEqual([q for q in self.OPEN if core.not_a_question(q)], [])
        self.assertEqual(core.not_a_question("recommend a menu for Orion"), "advice request")
        self.assertIsNone(core.not_a_question("recommend a menu for Orion", ("orion",)))          # a word of the installation makes it a question to the memory
        self.assertEqual(core.not_a_question("recommend a menu for Orionis", ("orion", "")), "advice request")   # a whole word only

    def test_the_recall_and_the_document_search_answer_empty_without_one_call(self):
        svc = self.svc(qmd_stub(self.home, "gate"))
        svc._embed = lambda text: self.fail("the embedder was asked for a text that is not a question")
        for text, reason in self.CLOSED.items():
            with self.assertLogs("lim-graph", level="INFO") as logged:
                r = svc.recall(text, limit=5)
            self.assertEqual((r["seeds"], r["results"], r["sessions"], r["retired"], r["nothing_found"]), ([], [], [], [], True), text)
            self.assertEqual((r["notes"], r["gate"]), ([f"not a question to the memory ({reason}): the recall was not started"], r["notes"][0]))
            shown = core.render_recall(r, svc)
            self.assertNotIn("NOTHING FOUND", shown)
            self.assertIn("NOT A QUESTION TO THE MEMORY: " + r["gate"], shown)
            self.assertTrue(any("not a question to the memory" in line for line in logged.output))
        self.assertEqual((qmd_calls(self.home, "gate"), svc._rel.scorer.calls), ([], []))     # no qmd, no reranker — and no embedder (the assert above)
        out = core.doclib.lookup([qmd_stub(self.home, "gate-docs")], "hello", sections=["notes"], n=5, flt=svc._rel, index=self.home / "no-index.sqlite")
        self.assertEqual((out["results"], out["retired"], out["gate"], qmd_calls(self.home, "gate-docs")), ([], [], "greeting", []))
        self.assertIn("not a question to the memory (greeting)", out["note"])
        # a question is searched as ever — with a personal reference even in the words of the outer world
        right = self.svc(qmd_stub(self.home, "gate-right"))
        right.ensure_fresh = lambda: False
        right._rel = relevance.RelevanceFilter(config=dict(CFG), scorer=Scorer(defaultdict(lambda: 0.9)), log=LOG)
        r = right.recall("what is the best umbrella I chose for the agenda?", limit=5)
        self.assertIn("fact:1", [n for _, n in r["seeds"]])
        self.assertTrue(qmd_calls(self.home, "gate-right"))
        # the gate off by the configuration: the greeting is searched
        off = self.svc(qmd_stub(self.home, "gate-off"))
        off.ensure_fresh = lambda: False
        off._rel = relevance.RelevanceFilter(config=dict(CFG, gate=False), scorer=Scorer(defaultdict(float)), log=LOG)
        self.assertNotIn("gate", off.recall("hello", limit=5))
        self.assertTrue(qmd_calls(self.home, "gate-off"))


class CutByScore(unittest.TestCase):
    """The cut of the recall: a retired record leaves before the cut — it takes no place — and the seeds and the results go out
    by the score of the reranker, not in the native order of the pool."""

    def test_the_best_score_of_the_pool_is_shown_and_a_retired_record_takes_no_place(self):
        """Nine records pass the floor at the cap of eight; the note with the best score of the pool stands last by the weight of
        its seed, a retired record holds a place ahead of it."""
        best = "doc:notes/release.md"
        others = [f"doc:notes/journal-{i}.md" for i in range(1, 9)]                  # eight weaker: 0.68 … 0.47
        gone = "doc:notes/%s/old.md" % relevance.REMOVED_DIR                          # retired by its path
        nodes = {n: doc(n, n) for n in [gone, *others, best]}
        seeds = {gone: 0.6, **{n: 0.59 - 0.01 * i for i, n in enumerate(others)}, best: 0.475}   # the native order: the retired first, the best last
        scores = {gone: 0.40, **{n: 0.68 - 0.03 * i for i, n in enumerate(others)}, best: 0.90}
        svc = service(nodes, seeds, {}, scores)
        r = svc.recall("what about the phone", limit=5)
        kept = [n for _, n in r["seeds"]]
        self.assertEqual((len(kept), kept[0]), (8, best))                 # the best score is shown first; the weakest of the nine is out
        self.assertEqual(kept[1:], others[:7])
        self.assertNotIn(gone, kept)
        self.assertEqual([(x["node"], x["via"], x["relevance"]) for x in r["retired"]], [(gone, "seeds", 0.40)])   # its own list, with its score
        self.assertEqual((r["relevance"][gone], r["relevance"][best], svc._rel.scorer.calls[0][1][-1]), (0.40, 0.90, best))   # the pool itself is not reordered
        self.assertEqual([n for _, n in r["seeds"]], sorted(kept, key=lambda n: -scores[n]))
        text = core.render_recall(r, svc)
        self.assertIn("Retired records (1)", text)


# ---- the chunked index in the graph: one node per original, the mentions summed, the directory of the originals ----
class ChunkedGraph(unittest.TestCase):
    """The graph of a chunked index: the qmd index of a switched collection holds the pieces
    of the documents (system/README.01.md…); the graph has one node per ORIGINAL with the path of the original, the
    mentions of an entity are summed over all pieces of the original under the same formula of weight, and describe
    shows the directory of the originals, never the root of the pieces."""

    TITLE = "The memory stack"

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="lim-core-chunks-")
        self.addCleanup(self._tmp.cleanup)
        self.home = Path(self._tmp.name)
        c = sqlite3.connect(self.home / "memory_store.db")
        c.executescript(FACTS_DB + "create table fact_versions(fact_id integer, status text, src_origin text, valid_from text);"
                        "create table fact_entities(fact_id integer, entity_id integer);")
        for fid, text in FACT_ROWS:
            c.execute("insert into facts values (?, ?, '2030-01-05')", (fid, text))
            c.execute("insert into facts_fts (rowid, content) values (?, ?)", (fid, text))
            c.execute("insert into fact_versions values (?, 'current', 'said', '2030-01-05')", (fid,))
        c.executemany("insert into entities values (?, ?)", ENTITIES)
        c.executemany("insert into entity_aliases values (?, ?)", ENTITY_ALIASES)
        c.commit()
        c.close()
        self.chunks_root = self.home / "chunks"
        (self.chunks_root / "system").mkdir(parents=True)
        self.origin = self.home / "orig" / "system"
        self.origin.mkdir(parents=True)
        manifest = {"version": 1, "root": str(self.chunks_root),
                    "collections": {"system": {"origin": str(self.origin), "pattern": ["*.md"], "ignore": []}}}
        (self.chunks_root / "chunks.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
        cfg_dir = self.home / "config" / "qmd"
        cfg_dir.mkdir(parents=True)
        self.config = cfg_dir / "index.yml"
        self.config.write_text("collections:\n  system:\n    path: " + str(self.chunks_root / "system") + "\n"
                               "    pattern: \"*.md\"\n", encoding="utf-8")
        env = mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": str(self.home / "config"), "LIM_CHUNKS_ROOT": str(self.chunks_root)})
        env.start()
        self.addCleanup(env.stop)
        self.index = self.home / "index.sqlite"
        c = sqlite3.connect(self.index)
        c.executescript("create table documents(id integer primary key, collection text, path text, title text, hash text, active integer);"
                        "create table content(hash text primary key, doc text);")
        rows = [("README.01.md", "h1", "---\nsource: \"system/README.md\"\nchunk: 1\n---\n# The memory stack\n\n"
                 "On Docker and Calendar: the first body.\n"),
                ("README.02.md", "h2", "---\nsource: \"system/README.md\"\nchunk: 2\n---\n# The memory stack\n\n"
                 "On Docker and Docker: the second body.\n"),
                ("README.03.md", "h3", "---\nsource: \"system/README.md\"\nchunk: 3\n---\n# The memory stack\n\n"
                 "On Docker and redis: the third body.\n")]
        for i, (path, h, body) in enumerate(rows):
            c.execute("insert into documents values (?, 'system', ?, ?, ?, 1)", (i + 1, path, self.TITLE, h))
            c.execute("insert into content values (?, ?)", (h, body))
        c.commit()
        c.close()

    def service(self) -> core.Service:
        return core.Service(settings={"qmd_cli": qmd_stub(self.home, "dead-chunks", bm25=False, vector=False),
                                      "embedding_url": "http://127.0.0.1:9/v1", "embedding_model": "test-model"},
                            paths={"facts_db": self.home / "memory_store.db", "state_db": self.home / "no-state.db",
                                   "qmd_index": self.index, "qmd_config": self.config, "graph_db": self.home / "graph.db"})

    def test_three_pieces_of_one_original_are_one_node_with_the_path_of_the_original(self):
        svc = self.service()
        info = svc.rebuild()
        doc_nodes = {nid: n for nid, n in svc._nodes.items() if n["kind"] == "doc"}
        self.assertEqual(list(doc_nodes), ["doc:system/README.md"])               # one node per original, not per piece
        self.assertEqual(doc_nodes["doc:system/README.md"],
                         {"kind": "doc", "label": self.TITLE, "collection": "system", "path": "README.md"})
        self.assertEqual(info["docs"], 1)                                         # the count of the documents is the count of the originals
        self.assertFalse(any("README.0" in nid for nid in svc._nodes))

    def test_mentions_are_summed_over_the_pieces_and_weighed_by_the_same_formula(self):
        svc = self.service()
        svc.rebuild()
        mentions = {dst: w for src, outs in svc._adj.items() if src == "doc:system/README.md"
                    for dst, rel, w in outs if rel == "mention"}
        # Docker: 1 in piece 01 + 2 in piece 02 + 1 in piece 03 = 4 → min(0.9, 0.25 + 0.12 * 4) = 0.73;
        # Calendar: 1 in piece 01; redis: 1 in piece 03 → 0.37 each
        self.assertEqual({k: round(v, 3) for k, v in mentions.items()}, {"ent:13": 0.73, "ent:8": 0.37, "ent:14": 0.37})

    def test_describe_shows_the_directory_of_the_originals(self):
        svc = self.service()
        svc.rebuild()
        self.assertEqual(svc.describe("doc:system/README.md"), f"document {self.origin}/README.md — «{self.TITLE}»")
        self.assertNotIn(str(self.chunks_root), svc.describe("doc:system/README.md"))

    def test_the_head_of_a_piece_is_not_counted_for_the_mentions(self):
        """The mentions of a piece are counted over its body alone: the H1 of the document and the frontmatter are repeated in
        every piece and would reach the cap of the weight by the number of pieces. Here the H1 of the three pieces is the name
        of an entity (2) and the frontmatter carries a section with the name of another — neither is a mention; Docker in the
        bodies is."""
        c = sqlite3.connect(self.home / "memory_store.db")
        c.execute("insert into entities values (2, 'The memory stack')")
        c.execute("insert into entity_aliases values (2, 'memory stack')")
        c.commit()
        c.close()
        c = sqlite3.connect(self.index)                                                # the frontmatter of every piece carries a section with the names too
        for h, doc in c.execute("select hash, doc from content").fetchall():
            c.execute("update content set doc = ? where hash = ?", (doc.replace("---\n", '---\nsection: "The memory stack › Docker"\n', 1), h))
        c.commit()
        c.close()
        svc = self.service()
        svc.rebuild()
        mentions = {dst: w for src, outs in svc._adj.items() if src == "doc:system/README.md" for dst, rel, w in outs if rel == "mention"}
        self.assertEqual({k: round(v, 3) for k, v in mentions.items()}, {"ent:13": 0.73, "ent:8": 0.37, "ent:14": 0.37})   # the same as by the bodies alone
        self.assertNotIn("ent:2", mentions)                                           # the H1 of the pieces and their section are not mentions
        self.assertEqual(svc._nodes["doc:system/README.md"]["label"], self.TITLE)     # …and the H1 is still the title of the document


# the tests of the modules must not touch the live root of the pieces: the default root of the generator is a fresh
# temporary directory for the whole run (the plugin's own default_root reads LIM_CHUNKS_ROOT first)
os.environ.setdefault("LIM_CHUNKS_ROOT", tempfile.mkdtemp(prefix="lim-core-chunks-root-"))
# …nor the live stores: without a home of its own the plugin reads and writes the live ones (HERMES_HOME → graph.db,
# memory_store.db, relevance.json; XDG_CONFIG_HOME → index.yml of qmd; XDG_CACHE_HOME → its index). The home, the config and
# the cache of the whole run are temporary directories, whatever the shell exports; a test that needs a home of its own sets
# it in its setUp.
_SANDBOX = tempfile.mkdtemp(prefix="lim-core-home-")
os.environ.update({"HERMES_HOME": _SANDBOX, "XDG_CONFIG_HOME": _SANDBOX + "/config", "XDG_CACHE_HOME": _SANDBOX + "/cache"})


if __name__ == "__main__":
    unittest.main(verbosity=1)
