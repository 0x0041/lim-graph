"""Tests of the relevance floor on the reranker (standard library only; the reranker is a stand-in or a local server).

Run: python3 tests/test_relevance.py
Covers: everything below the floors → empty output and nothing_found; a dropped candidate frees a place and the next
survivor is pulled in; floors from the override file; reranker unavailable or not configured → status unavailable, unfiltered
output, relevance null, a warning in the output and in the log; indexes are right over 32 documents; native order among the
survivors is kept; the status of a document is not its relevance — a retired record (title + the first 600 characters
carrying «Status: no longer valid», or a removed/ path) leaves seeds and results for the list ``retired`` and never makes a
«found», a candidate stays with the mark «candidate»; a short question over the notes section → the floor qmd_short for its
documents (only when the caller names the section); variants of the question → the maximum over the variants for every
document of the pool; per_folder → at most so many documents of one folder in the results; the keys of the override file; the
cloud reranker against a mock of the cloud and a mock of the local service: the request carries the model and the bearer
header, the local service is asked without either; the fallback to the local service without a key, on 503, on a timeout, on a
non-JSON answer — with the local floors and one note that reaches the notes of the recall; the floors follow the reranker that
answered; the key is read by limgraph.secrets from os.environ, else from the environment file of Hermes, and never appears in
an output.
Nothing here reads or writes the real home, and nothing here calls the real cloud.
"""
import contextlib
import http.client
import http.server
import json
import logging
import os
import shutil
import sqlite3
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

PLUGIN = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PLUGIN))
from limgraph import core, relevance  # noqa: E402

CFG = {"enabled": True, "endpoint": relevance.DEFAULT_ENDPOINT, "floors": dict(relevance.DEFAULT_FLOORS), "source": None, "warnings": []}
BEARER = "FAKE-BEARER-VALUE-FOR-THE-TEST-ONLY"      # stands in for the cloud credential: it must never show up in an output
AUTH_HEADER = "Authorization"                      # the header the key travels in: the cloud gets it, the local service does not
CAPS = {"seeds": 8, "results": 8, "sessions": 8}
CLOUD_LOG = logging.getLogger("lim-graph.test.cloud")


@contextlib.contextmanager
def the_credential(value):
    """The cloud is allowed and the environment variable of its credential holds ``value``; None — the variable is absent. The
    environment file of Hermes is never read."""
    name = relevance.DEFAULT_RERANK["api_key_env"]
    with mock.patch.object(relevance.secrets, "_ENV", {}), mock.patch.dict(os.environ, {"LIM_GRAPH_CLOUD": "1"}):
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value
        yield


def cloud_filter(cloud, local, floors=None, floors_cloud=None, log=CLOUD_LOG):
    """A RelevanceFilter with a real Reranker: the cloud at the mock ``cloud``, the fallback at the mock ``local``;
    the floors of the local set and of the cloud set are given apart."""
    block = dict(relevance.DEFAULT_RERANK, endpoint=cloud.url, fallback_endpoint=local.url, timeout=5)
    cfg = dict(CFG, rerank=block, floors=dict(CFG["floors"], **(floors or {})), floors_cloud=dict(CFG["floors"], **(floors_cloud or {})))
    return relevance.RelevanceFilter(cfg, log=log)


class Grab(logging.Handler):
    """A logger handler that keeps the messages."""

    def __init__(self):
        super().__init__()
        self.records = []

    def emit(self, record):
        self.records.append(record.getMessage())


def node(kind, label=None, **extra):
    return {"kind": kind, "label": label or "record", **extra}


def make_service(scores, seeds, rank, nodes, config=None, limit_session=True):
    """A Service without any database: the graph, the seeds and the PageRank are given directly; the reranker is a
    stand-in that answers by the node label (the labels are the node ids)."""
    svc = core.Service.__new__(core.Service)
    tmp = tempfile.mkdtemp(prefix="lim-rel-test-")
    svc.p = {"qmd_index": Path(tmp) / "no-index.sqlite", "state_db": Path(tmp) / "no-state.db", "qmd_config": Path(tmp) / "no.yml"}
    svc._lock = threading.RLock()
    svc._nodes, svc._adj, svc._meta = nodes, {}, {"info": {}}
    svc.ensure_fresh = lambda: False
    svc._seeds = lambda q: (dict(seeds), [])
    svc._ppr = lambda s: dict(rank)
    svc._rel = relevance.RelevanceFilter(config=config or dict(CFG, floors=dict(CFG["floors"])), scorer=Scorer(scores),
                                         log=logging.getLogger("lim-graph.test"))
    return svc


class Scorer:
    """A stand-in reranker: a score by document text, or an error."""

    def __init__(self, scores):
        self.scores = scores
        self.calls = []

    def score(self, query, texts):
        self.calls.append(list(texts))
        if isinstance(self.scores, Exception):
            raise self.scores
        if isinstance(self.scores, list):                    # a ready answer, whatever the documents
            return list(self.scores)
        return [self.scores[t] for t in texts]


class VariantScorer:
    """A stand-in reranker that answers by the couple (question, text): the variants of the question score differently."""

    def __init__(self, scores):
        self.scores, self.calls = scores, []

    def score(self, query, texts):
        self.calls.append((query, list(texts)))
        return [self.scores.get((query, t), 0.0) for t in texts]


def kinds(nodes):
    return {n: v["kind"] for n, v in nodes.items()}


def make_index(path: Path, rows) -> None:
    """A synthetic qmd index: documents + content, as qmd keeps them."""
    c = sqlite3.connect(path)
    c.executescript("create table documents(id integer primary key, collection text, path text, title text, hash text, active integer);"
                    "create table content(hash text primary key, doc text);")
    for i, (coll, p, title, body) in enumerate(rows):
        c.execute("insert into documents values (?, ?, ?, ?, ?, 1)", (i + 1, coll, p, title, "h%d" % i))
        c.execute("insert into content values (?, ?)", ("h%d" % i, body))
    c.commit()
    c.close()


DOCS = [("notes", "old.md", "Release 7.3.12 has no export",
         "Fact: release 7.3.12 of the editor has no export.\nOrigin: inferred by the assistant.\nStatus: no longer valid\n"),
        ("notes", "new.md", "The editor was replaced by its nightly build", "Fact: since 2030-01-04 the nightly build is in use.\nStatus: active\n"),
        ("notes", "cand.md", "A candidate note", "Fact: perhaps so.\nStatus: candidate\n"),
        ("notes", "removed/gone.md", "From the removed ones", "Fact: no marker in the text.\nStatus: active\n")]


class Filter(unittest.TestCase):
    """The pure part: relevance.select and RelevanceFilter.apply."""

    def test_everything_below_floors_drops_all(self):
        nodes = {"fact:1": node("fact"), "doc:1": node("doc"), "ses:1": node("session"), "ent:1": node("entity")}
        scores = {"fact:1": 0.019, "doc:1": 0.29, "ses:1": 0.29}
        pools = {"seeds": ["fact:1", "ent:1", "doc:1", "ses:1"], "results": ["fact:1", "doc:1"]}
        out = relevance.select(pools, kinds(nodes).__getitem__, scores, relevance.DEFAULT_FLOORS, {"seeds": 8, "results": 8, "sessions": 8})
        self.assertEqual(out, {"seeds": ["ent:1"], "results": [], "sessions": []})   # an entity passes as is

    def test_dropped_frees_place_and_next_survivor_is_pulled_in(self):
        nodes = {f"fact:{i}": node("fact") for i in range(1, 11)}
        pools = {"seeds": [f"fact:{i}" for i in range(1, 11)], "results": []}
        scores = {"fact:1": 0.9, "fact:2": 0.005, "fact:3": 0.5, "fact:4": 0.4, "fact:5": 0.3, "fact:6": 0.2,
                  "fact:7": 0.1, "fact:8": 0.05, "fact:9": 0.03, "fact:10": 0.02}
        out = relevance.select(pools, kinds(nodes).__getitem__, scores, relevance.DEFAULT_FLOORS, {"seeds": 8, "results": 5, "sessions": 5})
        self.assertEqual(out["seeds"], ["fact:1", "fact:3", "fact:4", "fact:5", "fact:6", "fact:7", "fact:8", "fact:9"])
        self.assertEqual(out["seeds"][-1], "fact:9")      # natively the ninth: pulled in behind the dropped fact:2
        self.assertNotIn("fact:2", out["seeds"])

    def test_native_order_among_survivors_is_kept(self):
        nodes = {f"fact:{i}": node("fact") for i in range(1, 7)} | {"doc:7": node("doc")}
        pools = {"seeds": ["fact:1", "fact:2", "fact:3"], "results": ["fact:4", "doc:7", "fact:5", "fact:6"]}
        scores = {"fact:1": 0.05, "fact:2": 0.99, "fact:3": 0.5, "fact:4": 0.04, "doc:7": 0.95, "fact:5": 0.9, "fact:6": 0.025}
        out = relevance.select(pools, kinds(nodes).__getitem__, scores, relevance.DEFAULT_FLOORS, {"seeds": 8, "results": 8, "sessions": 8})
        self.assertEqual(out["seeds"], ["fact:1", "fact:2", "fact:3"])          # not re-sorted by the reranker score
        self.assertEqual(out["results"], ["fact:4", "doc:7", "fact:5"])         # fact:6 (0.025 < 0.03) dropped; doc:7 by its own floor 0.30

    def test_floors_by_kind_and_source(self):
        self.assertIsNone(relevance.floor_for("entity", "seeds", relevance.DEFAULT_FLOORS))
        self.assertEqual(relevance.floor_for("fact", "seeds", relevance.DEFAULT_FLOORS), 0.02)
        self.assertEqual(relevance.floor_for("fact", "results", relevance.DEFAULT_FLOORS), 0.03)
        self.assertEqual(relevance.floor_for("doc", "seeds", relevance.DEFAULT_FLOORS), 0.30)
        self.assertEqual(relevance.floor_for("session", "results", relevance.DEFAULT_FLOORS), 0.30)

    def test_sessions_are_a_separate_list_and_never_count_as_found(self):
        nodes = {"fact:1": node("fact"), "ses:1": node("session"), "ses:2": node("session")}
        pools = {"seeds": ["fact:1", "ses:1"], "results": ["ses:2"]}
        scores = {"fact:1": 0.01, "ses:1": 0.99, "ses:2": 0.95}
        out = relevance.select(pools, kinds(nodes).__getitem__, scores, relevance.DEFAULT_FLOORS, {"seeds": 8, "results": 8, "sessions": 8})
        self.assertEqual(out, {"seeds": [], "results": [], "sessions": ["ses:1", "ses:2"]})
        low = relevance.select(pools, kinds(nodes).__getitem__, {"fact:1": 0.01, "ses:1": 0.99, "ses:2": 0.2},
                               relevance.DEFAULT_FLOORS, {"seeds": 8, "results": 8, "sessions": 8})
        self.assertEqual(low["sessions"], ["ses:1"])                                 # a session has its own floor 0.30

    def test_floors_from_override_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "relevance.json"
            cfg = relevance.load_config(p)                                            # no file: the defaults
            self.assertEqual(cfg["floors"], relevance.DEFAULT_FLOORS)
            self.assertTrue(cfg["enabled"])
            p.write_text(json.dumps({"seeds": 0.5, "graph": 0.6, "qmd": 0.7, "sessions": 0.8, "endpoint": "http://127.0.0.1:9/rerank",
                                     "enabled": True, "junk": 1}), encoding="utf-8")
            cfg = relevance.load_config(p)
            self.assertEqual(cfg["floors"], {"seeds": 0.5, "graph": 0.6, "qmd": 0.7, "sessions": 0.8, "qmd_short": 0.25})   # qmd_short is not in the file: the default stays
            self.assertEqual(cfg["endpoint"], "http://127.0.0.1:9/rerank")
            self.assertEqual(cfg, relevance.load_config(p))                           # a stable read
            p.write_text(json.dumps({"seeds": 1.5, "graph": "0.6", "qmd": True, "sessions": -1, "endpoint": "nope", "enabled": "yes"}),
                         encoding="utf-8")
            cfg = relevance.load_config(p)                                            # wrong values keep the defaults
            self.assertEqual(cfg["floors"], relevance.DEFAULT_FLOORS)
            self.assertEqual(cfg["endpoint"], relevance.DEFAULT_ENDPOINT)
            self.assertTrue(cfg["enabled"])
            self.assertEqual(len(cfg["warnings"]), 6)
            p.write_text("{not json", encoding="utf-8")
            cfg = relevance.load_config(p)
            self.assertEqual(cfg["floors"], relevance.DEFAULT_FLOORS)
            self.assertEqual(len(cfg["warnings"]), 1)
            # the file is what the filter applies: 0.3 is below the seeds floor 0.5 from the file
            nodes = {"fact:1": node("fact"), "fact:2": node("fact")}
            p.write_text(json.dumps({"seeds": 0.5}), encoding="utf-8")
            f = relevance.RelevanceFilter(relevance.load_config(p), scorer=Scorer({"fact:1": 0.3, "fact:2": 0.6}),
                                          log=logging.getLogger("lim-graph.test"))
            out = f.apply("q", {"seeds": ["fact:1", "fact:2"], "results": []}, kinds(nodes).__getitem__, lambda n: n,
                          {"seeds": 8, "results": 8, "sessions": 8})
            self.assertEqual(out["seeds"], ["fact:2"])
            self.assertEqual(out["floors"], {"seeds": 0.5, "graph": 0.03, "qmd": 0.30, "sessions": 0.30, "qmd_short": 0.25})
            self.assertEqual(out["relevance"], {"fact:2": 0.6})
            self.assertEqual((out["status"], out["warning"]), ("on", None))

    def test_disabled_by_override(self):
        nodes = {"fact:1": node("fact"), "fact:2": node("fact")}
        f = relevance.RelevanceFilter(dict(CFG, enabled=False), scorer=Scorer({"fact:1": 0.3, "fact:2": 0.6}),
                                      log=logging.getLogger("lim-graph.test"))
        out = f.apply("q", {"seeds": ["fact:1", "fact:2"], "results": []}, kinds(nodes).__getitem__, lambda n: n,
                      {"seeds": 8, "results": 8, "sessions": 8})
        self.assertEqual((out["status"], out["floors"], out["seeds"]), ("off", {}, ["fact:1", "fact:2"]))
        self.assertEqual(out["relevance"], {"fact:1": None, "fact:2": None})
        self.assertEqual(f.scorer.calls, [])                                          # the reranker is not asked

    def test_an_empty_pool_reports_the_local_floors_though_nobody_answered(self):
        """A cloud-capable reranker says ``used == cloud`` right after ``reset``; with nothing to score nobody was asked —
        the output shows the local set, not ``floors_cloud``."""
        class CloudLike:
            used, note = relevance.CLOUD, None

            def reset(self):
                pass

            def score(self, query, texts):
                return [0.9] * len(texts)

        f = relevance.RelevanceFilter(dict(CFG, floors_cloud={"seeds": 0.9}), scorer=CloudLike(),
                                      log=logging.getLogger("lim-graph.test"))
        self.assertNotEqual(f.floors, f.floors_cloud)
        out = f.apply("q", {"seeds": [], "results": []}, lambda n: "fact", lambda n: n, {"seeds": 8, "results": 8, "sessions": 8})
        self.assertEqual((out["status"], out["floors"], out["relevance"]), ("on", f.floors, {}))
        out = f.apply("q", {"seeds": ["fact:1"], "results": []}, lambda n: "fact", lambda n: n, {"seeds": 8, "results": 8, "sessions": 8})
        self.assertEqual((out["status"], out["floors"]), ("on", f.floors_cloud))       # answered by the cloud: its set

    def test_unavailable_reranker_keeps_everything_unfiltered(self):
        nodes = {"fact:1": node("fact"), "fact:2": node("fact"), "ent:1": node("entity"), "ses:1": node("session"), "doc:1": node("doc")}
        pools = {"seeds": ["fact:1", "fact:2", "ent:1", "ses:1"], "results": ["doc:1"]}
        records = []

        class Grab(logging.Handler):
            def emit(self, record):
                records.append(record.getMessage())

        log = logging.getLogger("lim-graph.test.unavailable")
        log.addHandler(Grab())
        f = relevance.RelevanceFilter(dict(CFG), scorer=Scorer(relevance.RerankUnavailable("ConnectionRefusedError: refused")), log=log)
        out = f.apply("q", pools, kinds(nodes).__getitem__, lambda n: n, {"seeds": 8, "results": 8, "sessions": 8})
        self.assertEqual(out["status"], "unavailable")
        self.assertEqual(out["floors"], {})
        self.assertIn("unavailable", out["warning"])
        self.assertEqual(out["seeds"], ["fact:1", "fact:2", "ent:1"])               # native cut, nothing dropped
        self.assertEqual(out["results"], ["doc:1"])
        self.assertEqual(out["sessions"], ["ses:1"])
        self.assertTrue(all(v is None for v in out["relevance"].values()))
        self.assertEqual(set(out["relevance"]), {"fact:1", "fact:2", "ent:1", "doc:1", "ses:1"})
        self.assertTrue(records and "unavailable" in records[-1], records)         # a warning in the log
        # a short or non-numeric answer is unavailable too
        f.scorer = Scorer([0.5])                                                     # one score for three documents
        out = f.apply("q", pools, kinds(nodes).__getitem__, lambda n: n, {"seeds": 8, "results": 8, "sessions": 8})
        self.assertEqual((out["status"], out["seeds"]), ("unavailable", ["fact:1", "fact:2", "ent:1"]))

    def test_any_exception_of_the_scorer_is_unavailable(self):
        """The scorer raised an HTTP-reading exception of the client (neither OSError nor ValueError) or anything
        else: the status is unavailable with a warning, the output goes out unfiltered in native order."""
        nodes = {"fact:1": node("fact"), "fact:2": node("fact")}
        pools = {"seeds": ["fact:1", "fact:2"], "results": []}
        for err in (http.client.IncompleteRead(b"partial"), http.client.LineTooLong("4000"), RuntimeError("boom")):
            f = relevance.RelevanceFilter(dict(CFG), scorer=Scorer(err), log=logging.getLogger("lim-graph.test"))
            out = f.apply("q", pools, kinds(nodes).__getitem__, lambda n: n, {"seeds": 8, "results": 8, "sessions": 8})
            self.assertEqual((out["status"], out["seeds"], out["floors"]), ("unavailable", ["fact:1", "fact:2"], {}), repr(err))
            self.assertIn("unavailable", out["warning"])
            self.assertIn(type(err).__name__, out["warning"])

    def test_nothing_to_score_is_on_without_reranker(self):
        nodes = {"ent:1": node("entity")}
        f = relevance.RelevanceFilter(dict(CFG), scorer=Scorer({}), log=logging.getLogger("lim-graph.test"))
        out = f.apply("q", {"seeds": ["ent:1"], "results": []}, kinds(nodes).__getitem__, lambda n: n,
                      {"seeds": 8, "results": 8, "sessions": 8})
        self.assertEqual((out["status"], out["seeds"], out["relevance"], out["floors"]), ("on", ["ent:1"], {"ent:1": None}, relevance.DEFAULT_FLOORS))
        self.assertEqual(f.scorer.calls, [])

    # ---- the structure of the memory: the short question, the variants of the question, the diversification by folder ----
    CAPS = {"seeds": 8, "results": 8, "sessions": 8}
    LOG = logging.getLogger("lim-graph.test")

    def test_short_question_over_notes_lowers_the_floor_of_its_documents(self):
        F = relevance.DEFAULT_FLOORS
        self.assertEqual((F["qmd_short"], relevance.FLOOR_KEYS), (0.25, ("seeds", "graph", "qmd", "sessions", "qmd_short")))
        self.assertEqual(relevance.floor_for("doc", "results", F, n_tokens=3, section="notes"), 0.25)   # a short question
        self.assertEqual(relevance.floor_for("doc", "seeds", F, n_tokens=1, section="notes"), 0.25)
        self.assertEqual(relevance.floor_for("doc", "results", F, n_tokens=4, section="notes"), 0.30)   # a long question
        self.assertEqual(relevance.floor_for("doc", "results", F, n_tokens=1), 0.30)                      # no section — as ever
        self.assertEqual(relevance.floor_for("doc", "results", F, section="notes"), 0.30)                 # no number of words — as ever
        self.assertEqual(relevance.floor_for("doc", "results", F, n_tokens=1, section="tasks"), 0.30)    # another section
        self.assertEqual(relevance.floor_for("doc", "results", F, n_tokens=5, section="notes", short_max_tokens=5), 0.25)
        self.assertEqual(relevance.floor_for("qmd", "results", F, n_tokens=2, section="notes"), 0.25)    # the channel names the document too
        self.assertEqual(relevance.floor_for("fact", "results", F, n_tokens=1, section="notes"), 0.03)   # only documents have the short floor
        self.assertEqual(relevance.floor_for("session", "results", F, n_tokens=1, section="notes"), 0.30)
        self.assertIsNone(relevance.floor_for("entity", "results", F, n_tokens=1, section="notes"))
        old = {k: v for k, v in F.items() if k != "qmd_short"}                     # a floors dictionary without the new key
        self.assertEqual(relevance.floor_for("doc", "results", old, n_tokens=1, section="notes"), 0.30)
        self.assertEqual((relevance.count_tokens("calendar?"), relevance.count_tokens("when is calendar back?"),
                          relevance.count_tokens("calendar — ?"), relevance.count_tokens("")), (1, 4, 1, 0))

    def test_select_lowers_the_floor_only_for_the_notes_documents_of_a_short_question(self):
        A, B, C = "doc:notes/a.md", "doc:tasks/b.md", "doc:notes/c.md"
        nodes = {A: node("doc"), B: node("doc"), C: node("doc"), "fact:1": node("fact")}
        pools = {"seeds": [], "results": [A, B, C, "fact:1"]}
        scores = {A: 0.27, B: 0.27, C: 0.10, "fact:1": 0.02}
        out = relevance.select(pools, kinds(nodes).__getitem__, scores, relevance.DEFAULT_FLOORS, self.CAPS)
        self.assertEqual(out["results"], [])                                   # 0.27 is below the document floor 0.30, the fact below 0.03
        out = relevance.select(pools, kinds(nodes).__getitem__, scores, relevance.DEFAULT_FLOORS, self.CAPS, n_tokens=2, section="notes")
        self.assertEqual(out["results"], [A, B])                              # the section for the whole pool: every document by 0.25; c (0.10) is below
        out = relevance.select(pools, kinds(nodes).__getitem__, scores, relevance.DEFAULT_FLOORS, self.CAPS, n_tokens=4, section="notes")
        self.assertEqual(out["results"], [])                                   # a long question: 0.30
        out = relevance.select(pools, kinds(nodes).__getitem__, scores, relevance.DEFAULT_FLOORS, self.CAPS, n_tokens=2,
                               section=lambda n: "notes" if n != B else "tasks")  # the section as a function of a node
        self.assertEqual(out["results"], [A])                                  # the notes document by 0.25, the tasks document by 0.30

    def test_apply_lowers_the_floor_of_a_short_question_when_the_section_is_named(self):
        A = "doc:notes/a.md"
        nodes = {A: node("doc"), "fact:1": node("fact")}
        pools = {"seeds": ["fact:1"], "results": [A]}
        f = relevance.RelevanceFilter(dict(CFG), scorer=Scorer({A: 0.27, "fact:1": 0.9}), log=self.LOG)
        out = f.apply("calendar?", pools, kinds(nodes).__getitem__, lambda n: n, self.CAPS)
        self.assertEqual((out["results"], out["status"]), ([], "on"))          # as ever: 0.27 is below 0.30
        out = f.apply("calendar?", pools, kinds(nodes).__getitem__, lambda n: n, self.CAPS, section="notes")
        self.assertEqual((out["results"], out["relevance"]), ([A], {"fact:1": 0.9, A: 0.27}))
        out = f.apply("when is calendar back?", pools, kinds(nodes).__getitem__, lambda n: n, self.CAPS, section="notes")
        self.assertEqual(out["results"], [])                                   # four words — not a short question
        out = f.apply("calendar?", pools, kinds(nodes).__getitem__, lambda n: n, self.CAPS, section="notes", n_tokens=4)
        self.assertEqual(out["results"], [])                                   # the number of words is given by the caller
        self.assertEqual(len(f.scorer.calls), 4)                               # one ask of the reranker per call, as ever
        off = relevance.RelevanceFilter(dict(CFG, short_max_tokens=0), scorer=Scorer({A: 0.27, "fact:1": 0.9}), log=self.LOG)
        out = off.apply("calendar?", pools, kinds(nodes).__getitem__, lambda n: n, self.CAPS, section="notes")
        self.assertEqual(out["results"], [])                                   # the rule is turned off by the configuration
        self.assertEqual((off.short_max_tokens, len(off.scorer.calls)), (0, 1))

    def test_variants_of_the_question_score_by_the_maximum(self):
        A, B, F1 = "doc:notes/a.md", "doc:notes/b.md", "fact:1"
        nodes = {A: node("doc"), B: node("doc"), F1: node("fact")}
        pools = {"seeds": [F1], "results": [A, B]}
        expanded = "calendar (agenda, planner)"
        table = {("calendar", A): 0.10, (expanded, A): 0.90, ("calendar", B): 0.50, (expanded, B): 0.20,
                 ("calendar", F1): 0.60, (expanded, F1): 0.40}
        f = relevance.RelevanceFilter(dict(CFG), scorer=VariantScorer(table), log=self.LOG)
        out = f.apply("calendar", pools, kinds(nodes).__getitem__, lambda n: n, self.CAPS)
        self.assertEqual((out["results"], out["relevance"]), ([B], {F1: 0.6, B: 0.5}))   # without the variants a (0.10) is below 0.30
        self.assertEqual(f.scorer.calls, [("calendar", [F1, A, B])])
        out = f.apply("calendar", pools, kinds(nodes).__getitem__, lambda n: n, self.CAPS, variants=[expanded])
        self.assertEqual(out["results"], [A, B])                              # a is lifted by the expanded question, the native order is kept
        self.assertEqual(out["relevance"], {F1: 0.6, A: 0.9, B: 0.5})         # the maximum over the variants
        self.assertEqual(f.scorer.calls[1:], [("calendar", [F1, A, B]), (expanded, [F1, A, B])])   # every variant — against every document of the pool
        f.scorer.calls.clear()
        out = f.apply("calendar", pools, kinds(nodes).__getitem__, lambda n: n, self.CAPS, variants=expanded)
        self.assertEqual((out["results"], f.scorer.calls), ([A, B], [("calendar", [F1, A, B]), (expanded, [F1, A, B])]))   # a single string is one variant
        f.scorer.calls.clear()
        out = f.apply("calendar", pools, kinds(nodes).__getitem__, lambda n: n, self.CAPS, variants=["calendar", expanded, "", expanded, 5])
        self.assertEqual((out["results"], f.scorer.calls), ([A, B], [("calendar", [F1, A, B]), (expanded, [F1, A, B])]))   # the question in the list is not asked twice, not a string — skipped
        f.scorer.calls.clear()
        out = f.apply("calendar", pools, kinds(nodes).__getitem__, lambda n: n, self.CAPS, variants=[])
        self.assertEqual((out["results"], f.scorer.calls), ([B], [("calendar", [F1, A, B])]))   # no variants — one ask, as ever

        class Second:
            """Answers the first ask, fails on the second (the variant)."""
            calls = 0

            def score(self, query, texts):
                self.calls += 1
                if self.calls > 1:
                    raise relevance.RerankUnavailable("timeout: timed out")
                return [table.get((query, t), 0.0) for t in texts]

        f.scorer = Second()
        out = f.apply("calendar", pools, kinds(nodes).__getitem__, lambda n: n, self.CAPS, variants=[expanded])
        self.assertEqual((out["status"], out["results"], out["floors"]), ("unavailable", [A, B], {}))   # as ever: unfiltered, in native order
        self.assertIn("unavailable", out["warning"])
        self.assertEqual(out["relevance"], {F1: None, A: None, B: None})
        f.scorer = VariantScorer(table)
        f.scorer.score = lambda query, texts: [0.5]                             # a short answer under a variant is unavailable too
        out = f.apply("calendar", pools, kinds(nodes).__getitem__, lambda n: n, self.CAPS, variants=[expanded])
        self.assertEqual((out["status"], out["results"]), ("unavailable", [A, B]))

    def test_folder_of_a_document_by_its_path(self):
        fo = relevance.folder_of
        self.assertEqual(fo("qmd://research/2030-01-02-search/30-Project.md"), "research/2030-01-02-search")   # the topic
        self.assertEqual(fo("research/2030-01-02-search/subfolder/x.md"), "research/2030-01-02-search")
        self.assertEqual(fo("qmd://sources/2030-01-02-search/files/alpha/raw/x.md"), "sources/2030-01-02-search/alpha")   # the package
        self.assertEqual(fo("doc:sources/2030-01-05-tables/files/first-package/findings.md"), "sources/2030-01-05-tables/first-package")
        self.assertEqual(fo("owner/projects/findings/x.md"), "owner/projects/findings")       # otherwise the directory
        self.assertEqual(fo("doc:notes/removed/gone.md"), "notes/removed")
        for p in ("notes/old.md", "qmd://notes/old.md", "doc:notes/old.md", "research/x.md", "old.md",
                  "fact:12", "", None):
            self.assertIsNone(fo(p), p)                                     # the root of a collection, no collection at all

    def test_select_keeps_at_most_per_folder_documents_of_one_folder(self):
        g = [f"doc:sources/topic/files/alpha/raw/{i}.md" for i in (1, 2, 3)]
        l = "doc:sources/topic/files/beta/raw/1.md"
        r = [f"doc:research/search/{i}.md" for i in (1, 2, 3)] + ["doc:research/graphs/1.md"]
        n = [f"doc:notes/{i}.md" for i in (1, 2, 3)]
        order = g + [l] + r + n
        nodes = {x: node("doc") for x in order}
        pools = {"seeds": [], "results": order}
        scores = {x: 0.9 for x in order}
        caps = {"seeds": 8, "results": 6, "sessions": 8}
        out = relevance.select(pools, kinds(nodes).__getitem__, scores, relevance.DEFAULT_FLOORS, caps)
        self.assertEqual(out["results"], order[:6])                            # as ever: the native cut
        out = relevance.select(pools, kinds(nodes).__getitem__, scores, relevance.DEFAULT_FLOORS, caps, per_folder=2)
        self.assertEqual(out["results"], order[:6])                            # without the paths there is nothing to diversify by
        out = relevance.select(pools, kinds(nodes).__getitem__, scores, relevance.DEFAULT_FLOORS, caps, per_folder=0, path_of=lambda x: x)
        self.assertEqual(out["results"], order[:6])                            # 0 — off
        out = relevance.select(pools, kinds(nodes).__getitem__, scores, relevance.DEFAULT_FLOORS, caps, per_folder=2, path_of=lambda x: x)
        self.assertEqual(out["results"], [g[0], g[1], l, r[0], r[1], r[3]])    # the third of alpha and of the topic are skipped, the next survivors take their places
        out = relevance.select({"seeds": g, "results": []}, kinds(nodes).__getitem__, scores, relevance.DEFAULT_FLOORS,
                               {"seeds": 3, "results": 0, "sessions": 0}, per_folder=1, path_of=lambda x: x)
        self.assertEqual(out["seeds"], g)                                     # seeds are direct hits: not diversified
        only = {"seeds": [], "results": g}
        out = relevance.select(only, kinds(nodes).__getitem__, scores, relevance.DEFAULT_FLOORS, caps, per_folder=2, path_of=lambda x: x)
        self.assertEqual(out["results"], g[:2])                                # nobody behind: the place stays free
        # a file in the root of its collection has no folder: the notes are not limited; a fact has no folder either
        nodes = {x: node("doc") for x in n} | {"fact:1": node("fact")}
        pools = {"seeds": [], "results": n + ["fact:1"]}
        out = relevance.select(pools, kinds(nodes).__getitem__, {x: 0.9 for x in list(nodes)}, relevance.DEFAULT_FLOORS,
                               {"seeds": 8, "results": 4, "sessions": 8}, per_folder=1, path_of=lambda x: x)
        self.assertEqual(out["results"], n + ["fact:1"])

    def test_apply_diversifies_the_results_by_folder(self):
        g = [f"doc:sources/topic/files/alpha/raw/{i}.md" for i in (1, 2, 3)]
        x = "doc:research/topic/1.md"
        nodes = {n: node("doc") for n in g + [x]}
        pools = {"seeds": [], "results": g + [x]}
        caps = {"seeds": 8, "results": 3, "sessions": 8}
        f = relevance.RelevanceFilter(dict(CFG), scorer=Scorer({n: 0.9 for n in nodes}), log=self.LOG)
        self.assertEqual((f.short_max_tokens, f.per_folder, f.synonyms), (3, 2, relevance.DEFAULT_SYNONYMS))   # a configuration without the new keys: the defaults
        out = f.apply("q", pools, kinds(nodes).__getitem__, lambda n: n, caps)
        self.assertEqual((out["results"], out["relevance"]), (g, {n: 0.9 for n in g}))   # no paths — as ever
        out = f.apply("q", pools, kinds(nodes).__getitem__, lambda n: n, caps, path_of=lambda n: n)
        self.assertEqual((out["results"], out["relevance"]), ([g[0], g[1], x], {g[0]: 0.9, g[1]: 0.9, x: 0.9}))   # per_folder 2 from the configuration
        out = f.apply("q", pools, kinds(nodes).__getitem__, lambda n: n, caps, path_of=lambda n: n, per_folder=0)
        self.assertEqual(out["results"], g)                                   # 0 — off
        out = f.apply("q", pools, kinds(nodes).__getitem__, lambda n: n, caps, path_of=lambda n: n, per_folder=3)
        self.assertEqual(out["results"], g)
        f = relevance.RelevanceFilter(dict(CFG, per_folder=1), scorer=Scorer({n: 0.9 for n in nodes}), log=self.LOG)
        out = f.apply("q", pools, kinds(nodes).__getitem__, lambda n: n, caps, path_of=lambda n: n)
        self.assertEqual(out["results"], [g[0], x])
        table = {(q, t): 0.9 for q in ("q", "q wider") for t in nodes}          # the diversification works together with the variants
        f = relevance.RelevanceFilter(dict(CFG), scorer=VariantScorer(table), log=self.LOG)
        out = f.apply("q", pools, kinds(nodes).__getitem__, lambda n: n, caps, variants=["q wider"], path_of=lambda n: n)
        self.assertEqual((out["results"], len(f.scorer.calls)), ([g[0], g[1], x], 2))
        f.scorer = Scorer(relevance.RerankUnavailable("ConnectionRefusedError: refused"))   # the reranker is down: no floor, no diversification
        out = f.apply("q", pools, kinds(nodes).__getitem__, lambda n: n, caps, path_of=lambda n: n)
        self.assertEqual((out["status"], out["results"]), ("unavailable", g))

    def test_new_keys_from_the_override_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "relevance.json"
            cfg = relevance.load_config(p)                                    # no file: the defaults
            self.assertEqual((cfg["floors"]["qmd_short"], cfg["short_max_tokens"], cfg["per_folder"], cfg["synonyms"]), (0.25, 3, 2, relevance.DEFAULT_SYNONYMS))
            p.write_text(json.dumps({"qmd_short": 0.28, "short_max_tokens": 4, "per_folder": 1,
                                     "synonyms": {"terminal": ["shell", "console"], "search models": "qmd"}}), encoding="utf-8")
            cfg = relevance.load_config(p)
            self.assertEqual(cfg["floors"], dict(relevance.DEFAULT_FLOORS, qmd_short=0.28))
            self.assertEqual((cfg["short_max_tokens"], cfg["per_folder"], cfg["warnings"]), (4, 1, []))
            syn = {**relevance.DEFAULT_SYNONYMS, "terminal": ["shell", "console"], "search models": ["qmd"]}   # the file over the built-ins, term by term
            self.assertEqual(cfg["synonyms"], syn)                            # a single string is a list of one
            f = relevance.RelevanceFilter(cfg, scorer=Scorer({}), log=self.LOG)
            self.assertEqual((f.short_max_tokens, f.per_folder, f.synonyms), (4, 1, syn))
            f.synonyms["terminal"].append("x")
            self.assertEqual(f.synonyms["terminal"], ["shell", "console"])    # a copy every time
            self.assertEqual(relevance.load_config(p)["synonyms"], syn)      # a stable read
            p.write_text(json.dumps({"qmd_short": 1.5, "short_max_tokens": True, "per_folder": -1,
                                     "synonyms": {"": ["x"], "terminal": 5}}), encoding="utf-8")
            cfg = relevance.load_config(p)                                    # wrong values keep the defaults
            self.assertEqual(cfg["floors"], relevance.DEFAULT_FLOORS)
            self.assertEqual((cfg["short_max_tokens"], cfg["per_folder"], cfg["synonyms"]), (3, 2, relevance.DEFAULT_SYNONYMS))
            self.assertEqual(len(cfg["warnings"]), 4)
            self.assertTrue(any("qmd_short" in w for w in cfg["warnings"]))
            f = relevance.RelevanceFilter(cfg, scorer=Scorer({}), log=self.LOG)
            self.assertEqual((f.short_max_tokens, f.per_folder, f.synonyms), (3, 2, relevance.DEFAULT_SYNONYMS))
            p.write_text(json.dumps({"synonyms": {"terminal": []}}), encoding="utf-8")
            cfg = relevance.load_config(p)                                    # an empty list is a valid value
            self.assertEqual((cfg["synonyms"], cfg["warnings"]), ({**relevance.DEFAULT_SYNONYMS, "terminal": []}, []))   # the file removes one built-in term, the rest stay

    def test_chunk_sections_from_the_override_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "relevance.json"
            cfg = relevance.load_config(p)                                    # no file: the default
            self.assertEqual(cfg["chunk_sections"], list(relevance.DEFAULT_CHUNK_SECTIONS))
            self.assertEqual(relevance.RelevanceFilter({}).chunk_sections, list(relevance.DEFAULT_CHUNK_SECTIONS))   # a configuration without the key
            p.write_text(json.dumps({"chunk_sections": ["journal", "system"]}), encoding="utf-8")
            cfg = relevance.load_config(p)
            self.assertEqual((cfg["chunk_sections"], cfg["warnings"]), (["journal", "system"], []))
            f = relevance.RelevanceFilter(cfg, scorer=Scorer({}), log=self.LOG)
            self.assertEqual(f.chunk_sections, ["journal", "system"])
            f.chunk_sections.append("x")
            self.assertEqual(f.chunk_sections, ["journal", "system"])        # a copy every time
            p.write_text(json.dumps({"chunk_sections": "journal"}), encoding="utf-8")
            cfg = relevance.load_config(p)                                    # a wrong value keeps the default
            self.assertEqual((cfg["chunk_sections"], len(cfg["warnings"])), (list(relevance.DEFAULT_CHUNK_SECTIONS), 1))
            p.write_text(json.dumps({"chunk_sections": ["", 3]}), encoding="utf-8")
            self.assertEqual(relevance.load_config(p)["chunk_sections"], list(relevance.DEFAULT_CHUNK_SECTIONS))
            p.write_text(json.dumps({"chunk_sections": []}), encoding="utf-8")
            cfg = relevance.load_config(p)                                    # an empty list is a valid value: the chunks are off in every section
            self.assertEqual((cfg["chunk_sections"], cfg["warnings"]), ([], []))


class Server:
    """A local stand-in for a reranker service in the Cohere format — the local one, or the cloud (a request with a model
    is answered as the cloud: with ``usage``; the headers of every request are kept in ``headers_seen``).
    Modes: ok (the answer in reverse order, the scores (len − i)/100 · scale), garbage (HTML), short (a score missing),
    truncate (Content-Length beyond the body), bad_index, 503 (an error status). ``delay`` — seconds before the answer."""

    def __init__(self, mode="ok", scale=1.0, delay=0.0):
        self.requests, self.mode, self.headers_seen = [], mode, []
        self.scale, self.delay = scale, delay
        server = self

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                server.headers_seen.append({k: v for k, v in self.headers.items()})
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                server.requests.append(body)
                docs = body["documents"]
                code = 200
                if server.mode == "503":
                    out, kind = b'{"error":{"message":"upstream down","code":503}}', "application/json"
                    code = 503
                elif server.mode == "garbage":
                    out, kind = b"<html>502 Bad Gateway</html>", "text/html"
                elif server.mode == "short":                                      # one score is missing
                    res = [{"index": i, "relevance_score": 0.5} for i in range(len(docs) - 1)]
                    out, kind = json.dumps({"results": res}).encode(), "application/json"
                elif server.mode == "truncate":                                   # Content-Length beyond the body: the read is incomplete
                    res = [{"index": i, "relevance_score": 0.5} for i in range(len(docs))]
                    out, kind = json.dumps({"results": res}).encode(), "application/json"
                elif server.mode == "bad_index":
                    out, kind = json.dumps({"results": [{"index": len(docs), "relevance_score": 0.5}]}).encode(), "application/json"
                else:                                                             # the answer comes in reverse order
                    res = [{"index": i, "relevance_score": round(server.scale * (len(docs) - i) / 100, 6)} for i in range(len(docs) - 1, -1, -1)]
                    answer = {"model": "stand-in", "results": res}
                    if "model" in body:                                           # a request of the cloud: the answer reports its tokens
                        answer["usage"] = {"prompt_tokens": 10 * len(docs), "total_tokens": 10 * len(docs) + 5}
                    out, kind = json.dumps(answer).encode(), "application/json"
                if server.delay:
                    time.sleep(server.delay)
                self.send_response(code)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(out) + (10 if server.mode == "truncate" else 0)))
                self.end_headers()
                try:
                    self.wfile.write(out)
                except OSError:                       # the client gave up meanwhile (the probe of a timeout)
                    pass

            def log_message(self, *args):
                pass

        self.http = HTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.http.server_port}/v1/rerank"
        self.thread = threading.Thread(target=self.http.serve_forever, daemon=True)
        self.thread.start()

    def close(self):
        self.http.shutdown()
        self.http.server_close()


class Client(unittest.TestCase):
    """The real client against a local server: batching, indexes, unavailability."""

    @classmethod
    def setUpClass(cls):
        cls.server = Server()

    @classmethod
    def tearDownClass(cls):
        cls.server.close()

    def test_indexes_over_32_documents(self):
        n = 70
        texts = [f"document {i}" for i in range(n)]
        scores = relevance.Reranker(self.server.url, timeout=5, batch=32).score("question", texts)
        self.assertEqual(len(scores), n)
        self.assertEqual([len(b["documents"]) for b in self.server.requests], [32, 32, 6])
        self.assertTrue(all(b["top_n"] == len(b["documents"]) and b["query"] == "question" for b in self.server.requests))
        # the server answers in reverse order inside every batch: every score must land on its own document
        start = 0
        for b in self.server.requests:
            size = len(b["documents"])
            for i in range(size):
                self.assertAlmostEqual(scores[start + i], (size - i) / 100, places=6, msg=f"document {start + i}")
            start += size
        self.assertEqual(self.server.requests[0]["documents"], texts[:32])
        self.assertEqual(self.server.requests[2]["documents"], texts[64:])

    def test_one_request_up_to_32(self):
        self.server.requests.clear()
        scores = relevance.Reranker(self.server.url, timeout=5, batch=32).score("q", ["a", "b"])
        self.assertEqual(scores, [0.02, 0.01])
        self.assertEqual(len(self.server.requests), 1)

    def test_bad_answers_are_unavailable(self):
        for mode in ("garbage", "short", "bad_index"):
            server = Server(mode)
            try:
                with self.assertRaises(relevance.RerankUnavailable):
                    relevance.Reranker(server.url, timeout=5).score("q", ["a", "b", "c"])
            finally:
                server.close()
        with self.assertRaises(relevance.RerankUnavailable):                       # nobody listens there
            relevance.Reranker("http://127.0.0.1:9/rerank", timeout=3).score("q", ["a"])
        self.assertEqual(relevance.Reranker(self.server.url, timeout=5).score("q", []), [])   # nothing to ask

    def test_unreadable_answer_is_unavailable(self):
        """The client breaks while reading the answer (http.client.HTTPException — neither OSError nor ValueError):
        RerankUnavailable, not a traceback."""
        server = Server("truncate")
        try:
            with self.assertRaises(relevance.RerankUnavailable) as cm:
                relevance.Reranker(server.url, timeout=5).score("q", ["a", "b"])
        finally:
            server.close()
        self.assertIn("IncompleteRead", str(cm.exception))


class Recall(unittest.TestCase):
    """The working recall with the floor: shape of the output, nothing_found, sessions, rendering."""

    def graph(self, scores, seeds, rank, extra=None, config=None):
        nodes = {n: node("fact", n) for n in list(seeds) + [x for x in rank if x.startswith("fact:")]}
        nodes.update(extra or {})
        return make_service(scores, seeds, rank, nodes, config)

    def test_all_below_floors_gives_empty_output_and_nothing_found(self):
        svc = self.graph({"fact:1": 0.0, "fact:2": 0.0, "fact:3": 0.0}, {"fact:1": 0.9}, {"fact:2": 0.5, "fact:3": 0.4})
        r = svc.recall("what about the phone", limit=5)
        self.assertEqual((r["seeds"], r["results"], r["sessions"]), ([], [], []))
        self.assertTrue(r["nothing_found"])
        self.assertEqual((r["relevance_filter"], r["floors"]), ("on", relevance.DEFAULT_FLOORS))
        self.assertNotIn("warning", r)
        text = core.render_recall(r, svc)
        self.assertIn("NOTHING FOUND", text)
        self.assertIn("Direct hits (0)", text)
        self.assertIn("floors: seeds 0.02, graph 0.03, documents 0.30, sessions 0.30", text)

    def test_backfill_and_order_in_the_working_recall(self):
        seeds = {f"fact:{i}": 1.0 - i / 100 for i in range(1, 11)}                # native order fact:1 … fact:10
        rank = {"fact:11": 0.50, "fact:12": 0.49, "fact:13": 0.48, "fact:14": 0.47}
        scores = {"fact:1": 0.9, "fact:2": 0.019, "fact:3": 0.5, "fact:4": 0.4, "fact:5": 0.3, "fact:6": 0.2,
                  "fact:7": 0.1, "fact:8": 0.05, "fact:9": 0.03, "fact:10": 0.025,
                  "fact:11": 0.5, "fact:12": 0.02, "fact:13": 0.99, "fact:14": 0.9}
        svc = self.graph(scores, seeds, rank)
        r = svc.recall("what about the phone", limit=3)
        self.assertEqual([n for _, n in r["seeds"]], ["fact:1", "fact:3", "fact:4", "fact:5", "fact:6", "fact:7", "fact:8", "fact:9"])
        self.assertEqual([x["node"] for x in r["results"]], ["fact:13", "fact:14", "fact:11"])   # fact:12 dropped, fact:14 pulled in; by the score of the reranker
        self.assertFalse(r["nothing_found"])
        self.assertEqual(r["relevance"], {"fact:1": 0.9, "fact:3": 0.5, "fact:4": 0.4, "fact:5": 0.3, "fact:6": 0.2,
                                          "fact:7": 0.1, "fact:8": 0.05, "fact:9": 0.03})
        self.assertEqual([x["relevance"] for x in r["results"]], [0.99, 0.9, 0.5])
        self.assertEqual(len(svc._rel.scorer.calls), 1)                            # one pool, scored in one go
        self.assertEqual(len(svc._rel.scorer.calls[0]), 14)
        for s, n in r["seeds"]:
            self.assertEqual(s, round(seeds[n], 3))                               # the seed weight is kept as it was

    def test_relevance_is_rounded_to_three(self):
        svc = self.graph({"fact:1": 0.1234567}, {"fact:1": 0.9}, {})
        r = svc.recall("what about the phone")
        self.assertEqual(r["relevance"], {"fact:1": 0.123})
        text = core.render_recall(r, svc)
        self.assertIn("relevance 0.123", text)

    def test_sessions_go_to_their_own_list(self):
        extra = {"ses:1": node("session", "ses:1", source="cli", date="2030-01-01"), "ses:2": node("session", "ses:2", source="cli", date=""),
                 "ent:1": node("entity", "Entity")}
        seeds = {"fact:1": 0.9, "ses:1": 0.5, "ent:1": 0.7}
        rank = {"ses:2": 0.6}
        scores = {"fact:1": 0.005, "ses:1": 0.95, "ses:2": 0.31}
        svc = self.graph(scores, seeds, rank, extra)
        r = svc.recall("what about the phone", limit=4)
        self.assertEqual([n for _, n in r["seeds"]], ["ent:1"])                     # the entity stays; the session left the seeds
        self.assertEqual(r["results"], [])
        self.assertEqual([(x["node"], x["via"], x["relevance"]) for x in r["sessions"]], [("ses:1", "seeds", 0.95), ("ses:2", "graph", 0.31)])
        self.assertTrue(r["nothing_found"])                                        # sessions never make a «found»
        self.assertEqual(r["relevance"], {"ent:1": None})
        text = core.render_recall(r, svc)
        self.assertIn("Sessions (2) — for reference, not counted as a find", text)
        self.assertIn("NOTHING FOUND", text)
        self.assertNotIn("path:", text)                                              # a graph session without a path
        r2 = svc.recall("what about the phone", limit=4, kinds=["fact", "doc"])
        self.assertEqual(r2["sessions"], [])                                       # sessions are not asked for

    def test_unavailable_reranker_in_the_working_recall(self):
        seeds = {"fact:1": 0.9, "fact:2": 0.8}
        rank = {"fact:3": 0.5}
        svc = self.graph(relevance.RerankUnavailable("timeout: timed out"), seeds, rank)
        r = svc.recall("what about the phone", limit=5)
        self.assertEqual((r["relevance_filter"], r["floors"]), ("unavailable", {}))
        self.assertIn("unavailable", r["warning"])
        self.assertEqual([n for _, n in r["seeds"]], ["fact:1", "fact:2"])        # unfiltered, native order
        self.assertEqual([x["node"] for x in r["results"]], ["fact:3"])
        self.assertEqual(r["relevance"], {"fact:1": None, "fact:2": None})
        self.assertTrue(all(x["relevance"] is None for x in r["results"]))
        self.assertFalse(r["nothing_found"])
        text = core.render_recall(r, svc)
        self.assertIn("UNAVAILABLE — output unfiltered", text)
        self.assertNotIn("NOTHING FOUND", text)

    def test_unreadable_answer_in_the_working_recall(self):
        """The client broke while reading the answer (http.client.HTTPException): the recall answers unfiltered with
        a warning instead of a traceback."""
        svc = self.graph(http.client.IncompleteRead(b"partial"), {"fact:1": 0.9}, {"fact:2": 0.5})
        r = svc.recall("what about the phone", limit=5)
        self.assertEqual((r["relevance_filter"], r["seeds"]), ("unavailable", [(0.9, "fact:1")]))
        self.assertEqual([x["node"] for x in r["results"]], ["fact:2"])        # unfiltered, native order
        self.assertIn("IncompleteRead", r["warning"])
        self.assertIn("UNAVAILABLE — output unfiltered", core.render_recall(r, svc))

    def test_override_file_reaches_the_working_recall(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "relevance.json"
            p.write_text(json.dumps({"seeds": 0.95}), encoding="utf-8")
            svc = self.graph({"fact:1": 0.9}, {"fact:1": 0.9}, {}, config=relevance.load_config(p))
            r = svc.recall("what about the phone")
            self.assertEqual((r["seeds"], r["nothing_found"], r["floors"]["seeds"]), ([], True, 0.95))

    def test_no_seeds_is_nothing_found(self):
        svc = self.graph({}, {}, {}, extra={"ent:9": node("entity", "Entity")})  # a graph, but nothing matches
        r = svc.recall("what about the phone")
        self.assertEqual((r["seeds"], r["results"], r["sessions"], r["nothing_found"], r["relevance_filter"]), ([], [], [], True, "on"))
        self.assertTrue(any("no seeds found" in n for n in r["notes"]))


class Status(unittest.TestCase):
    """The status of a document is not its relevance: retired → its own list and never a «found»; candidate → a mark."""

    OLD, NEW, CAND, GONE = ("doc:notes/old.md", "doc:notes/new.md", "doc:notes/cand.md",
                            "doc:notes/removed/gone.md")

    @staticmethod
    def doc(nid: str, title: str) -> dict:
        return node("doc", title, collection="notes", path=nid.split("/", 1)[1])

    def service(self, scores, seeds, rank, nodes):
        tmp = Path(tempfile.mkdtemp(prefix="lim-status-test-"))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        make_index(tmp / "index.sqlite", DOCS)
        svc = make_service(scores, seeds, rank, nodes)
        svc.p["qmd_index"] = tmp / "index.sqlite"
        texts = svc._recall_texts(list(scores))                 # the stand-in reranker answers by the text it is given
        svc._rel.scorer = Scorer({texts[n]: v for n, v in scores.items()})
        return svc

    def test_doc_status_by_markers_case_insensitive_and_by_path(self):
        s = relevance.doc_status
        self.assertEqual(s("# Heading\n\nStatus: no longer valid\n", "notes/x.md"), "retired")
        self.assertEqual(s("status: RETIRED", None), "retired")
        self.assertEqual(s("Status: withdrawn by the owner", ""), "retired")
        self.assertEqual((s("Status: canceled", None), s("Status: cancelled", None), s("Status: revoked", None)), ("retired",) * 3)
        self.assertEqual(s("Status: candidate", None), "candidate")
        self.assertEqual(s("Status: not confirmed by the owner", None), "candidate")
        self.assertIsNone(s("Status: active", "notes/x.md"))
        self.assertIsNone(s("Status:** prepared, waits for a decision", "owner/report.md"))   # a heading, not a status line
        self.assertIsNone(s("with the status «no longer valid»", None))                        # a mention of the status is not the status
        self.assertEqual(s("Status: candidate\nStatus: no longer valid", None), "retired")   # retired wins
        self.assertEqual(s("", "notes/removed/x.md"), "retired")
        self.assertEqual(s("", "removed/x.md"), "retired")
        self.assertIsNone(s("", "notes/removed-dir/x.md"))
        kept, retired, statuses = relevance.split_status(
            ["a", "b", "c", "fact:1"], {"a": "Status: active", "b": "Status: candidate", "c": "Status: no longer valid",
                                        "fact:1": "Status: removed"}.get,
            lambda n: None if n == "fact:1" else "notes/%s.md" % n, None)
        self.assertEqual((kept, retired, statuses), (["a", "b", "fact:1"], ["c"], {"b": "candidate"}))   # a node without a path is never checked

    def test_unreadable_index_is_a_note_and_the_status_is_by_the_title_alone(self):
        """The qmd index does not read: the documents fall back to their titles, the recall says so in its notes,
        and the marker of the body (retired) is not seen — the status is by the title alone."""
        svc = self.service({self.OLD: 0.777, "fact:1": 0.5}, {"fact:1": 0.9}, {self.OLD: 0.6},
                           {self.OLD: self.doc(self.OLD, DOCS[0][2]), "fact:1": node("fact", "Fact")})
        self.assertIsNone(svc._texts_error)                                     # the index reads: no note
        svc.p["qmd_index"].write_text("this is not a database", encoding="utf-8")           # the index stopped reading
        svc._rel.scorer = Scorer({DOCS[0][2]: 0.777, "Fact": 0.5})             # the stand-in answers by the title alone
        r = svc.recall("which version of the editor do you have?")
        note = [n for n in r["notes"] if "document texts unavailable" in n]
        self.assertTrue(note, r["notes"])
        self.assertIn("the qmd index does not read", note[0])
        self.assertIn("relevance and status by the title alone", note[0])
        self.assertIn(note[0], core.render_recall(r, svc))
        self.assertEqual(([x["node"] for x in r["results"]], [x["relevance"] for x in r["results"]]), ([self.OLD], [0.777]))
        self.assertEqual(r["retired"], [])                                      # the marker is in the body: by the title the document acts

    def test_markers_from_the_override_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "relevance.json"
            self.assertEqual(relevance.load_config(p)["markers"], relevance.DEFAULT_MARKERS)
            p.write_text(json.dumps({"retired": ["Out of date"], "candidate": []}), encoding="utf-8")
            cfg = relevance.load_config(p)
            self.assertEqual((cfg["markers"], cfg["warnings"]), ({"retired": ["Out of date"], "candidate": []}, []))
            self.assertIsNone(relevance.doc_status("Status: no longer valid", None, cfg["markers"]))   # the list replaces the default
            self.assertEqual(relevance.doc_status("Out of date", None, cfg["markers"]), "retired")
            self.assertIsNone(relevance.doc_status("Status: candidate", None, cfg["markers"]))             # an empty list turns the markers off
            p.write_text(json.dumps({"retired": "x", "candidate": ["("]}), encoding="utf-8")
            cfg = relevance.load_config(p)
            self.assertEqual(cfg["markers"], relevance.DEFAULT_MARKERS)                               # wrong values keep the defaults
            self.assertEqual(len(cfg["warnings"]), 2)
            f = relevance.RelevanceFilter(cfg, scorer=Scorer({}), log=logging.getLogger("lim-graph.test"))
            self.assertEqual(f.markers, relevance.DEFAULT_MARKERS)

    def test_retired_by_marker_leaves_the_seeds_and_never_makes_a_found(self):
        svc = self.service({self.OLD: 0.777, self.NEW: 0.9}, {self.OLD: 0.9, self.NEW: 0.8}, {},
                           {self.OLD: self.doc(self.OLD, DOCS[0][2]), self.NEW: self.doc(self.NEW, DOCS[1][2])})
        r = svc.recall("which version of the editor do you have?")
        self.assertEqual([n for _, n in r["seeds"]], [self.NEW])
        self.assertEqual([(x["node"], x["via"], x["relevance"], x["kind"]) for x in r["retired"]], [(self.OLD, "seeds", 0.777, "doc")])
        self.assertEqual((r["statuses"], r["nothing_found"], r["relevance"][self.OLD]), ({}, False, 0.777))
        text = core.render_recall(r, svc)
        self.assertIn("Direct hits (1):", text)
        self.assertIn("Retired records (1) — not counted as a find:\n1. document ", text)
        self.assertIn("— relevance 0.777", text)
        alone = self.service({self.OLD: 0.777}, {self.OLD: 0.9}, {}, {self.OLD: self.doc(self.OLD, DOCS[0][2])})
        r = alone.recall("which version of the editor do you have?")
        self.assertEqual((r["seeds"], r["results"], r["nothing_found"]), ([], [], True))   # a retired record is not a find
        self.assertEqual([x["node"] for x in r["retired"]], [self.OLD])
        self.assertIn("NOTHING FOUND", core.render_recall(r, alone))

    def test_retired_by_path_from_the_graph_results_and_candidate_with_a_mark(self):
        svc = self.service({"fact:1": 0.5, self.GONE: 0.95}, {"fact:1": 0.9}, {self.GONE: 0.6},
                           {"fact:1": node("fact", "Fact"), self.GONE: self.doc(self.GONE, DOCS[3][2])})
        r = svc.recall("what about the phone")
        self.assertEqual((r["results"], r["nothing_found"]), ([], False))        # the fact is found; the removed/ document left the results
        self.assertEqual([(x["node"], x["via"], x["relevance"]) for x in r["retired"]], [(self.GONE, "graph", 0.95)])
        svc = self.service({self.CAND: 0.9, "fact:1": 0.5, self.NEW: 0.8}, {self.CAND: 0.9, "fact:1": 0.5}, {self.NEW: 0.6, self.CAND: 0.6},
                           {self.CAND: self.doc(self.CAND, DOCS[2][2]), self.NEW: self.doc(self.NEW, DOCS[1][2]), "fact:1": node("fact", "Fact")})
        r = svc.recall("what about the phone")                                   # the candidate is a direct hit
        self.assertEqual([n for _, n in r["seeds"]], [self.CAND, "fact:1"])
        self.assertEqual([(x["node"], x.get("status")) for x in r["results"]], [(self.NEW, None)])
        self.assertEqual((r["statuses"], r["retired"]), ({self.CAND: "candidate"}, []))
        self.assertFalse(r["nothing_found"])
        self.assertEqual(core.render_recall(r, svc).count("— candidate, unconfirmed"), 1)
        svc._seeds = lambda q: ({"fact:1": 0.9}, [])
        r = svc.recall("what about the phone")                                   # the same candidate comes through the graph
        self.assertEqual([(x["node"], x.get("status")) for x in r["results"]], [(self.CAND, "candidate"), (self.NEW, None)])   # by the score of the reranker: 0.9, then 0.8
        self.assertEqual((r["statuses"], r["retired"]), ({self.CAND: "candidate"}, []))
        text = core.render_recall(r, svc)
        self.assertEqual(text.count("— candidate, unconfirmed"), 1)
        self.assertNotIn("Retired records", text)

    def test_scored_by_the_chunk_of_the_vector_search_checked_by_the_head(self):
        """A long document the reranker reads by the chunk of the vector search (limgraph.docs.texts hands that text through
        ``text_of``): the status is still read from the head the caller gives to split_status — the marker of the head sends
        the document to ``retired`` with the relevance of its chunk, and the reranker never sees the heads."""
        LONG, SHORT = "doc:notes/long.md", "doc:notes/short.md"
        head = "A long note\nStatus: no longer valid\n" + "An introduction without the needed words.\n" * 30
        chunk, short = "A long note\nThe notes on the pantry lie in the archive.", "A short note\nOn the pantry in short"
        nodes = {LONG: self.doc(LONG, "A long note"), SHORT: self.doc(SHORT, "A short note")}
        caps = {"seeds": 0, "results": 5, "sessions": 0}
        f = relevance.RelevanceFilter(dict(CFG), scorer=Scorer({chunk: 0.9, head: 0.001, short: 0.9}), log=logging.getLogger("lim-graph.test"))
        out = f.apply("notes on the pantry", {"seeds": [], "results": list(nodes)}, kinds(nodes).__getitem__, {LONG: chunk, SHORT: short}.get, caps)
        self.assertEqual((out["results"], out["relevance"]), ([LONG, SHORT], {LONG: 0.9, SHORT: 0.9}))   # by the chunk — above the floor
        kept, retired, _ = relevance.split_status(out["results"], {LONG: head, SHORT: short}.get, lambda n: n[4:])
        self.assertEqual((kept, retired), ([SHORT], [LONG]))     # retired by the marker of the head, not of the scored text
        self.assertEqual(f.scorer.calls, [[chunk, short]])       # the reranker never saw the heads
        out = f.apply("notes on the pantry", {"seeds": [], "results": list(nodes)}, kinds(nodes).__getitem__, {LONG: head, SHORT: short}.get, caps)
        self.assertEqual(out["results"], [SHORT])                 # by the heads alone the long document is below the floor, as before the chunks


class Cloud(unittest.TestCase):
    """The cloud reranker and the fallback to the local service: a mock of the cloud and a mock of the local service side by
    side, both http.server in a thread. The local mock scores ten times lower than the cloud one, so the two sets of floors
    are told apart by the result."""

    @classmethod
    def setUpClass(cls):
        cls.local = Server(scale=0.1)

    @classmethod
    def tearDownClass(cls):
        cls.local.close()

    def setUp(self):
        self.local.requests.clear()
        self.local.headers_seen.clear()
        self.local.mode = "ok"
        self.nodes = {f"fact:{i}": node("fact") for i in range(1, 6)}        # the cloud answers 0.05 … 0.01, the local one 0.005 … 0.001
        self.pools = {"seeds": list(self.nodes), "results": []}

    def apply(self, f, **kw):
        return f.apply("q", self.pools, kinds(self.nodes).__getitem__, lambda n: n, CAPS, **kw)

    def test_an_empty_model_or_a_missing_key_never_reaches_the_cloud(self):
        """The cloud is named in the configuration: an empty model turns it off (the local service alone), a missing key keeps
        the calls on the fallback — the counter of the cloud mock stays empty in both cases; the key back — it answers."""
        cloud = Server()
        self.addCleanup(cloud.close)
        cfg = {"endpoint": self.local.url, "rerank": {"model": "", "endpoint": cloud.url}}
        with the_credential("***"):
            r = relevance.Reranker.from_config(cfg, cloud=True)
            self.assertEqual((r.cloud, r.fallback, r.used), (False, None, relevance.LOCAL))
            r.score("q", ["text"])
        cfg["rerank"]["model"] = "vendor/rerank-model"
        with the_credential(None):
            r = relevance.Reranker.from_config(cfg, cloud=True)
            r.score("q", ["text"])                                       # no key: the local service answers, the note says why
            self.assertEqual((cloud.requests, r.used, len(self.local.requests)), ([], relevance.LOCAL, 2))
            self.assertIn("no key", r.note)
        with the_credential("***"):
            r.reset()
            r.score("q", ["text"])                                       # the key is back: the cloud mock answers — the counter works
        self.assertEqual(len(cloud.requests), 1)

    def test_a_redirect_of_the_cloud_is_not_followed_the_key_stays_on_its_address(self):
        """A redirect of the cloud is a failure, not a hop: the standard opener would carry the Authorization header to the
        address of Location; the reranker falls back to the local service and that address is never asked."""
        other = Server()
        self.addCleanup(other.close)

        class Redirect(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                self.send_response(302)
                self.send_header("Location", other.url)
                self.end_headers()

            def log_message(self, *args):
                pass

        redirect = http.server.HTTPServer(("127.0.0.1", 0), Redirect)
        threading.Thread(target=redirect.serve_forever, daemon=True).start()
        self.addCleanup(redirect.shutdown)
        self.addCleanup(redirect.server_close)
        with the_credential("***"):
            r = relevance.Reranker("http://127.0.0.1:%d/v1/rerank" % redirect.server_address[1], model="m", fallback_endpoint=self.local.url)
            r.score("q", ["text"])
        self.assertEqual((r.used, len(self.local.requests), other.requests), (relevance.LOCAL, 1, []))
        self.assertIn("fallback to the local", r.note)

    def test_the_key_goes_to_https_or_a_local_server_alone(self):
        """The address of the cloud is checked before any request: a public host over plain http does not get the key —
        no request is made, the reranker is unavailable (or falls back); the check itself is the one of the embeddings."""
        ok = relevance._key_address_ok
        self.assertEqual([ok(u) for u in ("https://openrouter.ai/api/v1/rerank", "http://127.0.0.1:9/v1/rerank", "http://localhost:9/x",
                                          "http://10.0.0.5/x", "http://[::1]:9/x")], [True] * 5)
        self.assertEqual([ok(u) for u in ("http://rerank.example.com/v1/rerank", "ftp://x/y", "http://", "openrouter.ai")], [False] * 4)
        with the_credential("***"), mock.patch.object(relevance.urllib.request, "build_opener", side_effect=AssertionError("no request")):
            r = relevance.Reranker("http://rerank.example.com/v1/rerank", model="m")
            with self.assertRaises(relevance.RerankUnavailable) as caught:
                r.score("q", ["text"])
            self.assertIn("is not sent to", str(caught.exception))
            self.assertEqual(r.calls, 0)
            self.assertTrue(relevance._NoRedirect().redirect_request(None, None, 302, "", {}, "http://x") is None)

    def test_the_cloud_call_carries_the_model_and_the_bearer_header(self):
        cloud = Server()
        try:
            with the_credential(BEARER):
                r = relevance.Reranker(cloud.url, timeout=5, model="vendor/rerank-model", fallback_endpoint=self.local.url)
                self.assertEqual((r.cloud, r.has_key, r.used), (True, True, "cloud"))
                r.reset()
                scores = r.score("question", ["a", "b"])
            self.assertEqual(scores, [0.02, 0.01])
            self.assertEqual(len(cloud.requests), 1)
            self.assertEqual(list(cloud.requests[0]), ["model", "query", "documents", "top_n"])
            self.assertEqual(cloud.requests[0], {"model": "vendor/rerank-model", "query": "question", "documents": ["a", "b"], "top_n": 2})
            header = cloud.headers_seen[0].get(AUTH_HEADER) or ""
            self.assertEqual(header.split(" ", 1), ["Bearer", BEARER])           # the bearer header carries the value of the environment variable
            self.assertEqual(cloud.headers_seen[0].get("Content-Type"), "application/json")
            self.assertEqual(self.local.requests, [])                           # the cloud answered, the local service is not asked
            self.assertEqual((r.used, r.note, r.calls, r.tokens), ("cloud", None, 1, 25))
        finally:
            cloud.close()

    def test_the_defaults_name_the_cloud_and_no_local_service(self):
        """The cloud block has its defaults and works only with a key; nothing local is configured, so without a key nobody
        is asked: the recall goes out unfiltered and says why."""
        self.assertEqual(relevance.DEFAULT_RERANK["model"], "mongodb/rerank-3")
        self.assertEqual((relevance.DEFAULT_ENDPOINT, relevance.DEFAULT_RERANK["fallback_endpoint"]), ("", ""))
        with the_credential(None), mock.patch.object(relevance.urllib.request, "build_opener", side_effect=AssertionError("no request")), \
                mock.patch.object(relevance.urllib.request, "urlopen", side_effect=AssertionError("no request")):
            f = relevance.RelevanceFilter(relevance.load_config("/nonexistent/relevance.json"), log=CLOUD_LOG)
            out = self.apply(f)
            self.assertEqual((out["status"], out["seeds"], out["floors"]), ("unavailable", list(self.nodes), {}))
            self.assertIn("no key OPENROUTER_API_KEY in the environment", out["warning"])
            self.assertIn("unfiltered", out["warning"])
            self.assertTrue(all(v is None for v in out["relevance"].values()))
            off = relevance.RelevanceFilter(dict(CFG), log=CLOUD_LOG)          # no cloud model, no local endpoint
            out = self.apply(off)
            self.assertEqual((out["status"], out["seeds"]), ("unavailable", list(self.nodes)))
            self.assertIn("no reranker is configured", out["warning"])

    def test_the_cloud_request_is_the_bare_body_without_any_instruction(self):
        """No instruction to the reranker — neither a field nor a text before the question: the body is the model, the
        question, the documents and the number of the answers wanted."""
        cloud = Server()
        try:
            with the_credential(BEARER):
                r = relevance.Reranker(cloud.url, timeout=5, model="mongodb/rerank-3", fallback_endpoint=self.local.url)
                r.score("question", ["a", "b"])
            self.assertEqual(cloud.requests, [{"model": "mongodb/rerank-3", "query": "question", "documents": ["a", "b"], "top_n": 2}])
        finally:
            cloud.close()

    def test_a_request_is_cut_by_characters_so_that_the_whole_pool_stays_inside_the_limit_of_the_model(self):
        """The documents the reranker reads are whole chunks of the index (2 500–3 000 characters): a batch of 40 would carry
        120 000 characters; a batch is cut further while its documents take more than BATCH_CHARS together; a single document
        longer than that goes alone. The scores come back to their places."""
        cloud = Server()
        try:
            with the_credential(BEARER):
                r = relevance.Reranker(cloud.url, timeout=5, model="mongodb/rerank-3", fallback_endpoint=self.local.url)   # batch 40, as ever
                texts = ["x" * 5000 for _ in range(40)] + ["y" * 200_000]
                scores = r.score("question", texts)
            self.assertEqual([len(b["documents"]) for b in cloud.requests], [24, 16, 1])   # 24 × 5 000 = BATCH_CHARS; 16 more; the long one alone
            self.assertEqual([sum(len(d) for d in b["documents"]) for b in cloud.requests], [120_000, 80_000, 200_000])
            self.assertEqual((len(scores), r.calls), (41, 3))
            self.assertEqual((scores[:3], scores[23:26], scores[-1]), ([0.24, 0.23, 0.22], [0.01, 0.16, 0.15], 0.01))   # the mock answers (n − i)/100 inside every request: each score is back at its own place
            self.assertEqual([b["top_n"] for b in cloud.requests], [24, 16, 1])
        finally:
            cloud.close()

    def test_the_local_call_is_as_before_no_header_no_model(self):
        r = relevance.Reranker(self.local.url, timeout=5)
        with the_credential(BEARER):                                  # the value changes nothing for the local service
            scores = r.score("q", ["a", "b", "c"])
        self.assertEqual(scores, [0.003, 0.002, 0.001])
        body = self.local.requests[0]
        self.assertEqual(list(body), ["query", "documents", "top_n"])
        self.assertEqual(body, {"query": "q", "documents": ["a", "b", "c"], "top_n": 3})
        self.assertEqual(self.local.headers_seen[0].get("Content-Type"), "application/json")
        self.assertNotIn(AUTH_HEADER, self.local.headers_seen[0])     # as before, no header
        self.assertEqual((r.cloud, r.used, r.note, r.has_key, r.calls, r.tokens), (False, "local", None, True, 1, 0))
        f = relevance.RelevanceFilter(dict(CFG), log=CLOUD_LOG)             # a configuration without the block rerank means the local service, as before
        self.assertEqual((f.scorer.cloud, f.scorer.endpoint, f.floors_cloud), (False, relevance.DEFAULT_ENDPOINT, relevance.DEFAULT_FLOORS))

    def test_without_the_key_the_cloud_is_not_asked_and_the_local_floors_apply(self):
        cloud = Server()
        grab = Grab()
        log = logging.getLogger("lim-graph.test.cloud.nokey")
        log.addHandler(grab)
        try:
            with the_credential(None):
                f = cloud_filter(cloud, self.local, floors={"seeds": 0.0025}, floors_cloud={"seeds": 0.0005}, log=log)
                self.assertFalse(f.scorer.has_key)
                out = self.apply(f)
            self.assertEqual(cloud.requests, [])                               # the cloud was never asked
            self.assertEqual(len(self.local.requests), 1)
            self.assertEqual((out["status"], out["seeds"]), ("on", ["fact:1", "fact:2", "fact:3"]))   # 0.005 … 0.003 pass 0.0025, the local floors
            self.assertEqual(out["floors"], dict(relevance.DEFAULT_FLOORS, seeds=0.0025))
            self.assertEqual(out["relevance"], {"fact:1": 0.005, "fact:2": 0.004, "fact:3": 0.003})
            self.assertEqual((out["warning"], f.scorer.used, out["note"] == f.scorer.note), (None, "local", True))
            self.assertIn("no key OPENROUTER_API_KEY", out["note"])
            self.assertIn("its floors act", out["note"])
            self.assertNotIn(BEARER, json.dumps(out, ensure_ascii=False))
            self.assertEqual([x for x in grab.records if "no key" in x], ["lim-graph: " + out["note"]])     # once in the log
        finally:
            cloud.close()
            log.removeHandler(grab)

    def test_a_cloud_failure_falls_back_to_the_local_service(self):
        """503, a non-JSON answer, a timeout, a refused connection: the same call goes to the local service with one note."""
        for mode, delay, url, mark in (("503", 0, None, "503"), ("garbage", 0, None, "JSONDecodeError"),
                                       ("slow", 1.0, None, "timed out"), ("refused", 0, "http://127.0.0.1:9/v1/rerank", "urlopen error")):
            cloud = Server("ok" if mode == "slow" else mode, delay=delay)
            self.local.requests.clear()
            try:
                with the_credential(BEARER):
                    f = cloud_filter(cloud, self.local, floors={"seeds": 0.0025}, floors_cloud={"seeds": 0.5})
                    f.scorer.endpoint, f.scorer.timeout = url or cloud.url, 0.3
                    out = self.apply(f)
                self.assertEqual((out["status"], f.scorer.used, out["warning"]), ("on", "local", None), mode)
                self.assertIn("fallback to the local reranker", out["note"], mode)
                self.assertIn(mark, out["note"], mode)
                self.assertIn(self.local.url, out["note"], mode)
                self.assertNotIn(BEARER, out["note"], mode)
                self.assertEqual((out["seeds"], out["floors"]["seeds"], out["relevance"]),
                                 (["fact:1", "fact:2", "fact:3"], 0.0025, {"fact:1": 0.005, "fact:2": 0.004, "fact:3": 0.003}), mode)
                self.assertEqual(len(self.local.requests), 1, mode)
            finally:
                cloud.close()

    def test_the_floors_follow_the_reranker_that_answered(self):
        cloud = Server()
        try:
            with the_credential(BEARER):
                f = cloud_filter(cloud, self.local, floors={"seeds": 0.0025}, floors_cloud={"seeds": 0.04})
                self.assertEqual((f.floors["seeds"], f.floors_cloud["seeds"]), (0.0025, 0.04))
                out = self.apply(f)                                           # the cloud answers, 0.05 and 0.04 pass 0.04
                self.assertEqual((f.scorer.used, out["floors"]["seeds"], out["seeds"]), ("cloud", 0.04, ["fact:1", "fact:2"]))
                self.assertEqual((out["relevance"], out["warning"], "note" in out), ({"fact:1": 0.05, "fact:2": 0.04}, None, False))
                cloud.mode = "503"
                out = self.apply(f)                                           # the cloud fails, the local set and its floors
                self.assertEqual((f.scorer.used, out["floors"]["seeds"], out["seeds"]), ("local", 0.0025, ["fact:1", "fact:2", "fact:3"]))
                self.assertEqual(out["relevance"], {"fact:1": 0.005, "fact:2": 0.004, "fact:3": 0.003})
                cloud.mode = "ok"
                out = self.apply(f)                                           # the next recall starts with the cloud again
                self.assertEqual((f.scorer.used, out["floors"]["seeds"], out["seeds"], "note" in out), ("cloud", 0.04, ["fact:1", "fact:2"], False))
                self.assertEqual((len(cloud.requests), len(self.local.requests)), (3, 1))
        finally:
            cloud.close()

    def test_the_fallback_holds_through_the_variants_of_one_recall(self):
        cloud = Server("503")
        try:
            with the_credential(BEARER):
                out = self.apply(cloud_filter(cloud, self.local, floors={"seeds": 0.0025}), variants=["q (expanded)"])
            self.assertEqual((len(cloud.requests), len(self.local.requests)), (1, 2))     # the first ask failed on the cloud, the variant went straight to the local one
            self.assertEqual(out["relevance"], {"fact:1": 0.005, "fact:2": 0.004, "fact:3": 0.003})   # the survivors above the local floor, scored once each
            self.assertEqual((out["status"], "fallback" in out["note"]), ("on", True))
        finally:
            cloud.close()

    def test_cloud_and_local_both_down_is_unavailable_as_before(self):
        cloud = Server("503")
        self.local.mode = "garbage"
        try:
            with the_credential(BEARER):
                out = self.apply(cloud_filter(cloud, self.local))
                self.assertEqual((out["status"], out["seeds"], out["floors"]), ("unavailable", list(self.nodes), {}))
                self.assertIn("unavailable", out["warning"])
                self.assertNotIn(BEARER, out["warning"])
                self.assertNotIn("note", out)                                 # the output is unfiltered, the warning of the old path alone
                self.assertTrue(all(v is None for v in out["relevance"].values()))
            with the_credential(None), self.assertRaises(relevance.RerankUnavailable) as cm:
                relevance.Reranker(cloud.url, timeout=5, model="vendor/rerank-model").score("q", ["a"])
            self.assertIn("no key", str(cm.exception))                      # no key and no fallback endpoint, the cloud cannot be asked
            with the_credential(BEARER), self.assertRaises(relevance.RerankUnavailable):
                relevance.Reranker(cloud.url, timeout=5, model="vendor/rerank-model").score("q", ["a"])   # a cloud failure without a fallback endpoint
            with the_credential(None):                                        # the local service alone is not a fallback and gets no note
                self.local.mode = "ok"
                out = self.apply(relevance.RelevanceFilter(dict(CFG, endpoint=self.local.url), log=CLOUD_LOG))
                self.assertEqual((out["status"], "note" in out, out["floors"]), ("on", False, relevance.DEFAULT_FLOORS))
        finally:
            self.local.mode = "ok"
            cloud.close()

    def test_the_note_reaches_the_notes_of_the_working_recall(self):
        cloud = Server("503")
        try:
            with the_credential(BEARER):
                cfg = cloud_filter(cloud, self.local, floors={"seeds": 0.0025}, floors_cloud={"seeds": 0.5}).cfg
                nodes = {f"fact:{i}": node("fact", f"text {i}") for i in range(1, 6)}
                svc = make_service({}, {f"fact:{i}": 0.9 - i / 100 for i in range(1, 6)}, {}, nodes, config=cfg)
                svc._rel = relevance.RelevanceFilter(cfg, log=CLOUD_LOG)    # the real Reranker against the two mocks
                r = svc.recall("what about the phone", limit=5)
            self.assertEqual((r["relevance_filter"], r["floors"]["seeds"]), ("on", 0.0025))
            self.assertEqual([n for _, n in r["seeds"]], ["fact:1", "fact:2", "fact:3"])
            self.assertEqual(sum(1 for n in r["notes"] if "fallback to the local" in n), 1)     # one note, once, among the notes of the recall
            self.assertNotIn("warning", r)
            self.assertNotIn(BEARER, json.dumps(r, ensure_ascii=False))
            text = core.render_recall(r, svc)
            self.assertIn("Relevance floor (reranker): on", text)  # filtered, by the local reranker
            self.assertIn("Searched: ", text)
            self.assertIn("fallback to the local reranker", text)               # rendered for the reader
            self.assertNotIn(BEARER, text)
        finally:
            cloud.close()

    def test_rerank_block_and_floors_cloud_from_the_override_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "relevance.json"
            cfg = relevance.load_config(p)                                    # no file, the defaults
            self.assertEqual((cfg["rerank"], cfg["floors_cloud"]), (relevance.DEFAULT_RERANK, relevance.DEFAULT_FLOORS))
            f = relevance.RelevanceFilter(cfg, scorer=Scorer({}), log=CLOUD_LOG)
            self.assertEqual(f.floors_cloud, relevance.DEFAULT_FLOORS)
            r = relevance.Reranker.from_config(cfg, cloud=True)
            self.assertEqual((r.cloud, r.model, r.fallback, r.timeout, r.used), (True, "mongodb/rerank-3", None, 30, "cloud"))   # no local service by default
            closed = relevance.Reranker.from_config(cfg, cloud=False)                              # without the consent the block names nobody
            self.assertEqual((closed.cloud, closed.endpoint), (False, ""))
            p.write_text(json.dumps({"seeds": 0.5, "floors_cloud": {"seeds": 0.2, "graph": 1.5}, "endpoint": "http://127.0.0.1:9/rerank",
                                    "rerank": {"endpoint": "https://example.invalid/v1/rerank", "model": "other/model", "api_key_env": "OTHER_KEY",
                                               "timeout": 7, "fallback_endpoint": "http://127.0.0.1:10/rerank"}}), encoding="utf-8")
            cfg = relevance.load_config(p)
            self.assertEqual(cfg["floors_cloud"], dict(relevance.DEFAULT_FLOORS, seeds=0.2))    # a key the block does not name takes the local value (graph 0.03; seeds 0.5 is named 0.2)
            self.assertEqual(cfg["rerank"], {"endpoint": "https://example.invalid/v1/rerank", "model": "other/model", "api_key_env": "OTHER_KEY",
                                             "timeout": 7.0, "fallback_endpoint": "http://127.0.0.1:10/rerank"})
            self.assertEqual(cfg["warnings"], ["floor \"graph\" in floors_cloud of relevance.json is not a number from 0 to 1 — 0.03 kept"])
            f = relevance.RelevanceFilter(cfg, scorer=Scorer({}), log=CLOUD_LOG)
            self.assertEqual((f.floors["seeds"], f.floors_cloud["seeds"]), (0.5, 0.2))
            r = relevance.Reranker.from_config(cfg, cloud=True)
            self.assertEqual((r.endpoint, r.model, r.api_key_env, r.timeout, r.fallback.endpoint),
                             ("https://example.invalid/v1/rerank", "other/model", "OTHER_KEY", 7.0, "http://127.0.0.1:10/rerank"))
            p.write_text(json.dumps({"endpoint": "http://127.0.0.1:11/rerank", "rerank": {"model": "m"}}), encoding="utf-8")
            cfg = relevance.load_config(p)
            self.assertEqual((cfg["rerank"]["fallback_endpoint"], cfg["rerank"]["endpoint"], cfg["warnings"]),
                             ("http://127.0.0.1:11/rerank", relevance.DEFAULT_RERANK["endpoint"], []))   # the fallback without a key in the block is the local endpoint of the file
            self.assertEqual(relevance.Reranker.from_config(cfg, cloud=True).fallback.endpoint, "http://127.0.0.1:11/rerank")
            p.write_text(json.dumps({"rerank": {"endpoint": "nope", "model": 5, "api_key_env": "bad name", "timeout": 0, "fallback_endpoint": None},
                                     "floors_cloud": [0.1]}), encoding="utf-8")
            cfg = relevance.load_config(p)                                    # wrong values keep the defaults
            self.assertEqual((cfg["rerank"], cfg["floors_cloud"]), (relevance.DEFAULT_RERANK, relevance.DEFAULT_FLOORS))
            self.assertEqual(len(cfg["warnings"]), 6)
            p.write_text(json.dumps({"endpoint": "", "rerank": {"fallback_endpoint": ""}, "gate": "yes"}), encoding="utf-8")
            cfg = relevance.load_config(p)                                    # an empty address says «no local service» — a valid value
            self.assertEqual((cfg["endpoint"], cfg["rerank"]["fallback_endpoint"], cfg["gate"], len(cfg["warnings"])), ("", "", True, 1))
            p.write_text(json.dumps({"rerank": "cloud"}), encoding="utf-8")
            cfg = relevance.load_config(p)
            self.assertEqual((cfg["rerank"], len(cfg["warnings"])), (relevance.DEFAULT_RERANK, 1))
            p.write_text(json.dumps({"rerank": {"model": ""}}), encoding="utf-8")
            r = relevance.Reranker.from_config(relevance.load_config(p))
            self.assertEqual((r.cloud, r.endpoint), (False, relevance.DEFAULT_ENDPOINT))   # an empty model turns the cloud off

    def test_sections_own_words_and_the_gate_from_the_override_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "relevance.json"
            f = relevance.RelevanceFilter(relevance.load_config(p), scorer=Scorer({}), log=CLOUD_LOG)
            self.assertEqual((f.sections, f.own_words, f.gate), (None, (), True))
            p.write_text(json.dumps({"sections": {"notes": "decisions", "system": ["readme", "wiki"]}, "own_words": ["Orion", " "], "gate": False}),
                         encoding="utf-8")
            cfg = relevance.load_config(p)
            f = relevance.RelevanceFilter(cfg, scorer=Scorer({}), log=CLOUD_LOG)
            self.assertEqual((f.sections, f.own_words, f.gate, cfg["warnings"]),
                             ({"notes": ["decisions"], "system": ["readme", "wiki"]}, ("Orion",), False, []))
            p.write_text(json.dumps({"sections": ["notes"], "own_words": "Orion"}), encoding="utf-8")
            cfg = relevance.load_config(p)
            self.assertEqual((cfg["sections"], cfg["own_words"], len(cfg["warnings"])), (None, [], 2))


class Secrets(unittest.TestCase):
    """limgraph.secrets.api_key, the key of the cloud for the plugin: os.environ first, then the environment file of Hermes,
    else an empty string, and never a traceback."""

    def test_the_key_from_the_environment_then_from_the_file_of_hermes_else_nothing(self):
        from limgraph import secrets
        with mock.patch.object(secrets, "_ENV", None), mock.patch.dict(os.environ, {"LIM_TEST_VAR": "from-env", "LIM_GRAPH_CLOUD": "1"}):
            self.assertEqual(secrets.api_key("LIM_TEST_VAR"), "from-env")            # the environment wins
            self.assertEqual(secrets.api_key(""), "")
            secrets._ENV = {"LIM_TEST_VAR": "from-file", "LIM_TEST_NUMBER": 7}
            self.assertEqual(secrets.api_key("LIM_TEST_VAR"), "from-env")
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("LIM_TEST_VAR", None)
                self.assertEqual(secrets.api_key("LIM_TEST_VAR"), "from-file")       # the file of Hermes behind the environment
                self.assertEqual(secrets.api_key("LIM_TEST_NUMBER"), "7")
                self.assertEqual(secrets.api_key("LIM_TEST_MISSING"), "")
        with mock.patch.object(secrets, "_ENV", None), mock.patch.dict(sys.modules, {"hermes_cli": None, "hermes_cli.config": None}), \
                mock.patch.dict(os.environ, {"LIM_GRAPH_CLOUD": "1"}, clear=False):
            os.environ.pop(relevance.DEFAULT_RERANK["api_key_env"], None)
            self.assertEqual(secrets.api_key(relevance.DEFAULT_RERANK["api_key_env"]), "")   # outside the gateway, no key and no traceback
            self.assertEqual(secrets._ENV, {})


# The tests must not touch the live stores: without a home of its own the plugin reads them (HERMES_HOME → graph.db,
# memory_store.db, relevance.json; XDG_CONFIG_HOME → index.yml of qmd). The home, the config and the cache of the whole run are
# temporary directories, whatever the shell exports; a test that needs a home of its own sets it.
_SANDBOX = tempfile.mkdtemp(prefix="lim-rel-home-")
os.environ.update({"HERMES_HOME": _SANDBOX, "XDG_CONFIG_HOME": _SANDBOX + "/config", "XDG_CACHE_HOME": _SANDBOX + "/cache"})


if __name__ == "__main__":
    unittest.main(verbosity=1)
