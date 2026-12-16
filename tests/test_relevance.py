"""Tests of the relevance floor on the reranker (standard library only; the reranker is a stand-in or a local server).

Run: python3 tests/test_relevance.py   (or: cd tests && python3 -m unittest test_relevance)
Covers: (a) everything below the floors → empty output and nothing_found; (b) a dropped candidate frees a place and
the next survivor is pulled in; (c) floors from the override file; (d) reranker unavailable → status unavailable,
unfiltered output, relevance null, a warning in the output and in the log; (e) indexes are right over 32 documents;
(f) native order among the survivors is kept; (g) the status of a document is not its relevance — a retired record
(title + the first 600 characters carrying a retired status line, or a removed/ path) leaves seeds and
results for the list ``retired`` and never makes a «found», a candidate stays with the status «candidate».
Nothing here reads or writes the real home.
"""
import http.client
import json
import logging
import shutil
import sqlite3
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

PLUGIN = Path(__file__).resolve().parent.parent
import sys  # noqa: E402

sys.path.insert(0, str(PLUGIN))
from limgraph import core, relevance  # noqa: E402

CFG = {"enabled": True, "endpoint": relevance.DEFAULT_ENDPOINT, "floors": dict(relevance.DEFAULT_FLOORS), "source": None, "warnings": []}

# The default status markers of relevance.DEFAULT_MARKERS are English status lines — unverified defaults, not
# measured on a corpus. The fixtures repeat those lines; a comment marks what a line is meant to prove.
RETIRED_LINE = "Status: no longer valid"
CANDIDATE_LINE = "Status: candidate"
ACTIVE_LINE = "Status: active"
RETIRED_UPPER = "status: WITHDRAWN"                                  # a lower-case key and an upper-case value: both are read
RETIRED_CANCELLED = "Status: cancelled"
CANDIDATE_UNCONFIRMED = "Status: not confirmed"
HEADING_LINE = "Status:** prepared, awaits the decision"              # a heading, not a status line
MENTION_LINE = 'the old note with the status "no longer valid"'      # a mention of the status is not the status
RETIRED_TAKEN = "Status: revoked"
NOTES = core.DEFAULTS["note_collection"]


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


DOCS = [(NOTES, "old.md", "In release 5.1.40 there is no fixer agent",
         "Fact: in release 5.1.40 there is no fixer agent.\nOrigin: inferred by the assistant.\n" + RETIRED_LINE + "\n"),
        (NOTES, "new.md", "The user replaced the old tool with the slim one", "Fact: since 2026-12-04 the plugin is the slim variant.\n" + ACTIVE_LINE + "\n"),
        (NOTES, "cand.md", "A candidate note", "Fact: possibly so.\n" + CANDIDATE_LINE + "\n"),
        (NOTES, "removed/gone.md", "From the removed folder", "Fact: without a marker in the text.\n" + ACTIVE_LINE + "\n")]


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
            self.assertEqual(cfg["floors"], {"seeds": 0.5, "graph": 0.6, "qmd": 0.7, "sessions": 0.8})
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
            self.assertEqual(out["floors"], {"seeds": 0.5, "graph": 0.03, "qmd": 0.30, "sessions": 0.30})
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


class Server:
    """A local stand-in for the reranker service in the Cohere format."""

    def __init__(self, mode="ok"):
        self.requests, self.mode = [], mode
        server = self

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                server.requests.append(body)
                docs = body["documents"]
                if server.mode == "garbage":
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
                    res = [{"index": i, "relevance_score": round((len(docs) - i) / 100, 6)} for i in range(len(docs) - 1, -1, -1)]
                    out, kind = json.dumps({"model": "stand-in", "results": res}).encode(), "application/json"
                self.send_response(200)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(out) + (10 if server.mode == "truncate" else 0)))
                self.end_headers()
                self.wfile.write(out)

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
        r = svc.recall("question", limit=5)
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
        r = svc.recall("question", limit=3)
        self.assertEqual([n for _, n in r["seeds"]], ["fact:1", "fact:3", "fact:4", "fact:5", "fact:6", "fact:7", "fact:8", "fact:9"])
        self.assertEqual([x["node"] for x in r["results"]], ["fact:11", "fact:13", "fact:14"])   # fact:12 dropped, fact:14 pulled in
        self.assertFalse(r["nothing_found"])
        self.assertEqual(r["relevance"], {"fact:1": 0.9, "fact:3": 0.5, "fact:4": 0.4, "fact:5": 0.3, "fact:6": 0.2,
                                          "fact:7": 0.1, "fact:8": 0.05, "fact:9": 0.03})
        self.assertEqual([x["relevance"] for x in r["results"]], [0.5, 0.99, 0.9])
        self.assertEqual(len(svc._rel.scorer.calls), 1)                            # one pool, scored in one go
        self.assertEqual(len(svc._rel.scorer.calls[0]), 14)
        for s, n in r["seeds"]:
            self.assertEqual(s, round(seeds[n], 3))                               # the seed weight is kept as it was

    def test_relevance_is_rounded_to_three(self):
        svc = self.graph({"fact:1": 0.1234567}, {"fact:1": 0.9}, {})
        r = svc.recall("question")
        self.assertEqual(r["relevance"], {"fact:1": 0.123})
        text = core.render_recall(r, svc)
        self.assertIn("relevance 0.123", text)

    def test_sessions_go_to_their_own_list(self):
        extra = {"ses:1": node("session", "ses:1", source="cli", date="2026-12-01"), "ses:2": node("session", "ses:2", source="cli", date=""),
                 "ent:1": node("entity", "Entity")}
        seeds = {"fact:1": 0.9, "ses:1": 0.5, "ent:1": 0.7}
        rank = {"ses:2": 0.6}
        scores = {"fact:1": 0.005, "ses:1": 0.95, "ses:2": 0.31}
        svc = self.graph(scores, seeds, rank, extra)
        r = svc.recall("question", limit=4)
        self.assertEqual([n for _, n in r["seeds"]], ["ent:1"])                     # the entity stays; the session left the seeds
        self.assertEqual(r["results"], [])
        self.assertEqual([(x["node"], x["via"], x["relevance"]) for x in r["sessions"]], [("ses:1", "seeds", 0.95), ("ses:2", "graph", 0.31)])
        self.assertTrue(r["nothing_found"])                                        # sessions never make a «found»
        self.assertEqual(r["relevance"], {"ent:1": None})
        text = core.render_recall(r, svc)
        self.assertIn("Sessions (2) — for reference, not counted as a find", text)
        self.assertIn("NOTHING FOUND", text)
        self.assertNotIn("path:", text)                                              # a graph session without a path
        r2 = svc.recall("question", limit=4, kinds=["fact", "doc"])
        self.assertEqual(r2["sessions"], [])                                       # sessions are not asked for

    def test_unavailable_reranker_in_the_working_recall(self):
        seeds = {"fact:1": 0.9, "fact:2": 0.8}
        rank = {"fact:3": 0.5}
        svc = self.graph(relevance.RerankUnavailable("timeout: timed out"), seeds, rank)
        r = svc.recall("question", limit=5)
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
        r = svc.recall("question", limit=5)
        self.assertEqual((r["relevance_filter"], r["seeds"]), ("unavailable", [(0.9, "fact:1")]))
        self.assertEqual([x["node"] for x in r["results"]], ["fact:2"])        # unfiltered, native order
        self.assertIn("IncompleteRead", r["warning"])
        self.assertIn("UNAVAILABLE — output unfiltered", core.render_recall(r, svc))

    def test_override_file_reaches_the_working_recall(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "relevance.json"
            p.write_text(json.dumps({"seeds": 0.95}), encoding="utf-8")
            svc = self.graph({"fact:1": 0.9}, {"fact:1": 0.9}, {}, config=relevance.load_config(p))
            r = svc.recall("question")
            self.assertEqual((r["seeds"], r["nothing_found"], r["floors"]["seeds"]), ([], True, 0.95))

    def test_no_seeds_is_nothing_found(self):
        svc = self.graph({}, {}, {}, extra={"ent:9": node("entity", "Entity")})  # a graph, but nothing matches
        r = svc.recall("question")
        self.assertEqual((r["seeds"], r["results"], r["sessions"], r["nothing_found"], r["relevance_filter"]), ([], [], [], True, "on"))
        self.assertTrue(any("no seeds found" in n for n in r["notes"]))


class Status(unittest.TestCase):
    """The status of a document is not its relevance: retired → its own list and never a «found»; candidate → a mark."""

    OLD, NEW, CAND, GONE = (f"doc:{NOTES}/old.md", f"doc:{NOTES}/new.md", f"doc:{NOTES}/cand.md",
                            f"doc:{NOTES}/removed/gone.md")

    @staticmethod
    def doc(nid: str, title: str) -> dict:
        return node("doc", title, collection=NOTES, path=nid.split("/", 1)[1])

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
        self.assertEqual(s("# Heading\n\n" + RETIRED_LINE + "\n", "notes/x.md"), "retired")
        self.assertEqual(s(RETIRED_UPPER, None), "retired")
        self.assertEqual(s(RETIRED_CANCELLED, ""), "retired")
        self.assertEqual(s(CANDIDATE_LINE, None), "candidate")
        self.assertEqual(s(CANDIDATE_UNCONFIRMED, None), "candidate")
        self.assertIsNone(s(ACTIVE_LINE, "notes/x.md"))
        self.assertIsNone(s(HEADING_LINE, "notes/lim/report.md"))   # a heading, not a status line
        self.assertIsNone(s(MENTION_LINE, None))                        # a mention of the status is not the status
        self.assertEqual(s(CANDIDATE_LINE + "\n" + RETIRED_LINE, None), "retired")   # retired wins
        self.assertEqual(s("", "notes/removed/x.md"), "retired")
        self.assertEqual(s("", "removed/x.md"), "retired")
        self.assertIsNone(s("", "notes/removed-dir/x.md"))
        kept, retired, statuses = relevance.split_status(
            ["a", "b", "c", "fact:1"], {"a": ACTIVE_LINE, "b": CANDIDATE_LINE, "c": RETIRED_LINE,
                                        "fact:1": RETIRED_TAKEN}.get,
            lambda n: None if n == "fact:1" else "notes/%s.md" % n, None)
        self.assertEqual((kept, retired, statuses), (["a", "b", "fact:1"], ["c"], {"b": "candidate"}))   # a node without a path is never checked

    def test_unreadable_index_is_a_note_and_the_status_is_by_the_title_alone(self):
        """The qmd index does not read: the documents fall back to their titles, the recall says so in its notes,
        and the marker of the body (retired) is not seen — the status is by the title alone."""
        svc = self.service({self.OLD: 0.786, "fact:1": 0.5}, {"fact:1": 0.9}, {self.OLD: 0.6},
                           {self.OLD: self.doc(self.OLD, DOCS[0][2]), "fact:1": node("fact", "Fact")})
        self.assertIsNone(svc._texts_error)                                     # the index reads: no note
        svc.p["qmd_index"].write_text("this is not a base", encoding="utf-8")           # the index stopped reading
        svc._rel.scorer = Scorer({DOCS[0][2]: 0.786, "Fact": 0.5})             # the stand-in answers by the title alone
        r = svc.recall("which version of the tool is installed now?")
        note = [n for n in r["notes"] if "document texts unavailable" in n]
        self.assertTrue(note, r["notes"])
        self.assertIn("the qmd index does not read", note[0])
        self.assertIn("relevance and status by the title alone", note[0])
        self.assertIn(note[0], core.render_recall(r, svc))
        self.assertEqual(([x["node"] for x in r["results"]], [x["relevance"] for x in r["results"]]), ([self.OLD], [0.786]))
        self.assertEqual(r["retired"], [])                                      # the marker is in the body: by the title the document acts

    def test_markers_from_the_override_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "relevance.json"
            self.assertEqual(relevance.load_config(p)["markers"], relevance.DEFAULT_MARKERS)
            p.write_text(json.dumps({"retired": ["Obsolete"], "candidate": []}), encoding="utf-8")
            cfg = relevance.load_config(p)
            self.assertEqual((cfg["markers"], cfg["warnings"]), ({"retired": ["Obsolete"], "candidate": []}, []))
            self.assertIsNone(relevance.doc_status(RETIRED_LINE, None, cfg["markers"]))   # the list replaces the default
            self.assertEqual(relevance.doc_status("Obsolete", None, cfg["markers"]), "retired")
            self.assertIsNone(relevance.doc_status(CANDIDATE_LINE, None, cfg["markers"]))             # an empty list turns the markers off
            p.write_text(json.dumps({"retired": "x", "candidate": ["("]}), encoding="utf-8")
            cfg = relevance.load_config(p)
            self.assertEqual(cfg["markers"], relevance.DEFAULT_MARKERS)                               # wrong values keep the defaults
            self.assertEqual(len(cfg["warnings"]), 2)
            f = relevance.RelevanceFilter(cfg, scorer=Scorer({}), log=logging.getLogger("lim-graph.test"))
            self.assertEqual(f.markers, relevance.DEFAULT_MARKERS)

    def test_retired_by_marker_leaves_the_seeds_and_never_makes_a_found(self):
        svc = self.service({self.OLD: 0.786, self.NEW: 0.9}, {self.OLD: 0.9, self.NEW: 0.8}, {},
                           {self.OLD: self.doc(self.OLD, DOCS[0][2]), self.NEW: self.doc(self.NEW, DOCS[1][2])})
        r = svc.recall("which version of the tool is installed now?")
        self.assertEqual([n for _, n in r["seeds"]], [self.NEW])
        self.assertEqual([(x["node"], x["via"], x["relevance"], x["kind"]) for x in r["retired"]], [(self.OLD, "seeds", 0.786, "doc")])
        self.assertEqual((r["statuses"], r["nothing_found"], r["relevance"][self.OLD]), ({}, False, 0.786))
        text = core.render_recall(r, svc)
        self.assertIn("Direct hits (1):", text)
        self.assertIn("Retired records (1) — not counted as a find:\n1. document ", text)
        self.assertIn("— relevance 0.786", text)
        alone = self.service({self.OLD: 0.786}, {self.OLD: 0.9}, {}, {self.OLD: self.doc(self.OLD, DOCS[0][2])})
        r = alone.recall("which version of the tool is installed now?")
        self.assertEqual((r["seeds"], r["results"], r["nothing_found"]), ([], [], True))   # a retired record is not a find
        self.assertEqual([x["node"] for x in r["retired"]], [self.OLD])
        self.assertIn("NOTHING FOUND", core.render_recall(r, alone))

    def test_retired_by_path_from_the_graph_results_and_candidate_with_a_mark(self):
        svc = self.service({"fact:1": 0.5, self.GONE: 0.95}, {"fact:1": 0.9}, {self.GONE: 0.6},
                           {"fact:1": node("fact", "Fact"), self.GONE: self.doc(self.GONE, DOCS[3][2])})
        r = svc.recall("question")
        self.assertEqual((r["results"], r["nothing_found"]), ([], False))        # the fact is found; the removed/ document left the results
        self.assertEqual([(x["node"], x["via"], x["relevance"]) for x in r["retired"]], [(self.GONE, "graph", 0.95)])
        svc = self.service({self.CAND: 0.9, "fact:1": 0.5, self.NEW: 0.8}, {self.CAND: 0.9, "fact:1": 0.5}, {self.NEW: 0.6, self.CAND: 0.6},
                           {self.CAND: self.doc(self.CAND, DOCS[2][2]), self.NEW: self.doc(self.NEW, DOCS[1][2]), "fact:1": node("fact", "Fact")})
        r = svc.recall("question")                                   # the candidate is a direct hit
        self.assertEqual([n for _, n in r["seeds"]], [self.CAND, "fact:1"])
        self.assertEqual([(x["node"], x.get("status")) for x in r["results"]], [(self.NEW, None)])
        self.assertEqual((r["statuses"], r["retired"]), ({self.CAND: "candidate"}, []))
        self.assertFalse(r["nothing_found"])
        self.assertEqual(core.render_recall(r, svc).count("— candidate, unconfirmed"), 1)
        svc._seeds = lambda q: ({"fact:1": 0.9}, [])
        r = svc.recall("question")                                   # the same candidate comes through the graph
        self.assertEqual([(x["node"], x.get("status")) for x in r["results"]], [(self.NEW, None), (self.CAND, "candidate")])
        self.assertEqual((r["statuses"], r["retired"]), ({self.CAND: "candidate"}, []))
        text = core.render_recall(r, svc)
        self.assertEqual(text.count("— candidate, unconfirmed"), 1)
        self.assertNotIn("Retired records", text)


if __name__ == "__main__":
    unittest.main(verbosity=1)
