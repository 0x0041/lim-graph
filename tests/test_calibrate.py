"""The calibrators of the cloud — eval/calibrate_rerank.py and eval/calibrate_facts.py — on synthetic scores: the smallest
threshold with zero false hits (and the most hits), a dry run without a single call, the windows limit/offset without a loss
or a duplicate, a second run appending to the same JSON, incorrect data answered with «Failed» instead of a traceback.
Neither the real stores nor the cloud are reached: the key is the environment alone (setUpModule), the services are stubs.

Run: cd tests && python3 -m unittest test_calibrate
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
PLUGIN = HERE.parent
sys.path.insert(0, str(PLUGIN))            # the plugin's package: limgraph.core, limgraph.relevance
sys.path.insert(0, str(PLUGIN / "eval"))   # the calibrators
from limgraph import core, relevance  # noqa: E402
import calibrate_facts as cf  # noqa: E402
import calibrate_rerank as cr  # noqa: E402

_KEY_PATCHES: list = []


def setUpModule() -> None:
    """The key of the cloud in the tests is the environment alone: limgraph.secrets would read the environment file of Hermes —
    the real key — and a test must never reach the cloud."""
    patcher = mock.patch.object(relevance.secrets, "_ENV", {})
    patcher.start()
    _KEY_PATCHES.append(patcher)


def tearDownModule() -> None:
    for patcher in reversed(_KEY_PATCHES):
        patcher.stop()
    _KEY_PATCHES.clear()


class Sets(unittest.TestCase):
    """A temporary home with the two set files of the calibrators."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="lim-calibrate-")
        self.addCleanup(self._tmp.cleanup)
        self.home = Path(self._tmp.name)
        self.q, self.n = self.home / "questions.tsv", self.home / "negatives.tsv"
        self.write_sets()
        self.out, self.rep = self.home / "calibration.json", self.home / "calibration.md"

    def write_sets(self, questions: str | None = None) -> None:
        questions = questions or "".join(f"q{i:02d}\tquestion {i}\tfact:{i}\t\tfact\n" for i in range(1, 5))
        self.q.write_text("# id\tquestion\texpectation (note:<stem> | fact:<id> | doc:<coll/path>;)\tcomment\ttype\n" + questions, encoding="utf-8")
        self.n.write_text("# id\tquestion\tforbidden (note:<stem> | fact:<id>;)\tcomment\ttype\n"
                          + "".join(f"x{i:02d}\tnegative {i}\t\t\tno-answer\n" for i in range(1, 3)), encoding="utf-8")


class Thresholds(unittest.TestCase):
    """calibrate_rerank.minimal_threshold / above3 / false_in_list on synthetic lists."""

    @staticmethod
    def case(cid: str, scores: list, forbidden=()) -> dict:
        return {"id": cid, "kind": "negative", "forbidden": list(forbidden),
                "lists": {"qmd": [cr.entry("d%d" % i, s, None, False, "d%d" % i in forbidden) for i, s in enumerate(scores)]}}

    def test_the_smallest_threshold_is_just_above_the_strongest_negative(self):
        cases = [self.case("x1", [0.3]), self.case("x2", [0.2973])]
        self.assertEqual(cr.minimal_threshold(cases, "qmd"), (0.3, ["x1", "x2"], []))     # the cut, the negatives false without a floor, those false at 1.0
        self.assertEqual(cr.above3(0.3), 0.306)                                           # the floor keeps score >= floor: the grid above the cut plus the margin
        self.assertEqual(cr.above3(0.2973), 0.303)
        self.assertGreater(cr.above3(0.3) - 0.3, cr.MARGIN - 0.001 - 1e-9)                  # the floor is the grid below the cut plus the margin: from MARGIN - 0.001 to MARGIN above the cut
        self.assertLessEqual(cr.above3(0.3) - 0.3, cr.MARGIN + 1e-9)
        self.assertGreater(cr.above3(0.2973) - 0.2973, cr.MARGIN - 0.001 - 1e-9)
        self.assertLessEqual(cr.above3(0.2973) - 0.2973, cr.MARGIN + 1e-9)
        self.assertEqual((cr.false_in_list(cases[0], "qmd", 0.3), cr.false_in_list(cases[0], "qmd", 0.306)), (True, False))

    def test_the_margin_covers_the_wander_of_one_score_between_calls(self):
        # one and the same pair asked again gets a slightly different score, and a floor right above the cut lets the negative
        # through on the next run. The floor lies from MARGIN - 0.001 to MARGIN above the cut: the guaranteed room is
        # MARGIN - 0.001
        self.assertGreaterEqual(cr.MARGIN - 0.001, 0.004)

    def test_an_expected_record_inside_the_margin_puts_the_floor_in_the_middle(self):
        name = "facts_seeds"

        def case(cid, kind, scores, expected=(False,), known_miss=False):
            return {"id": cid, "kind": kind, "known_miss": known_miss,
                    "lists": {name: [{"candidate": f"{cid}-{i}", "score": s, "status": None, "expected": e, "forbidden": kind == "negative"}
                                      for i, (s, e) in enumerate(zip(scores, expected))]}}
        cases = [case("n1", "negative", [0.41]), case("near", "question", [0.4145], (True,)),
                 case("far", "question", [0.48], (True,)), case("known", "question", [0.412], (True,), known_miss=True),
                 case("nearest", "question", [0.413], (True,)), case("gone", "question", [0.411], (True,))]
        cases[5]["lists"][name][0]["status"] = "retired"
        cut, floor = cases[0]["lists"][name][0]["score"], cr.above3(0.41)
        gap = cr.narrow_gap(cases, name, cut, floor)
        self.assertEqual(gap, {"cut": 0.41, "nearest_expected": 0.413, "floor": 0.412})   # the nearest expected that is not a known miss and not retired; the middle, upwards
        self.assertEqual(cr.narrow_gap(cases[:1] + cases[2:3], name, cut, floor), {})         # 0.48 is outside the margin: nothing is that close
        self.assertEqual(cr.narrow_gap(cases, "facts_results", 0.39, cr.above3(0.39)), {})   # another list has no expected record there

    def test_a_forbidden_record_that_no_floor_removes_is_named(self):
        cases = [self.case("x1", [0.058], forbidden=("d0",))]
        self.assertEqual(cr.minimal_threshold(cases, "qmd"), (0.058, ["x1"], []))         # the forbidden record goes below the floor at 0.059
        self.assertEqual((cr.false_in_list(cases[0], "qmd", 0.058), cr.false_in_list(cases[0], "qmd", cr.above3(0.058))), (True, False))
        self.assertEqual(round(cr.above3(0.058), 6), 0.064)
        cases.append(self.case("x2", [1.0], forbidden=("d0",)))
        cut, at_zero, never = cr.minimal_threshold(cases, "qmd")
        self.assertEqual((cut, never), (None, ["x2"]))                                    # a forbidden record at 1.0: no floor removes it

    def test_the_rule_of_a_false_hit_is_the_one_of_the_eval(self):
        marked = self.case("x1", [0.9, 0.2], forbidden=("d1",))                          # only the forbidden record counts
        self.assertEqual((cr.false_in_list(marked, "qmd", 0.9), cr.false_in_list(marked, "qmd", 0.2)), (False, True))
        plain = self.case("x2", [0.2])                                                    # without a forbidden list any survivor is false
        self.assertEqual((cr.false_in_list(plain, "qmd", 0.0), cr.false_in_list(plain, "qmd", 0.3)), (True, False))
        retired = self.case("x3", [0.9])
        retired["lists"]["qmd"][0]["status"] = "retired"
        self.assertEqual(cr.false_in_list(retired, "qmd", 0.0), False)                   # a retired record is no false hit
        many = self.case("x4", [0.5] * (cr.K + 2), forbidden=("d%d" % (cr.K + 1),))
        self.assertEqual(cr.false_in_list(many, "qmd", 0.5), False)                      # beyond the first K survivors a record is not shown

    def test_the_simulation_cuts_as_the_recall_does(self):
        """The retired leave before the cut and the lists go out by the score: a strong record that stands late in native order is
        shown, and a retired one takes no place."""
        order = ["notes/d%d.md" % i for i in range(cr.K + 2)]
        scores = {p: 0.5 for p in order}
        scores[order[-1]] = 0.9
        case = {"n_tokens": 5, "assoc": {"pools": {"seeds": [], "results": []}, "kinds": {}, "sections": {}, "scores": {}, "status": {}},
                "qmd": {"order": order, "scores": scores, "status": {order[0]: "retired"}}}
        out = cr.simulate(case, dict(relevance.DEFAULT_FLOORS), 0, 3)
        self.assertEqual(out["docs"], [order[-1]] + order[1:cr.K])
        late = self.case("x1", [0.5] * (cr.K + 1) + [0.9], forbidden=("d%d" % (cr.K + 1),))
        self.assertTrue(cr.false_in_list(late, "qmd", 0.5))             # a forbidden record with the best score is shown first

    def test_a_list_without_negatives_needs_no_floor(self):
        cases = [{"id": "q1", "kind": "question", "forbidden": [], "lists": {"qmd": [cr.entry("a.md", 0.4, None, True, False)]}}]
        self.assertEqual(cr.minimal_threshold(cases, "qmd"), (0.0, [], []))


class RunRerank(Sets):
    """calibrate_rerank.run on synthetic rows: the dry run without a call, the windows, the JSON appended, bad data."""

    def setUp(self):
        super().setUp()
        self.cfg = relevance.load_config(self.home / "no-relevance.json")     # the defaults: the cloud model of DEFAULT_RERANK, no file

    @staticmethod
    def case(row, dry: bool) -> dict:
        return {"id": row.id, "q": row.q, "kind": "negative" if row.id.startswith("x") else "question", "type": row.qtype,
                "known_miss": False, "expect": list(row.expect), "forbidden": list(row.forbidden), "lists": {"qmd": []},
                "reranker": None if dry else "cloud"}

    def run_cal(self, case_fn=None, **kw):
        """cr.run with the working Service, the gathering and the scoring of the candidates replaced by stubs; a call of the
        cloud reranker is an error of the test."""
        case_fn = case_fn or (lambda svc, row, negative, assoc, qmd, route, rr, ev, cfg, dry: self.case(row, dry))
        with mock.patch.object(relevance, "load_config", lambda *a, **k: dict(self.cfg)), \
                mock.patch.object(cr, "service", lambda cli, local, **kw: mock.Mock(_nodes={})), \
                mock.patch.object(cr, "gather", lambda svc, cli, col, ev, row: (None, None, (row.qtype, []))), \
                mock.patch.object(cr, "build_case", case_fn), \
                mock.patch.object(relevance.Reranker, "_score", side_effect=AssertionError("the cloud is called")):
            return cr.run(questions=self.q, negatives=self.n, out=self.out, report=self.rep, **kw)

    def test_the_dry_run_makes_no_call_and_the_windows_lose_nothing_and_repeat_nothing(self):
        first = self.run_cal(limit=2, dry_run=True)
        self.assertEqual((first["ok"], first["rows"], first["done"], first["of"], first["offset_next"], first["cloud_calls"], first["complete"]),
                         (True, 2, 2, 6, 2, 0, False), first)
        second = self.run_cal(limit=2, offset=2, dry_run=True)                 # the next window: appended to the same JSON
        self.assertEqual((second["rows"], second["done"], second["offset_next"]), (2, 4, 4))
        third = self.run_cal(offset=4, dry_run=True)                           # 0 — all the rest
        self.assertEqual((third["rows"], third["done"], third["complete"]), (2, 6, True))
        data = json.loads(self.out.read_text(encoding="utf-8"))
        self.assertEqual(sorted(data["rows"]), ["q01", "q02", "q03", "q04", "x01", "x02"])   # the union of the windows is the set, each row once
        self.assertEqual(data["order"], ["q01", "q02", "q03", "q04", "x01", "x02"])          # questions first, then negatives
        self.assertEqual((data["dry_run"], data["model"], data["complete"]), (True, self.cfg["rerank"]["model"], True))
        again = self.run_cal(offset=0, dry_run=True)                           # a second run over the same JSON: the rows done are not gathered again
        self.assertEqual((again["rows"], again["done"], again["complete"]), (0, 6, True))
        self.assertFalse(self.rep.exists())                                    # no scores — no analysis, no report
        printed = io.StringIO()
        with mock.patch.object(relevance, "load_config", lambda *a, **k: dict(self.cfg)), \
                mock.patch.object(cr, "service", lambda cli, local, **kw: mock.Mock(_nodes={})), \
                mock.patch.object(cr, "gather", lambda svc, cli, col, ev, row: (None, None, (row.qtype, []))), \
                mock.patch.object(cr, "build_case", lambda svc, row, negative, assoc, qmd, route, rr, ev, cfg, dry: self.case(row, dry)), \
                contextlib.redirect_stdout(printed):
            code = cr.main(["--dry-run", "--questions", str(self.q), "--negatives", str(self.n), "--out", str(self.out), "--report", str(self.rep)])
        self.assertEqual((code, "Dry run: rows processed 0" in printed.getvalue()), (0, True))

    def test_a_live_run_without_the_consent_or_a_key_is_unable_and_says_so(self):
        r = self.run_cal(limit=1)
        self.assertEqual((r["ok"], r["rows"], r["error"].startswith("Failed: the cloud is off")), (False, 0, True))
        with mock.patch.dict(os.environ, {"LIM_GRAPH_CLOUD": "1"}):
            r = self.run_cal(limit=1)
        self.assertEqual((r["ok"], r["rows"], r["error"].startswith("Failed: no key")), (False, 0, True))   # dry_run off, no key: nothing is gathered

    def test_incorrect_data_is_answered_not_raised(self):
        self.q.write_text("id\tquestion\nq01\tno expectation\n", encoding="utf-8")            # not the columns of the set
        r = self.run_cal(dry_run=True)
        self.assertEqual((r["ok"], r["rows"], r["error"].startswith("Failed: ")), (False, 0, True), r)
        self.write_sets()
        self.out.write_text("not json", encoding="utf-8")                               # a spoiled JSON is made anew, not trusted
        r = self.run_cal(limit=1, dry_run=True)
        self.assertEqual((r["ok"], r["done"]), (True, 1))
        boom = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom"))  # noqa: E731
        r = self.run_cal(case_fn=boom, dry_run=True)
        self.assertEqual((r["ok"], r["error"].startswith("Failed: an unexpected crash: RuntimeError")), (False, True), r)

    def test_the_parallel_mode_writes_the_json_of_the_sequential_one(self):
        """LIM_EVAL_WORKERS (6 by default): the rows run through a pool of threads, a (Service, Collector, Reranker) per thread;
        the gathering, the scoring and the JSON are those of the sequential mode (LIM_EVAL_WORKERS=1), the rows in the order
        of the set; the calls really overlap; a row that fails ends the run at its place, as the loop did."""
        import threading
        import time
        lock, seen = threading.Lock(), {"now": 0, "max": 0}

        def gather(svc, cli, col, ev, row):          # one candidate of every list, scored through the stand-in of the cloud
            with lock:
                seen["now"] += 1
                seen["max"] = max(seen["max"], seen["now"])
            try:
                time.sleep(0.05)
                return ({"seeds": ["fact:1"], "results": [], "kinds": {"fact:1": "fact"}, "texts": {"fact:1": "the text of a fact"},
                         "sections": {}, "variants": [row.q]},
                        {"results": ["notes/a.md"], "texts": {"notes/a.md": "the title of a document"}, "variants": [row.q]}, (row.qtype, []))
            finally:
                with lock:
                    seen["now"] -= 1

        def score(self, query, texts):
            self.calls += 1
            return [0.5] * len(texts)

        def run(workers: str, out: Path, rep: Path):
            with mock.patch.object(relevance, "load_config", lambda *a, **k: dict(self.cfg)), \
                    mock.patch.object(cr, "service", lambda cli, local, **kw: mock.Mock(_nodes={})), \
                    mock.patch.object(cr, "gather", gather), mock.patch.object(cr, "qmd_heads", lambda paths: {}), \
                    mock.patch.object(relevance.Reranker, "_score", score), \
                    mock.patch.dict(os.environ, {"LIM_EVAL_WORKERS": workers, "LIM_GRAPH_CLOUD": "1", relevance.DEFAULT_RERANK["api_key_env"]: "***"}):
                return cr.run(questions=self.q, negatives=self.n, out=out, report=rep)

        one, rep_one = self.home / "one.json", self.home / "one.md"
        r1 = run("1", one, rep_one)
        self.assertEqual((r1["ok"], r1["rows"], r1["complete"], r1["cloud_calls"], seen["max"]), (True, 6, True, 12, 1))
        d1 = json.loads(one.read_text(encoding="utf-8"))
        seen["max"] = 0
        r4 = run("6", self.out, self.rep)
        self.assertGreater(seen["max"], 1)                                                     # the rows were gathered at once
        self.assertEqual({k: v for k, v in r4.items() if k not in ("json", "report")}, {k: v for k, v in r1.items() if k not in ("json", "report")})
        d4 = json.loads(self.out.read_text(encoding="utf-8"))
        self.assertEqual(list(d4["rows"]), list(d1["rows"]))                                  # the order of the set
        self.assertEqual(d4["rows"], d1["rows"])
        self.assertEqual(d4["order"], d1["order"])
        self.assertEqual(d4["analysis"], d1["analysis"])
        strip = lambda text: [line for line in text.splitlines() if not line.startswith("Run:")]  # noqa: E731
        self.assertEqual(strip(self.rep.read_text(encoding="utf-8")), strip(rep_one.read_text(encoding="utf-8")))

        def broken(svc, cli, col, ev, row):
            if row.id == "x02":                                                              # the last row fails: the five before it are kept
                raise cr.Fail("x02: a channel did not answer")
            return gather(svc, cli, col, ev, row)
        with mock.patch.object(relevance, "load_config", lambda *a, **k: dict(self.cfg)), \
                mock.patch.object(cr, "service", lambda cli, local, **kw: mock.Mock(_nodes={})), \
                mock.patch.object(cr, "gather", broken), mock.patch.object(cr, "qmd_heads", lambda paths: {}), mock.patch.object(relevance.Reranker, "_score", score), \
                mock.patch.dict(os.environ, {"LIM_EVAL_WORKERS": "6", "LIM_GRAPH_CLOUD": "1", relevance.DEFAULT_RERANK["api_key_env"]: "***"}):
            r = cr.run(questions=self.q, negatives=self.n, out=self.home / "broken.json", report=self.home / "broken.md")
        self.assertEqual((r["ok"], r["error"]), (False, "Failed: x02: a channel did not answer"))
        self.assertEqual(sorted(json.loads((self.home / "broken.json").read_text(encoding="utf-8"))["rows"]), ["q01", "q02", "q03", "q04", "x01"])


class RunFacts(Sets):
    """calibrate_facts.run on a synthetic set: the table and the suggestion, the dry run without a call, the windows, bad data."""

    class Svc:
        """A stand-in of the Service: three facts in a 4-dimensional space, the question vectors by the text of the question."""
        s = {**core.DEFAULTS, "embedding_model": "embeddinggemma", "embedding_dim": 768}
        vectors = {1: [1.0, 0.0, 0.0, 0.0], 2: [0.0, 1.0, 0.0, 0.0], 3: [0.0, 0.0, 1.0, 0.0]}      # three axes; the fourth is free for the negatives
        questions = {"question 1": [1.0, 0.0, 0.0, 0.0], "question 2": [0.0, 1.0, 0.0, 0.0], "question 3": [0.0, 0.0, 1.0, 0.0],
                     "question 4": [0.8, 0.6, 0.0, 0.0],                                            # cos 0.8 with fact 1, 0.6 with fact 2
                     "negative 1": [0.6, 0.0, 0.0, 0.8], "negative 2": [0.0, 0.45, 0.0, 0.893028]}   # the best fact at 0.6 and at 0.45

        def __init__(self, facts_db: Path):
            self.embeds: list = []
            self._last_embed = None
            self.p = {"facts_db": facts_db}

        def _cfg(self, key, default=None):
            return self.s.get(key, default)

        def _number(self, key, default, notes=None, whole=False):
            return self.s.get(key, default)

        def _current_facts(self):
            return {1: "a", 2: "b", 3: "c"}

        def _fact_vectors(self, facts, model, dim=None):
            return {k: list(v) for k, v in self.vectors.items()} if model == "embeddinggemma" and dim in (None, 4) else {}

        def _embed(self, text):
            self.embeds.append(text)
            self._last_embed = ("embeddinggemma", 4)
            return list(self.questions[text])

    REAL_SERVICE = staticmethod(cf.service)     # before the patch of setUp: the Service of the plugin as a reader

    def setUp(self):
        super().setUp()
        self.write_sets("".join(f"q{i}\tquestion {i}\tfact:{i}\t\tfact\n" for i in (1, 2, 3))
                        + "q4\tquestion 4\tfact:1\t\tfact\n" + "q5\tquestion 5\tnote:stem\t\tfact\n")
        facts_db = self.home / "memory_store.db"
        sqlite3.connect(facts_db).close()                    # an empty store opens read-only: the set is read from the stub
        self.svc = self.Svc(facts_db)
        patcher = mock.patch.object(cf, "service", lambda model=None: self.svc)
        patcher.start()
        self.addCleanup(patcher.stop)
        for name, path in (("QUESTIONS", self.q), ("NEGATIVES", self.n)):
            patcher = mock.patch.object(cf, name, path)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_the_dry_run_makes_no_call(self):
        out = cf.run(limit=2, dry_run=True)
        self.assertEqual((self.svc.embeds, out["dry_run"], out["error"], out["suggestion"]), ([], True, None, None))
        self.assertEqual((out["model"], out["set"]["vectors"], out["questions"]["with_fact"], out["questions"]["total"],
                          out["questions"]["measured"], out["negatives"]["total"]), ("embeddinggemma", 3, 4, 5, 2, 2))
        self.assertEqual(out["table"][0], [0.1, None, None, None])                 # the empty table: no call, no numbers
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            code = cf.main(["--dry-run", "--limit", "2"])
        self.assertEqual((code, self.svc.embeds, "a plan without calls" in printed.getvalue()), (0, [], True))

    def test_the_table_and_the_suggestion_zero_false_and_the_most_hits(self):
        out = cf.run()
        self.assertEqual((out["error"], len(self.svc.embeds)), (None, 6))          # four questions and the two negatives: one call each
        table = {row[0]: (row[1], row[2]) for row in out["table"]}
        self.assertEqual([table[t] for t in (0.1, 0.5, 0.6, 0.65, 0.85, 0.9)], [(4, 2), (4, 1), (4, 1), (4, 0), (3, 0), (3, 0)])
        s = out["suggestion"]
        self.assertEqual((s["knn_para_min_cos"], s["hits"], s["of"], s["false"], s["of_negatives"]), (0.65, 4, 4, 0, 2))
        self.assertEqual((s["weakest_hit"], s["strongest_false"], s["margin"]), (0.8, 0.6, 0.05))
        self.assertEqual({r["id"]: (r["cos_expected"], r["cos_best_other"], r["top"]) for r in out["rows"]}["q4"], (0.8, 0.6, [1, 2, 3]))
        self.assertEqual({r["id"]: r["cos_best"] for r in out["negative_rows"]}, {"x01": 0.6, "x02": 0.45})

    def test_a_negative_that_reaches_every_hit_leaves_no_suggestion(self):
        with mock.patch.dict(self.svc.questions, {"negative 1": [1.0, 0.0, 0.0, 0.0]}):       # as good as the expected fact itself
            s = cf.run()["suggestion"]
        self.assertEqual((s["knn_para_min_cos"], s["reason"].startswith("no threshold without false hits")), (None, True))

    def test_the_windows_lose_nothing_and_repeat_nothing(self):
        a, b = cf.run(limit=2, offset=0), cf.run(limit=2, offset=2)
        self.assertEqual(([r["id"] for r in a["rows"]], [r["id"] for r in b["rows"]]), (["q1", "q2"], ["q3", "q4"]))
        self.assertEqual((a["negatives"]["total"], len(b["negative_rows"])), (2, 2))   # the negatives are measured in every window
        self.assertEqual((a["questions"]["measured"], a["questions"]["with_fact"], b["questions"]["offset"]), (2, 4, 2))

    def test_incorrect_data_is_answered_not_raised(self):
        self.write_sets("q1\tquestion 1\tfact:abc\t\tfact\nq2\tquestion 2\t\t\tfact\n")   # an id that is not a number, no expectation at all
        out = cf.run()
        self.assertEqual((out["questions"]["with_fact"], out["questions"]["total"], self.svc.embeds), (0, 2, ["negative 1", "negative 2"]))   # no fact to expect: the negatives are still measured
        self.write_sets("".join(f"q{i}\tquestion {i}\tfact:{i}\t\tfact\n" for i in (1, 2, 3)))
        self.svc.vectors = {}                                                         # the set of the model is not built
        out = cf.run(limit=1)
        self.assertEqual((out["rows"], out["error"]), ([], "the vectors of the facts (embeddinggemma) are not built — run reembed"))
        self.svc.vectors = self.Svc.vectors
        printed = io.StringIO()
        with mock.patch.object(cf, "service", self.REAL_SERVICE), contextlib.redirect_stdout(printed):
            code = cf.main(["--model", "no-such-model"])                             # an unknown model: «Failed», exit 2
        self.assertEqual((code, printed.getvalue().startswith("Failed: unknown model")), (2, True), printed.getvalue())
        with mock.patch.object(cf, "service", side_effect=OSError("no home")), contextlib.redirect_stdout(io.StringIO()) as printed:
            code = cf.main(["--dry-run"])
        self.assertEqual((code, "Failed: no home" in printed.getvalue()), (2, True))

    def test_render_names_the_rows_and_the_suggestion(self):
        text = cf.render(cf.run(limit=1))
        self.assertIn("Suggestion: knn_para_min_cos = 0.65", text)
        self.assertIn("q1  fact:1  1.0  0.0  [1, 3, 2]", text)
        self.assertIn("x01  0.6  1", text)


if __name__ == "__main__":
    unittest.main()
