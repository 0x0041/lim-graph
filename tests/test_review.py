"""Tests of the review gate on a temporary home: the real home is neither read nor written.

Run: python3 tests/test_review.py   (standard library only)
"""
import contextlib
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

PLUGIN = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PLUGIN))
from limgraph import review  # noqa: E402

PY_FILE = "plugins/lim-graph/limgraph/core.py"
OTHER = "plugins/lim-graph/limgraph/other.py"
CFG = "plugins/lim-graph/plugin.yaml"              # a config: shown by hash only
VENDOR = "plugins/holographic/__init__.py"         # the vendor's plugin: under its own integrity manifest
BASELINE = "plugins/lim-graph/eval/baseline.json"    # data of the measurement, not code
ENTRY = "scripts/companion-entry"                  # an entry point listed in CORE_FILES: inside the core even outside CORE_DIRS
CORE = ("plugins/lim-graph/__init__.py", CFG, PY_FILE, "plugins/lim-graph/limgraph/__main__.py",
        "plugins/lim-graph/limgraph/review.py", "plugins/lim-graph/limgraph/doctor.py",
        "plugins/lim-graph/limgraph/relevance.py", "plugins/lim-graph/limgraph/docs.py",
        "plugins/lim-graph/eval/eval.py", "plugins/lim-graph/eval/eval.sh", ENTRY)


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class Gate(unittest.TestCase):
    """The test core has 11 files and an empty registry: ``status`` is clean only once every file has a record."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="lim-review-test-")
        self.addCleanup(self._tmp.cleanup)
        self.home = Path(self._tmp.name)
        for rel in CORE:
            self.put(rel, "line one\nline two\n")
        old = review.CORE_FILES
        review.CORE_FILES = old + (ENTRY,)           # the companion entry point is part of the core list
        self.addCleanup(setattr, review, "CORE_FILES", old)

    def put(self, rel: str, text: str) -> str:
        p = self.home / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
        return sha(text)

    def gate(self, *args: str):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = review.main([*args, "--home", str(self.home)])
        return code, out.getvalue()

    def registry(self) -> list:
        p = review.registry_path(self.home)
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else []

    def test_hash_matches_writes_registry(self):
        self.assertEqual(self.gate("begin")[0], 0)
        seen = self.put(PY_FILE, "line one\nline two reviewed\n")
        code, out = self.gate("diff")
        self.assertEqual(code, 0, out)
        self.assertIn("+line two reviewed", out)
        self.assertIn(seen, out)
        code, out = self.gate("done", "--expect", seen, "--reviewer", "reviewer-7")
        self.assertEqual(code, 0, out)
        reg = self.registry()
        self.assertEqual([(e["path"], e["sha256"], e["reviewer"], e["verdict"]) for e in reg],
                         [(PY_FILE, seen, "reviewer-7", "accepted")])
        self.assertTrue(all(set(e) == {"path", "sha256", "reviewed_at", "reviewer", "verdict"} for e in reg))
        code, out = self.gate("status")
        self.assertEqual(code, 1)                      # the other ten files still have no record
        self.assertNotIn(PY_FILE, out)
        self.assertEqual(review.unreviewed(self.home)["changed"], [])

    def test_status_is_clean_only_when_every_file_has_a_record(self):
        self.gate("begin")
        for rel in CORE:
            self.put(rel, "line one\nline two\n" + rel + "\n")
        hashes = [sha("line one\nline two\n" + rel + "\n") for rel in CORE]
        self.assertEqual(self.gate("diff")[0], 0)
        code, out = self.gate("done", "--expect", ",".join(hashes), "--reviewer", "reviewer-7")
        self.assertEqual(code, 0, out)
        code, out = self.gate("status")
        self.assertEqual(code, 0, out)
        self.assertIn("without a review record 0", out)
        self.put(CORE[0], "changed afterwards\n")
        code, out = self.gate("status")
        self.assertEqual(code, 1)
        self.assertIn("changed after the review", out)
        self.assertIn(CORE[0], out)

    def test_file_changed_after_diff_is_refused(self):
        self.assertEqual(self.gate("begin")[0], 0)
        seen = self.put(PY_FILE, "first edit\n")
        self.gate("diff")
        self.put(PY_FILE, "edit after the review\n")
        code, out = self.gate("done", "--expect", seen, "--reviewer", "reviewer-7")
        self.assertEqual(code, 1)
        self.assertIn("after the diff", out)
        self.assertIn("is not written", out)
        self.assertEqual(self.registry(), [])
        self.assertEqual(self.gate("status")[0], 1)

    def test_edit_after_review_cannot_pass_its_new_hash(self):
        self.gate("begin")
        self.put(PY_FILE, "first edit\n")
        self.gate("diff")
        later = self.put(PY_FILE, "edit after the review\n")
        code, _ = self.gate("done", "--expect", later, "--reviewer", "reviewer-7")
        self.assertEqual(code, 1)
        self.assertEqual(self.registry(), [])

    def test_wrong_hash_is_refused(self):
        self.gate("begin")
        self.put(PY_FILE, "first edit\n")
        self.gate("diff")
        code, out = self.gate("done", "--expect", sha("something else"), "--reviewer", "reviewer-7")
        self.assertEqual(code, 1)
        self.assertIn("does not match", out)
        self.assertEqual(self.registry(), [])

    def test_done_needs_expect_and_reviewer(self):
        self.gate("begin")
        self.put(PY_FILE, "first edit\n")
        self.gate("diff")
        for args in (("done", "--reviewer", "reviewer-7"), ("done", "--expect", "a" * 64), ("done",),
                     ("done", "--expect", "not-a-hash", "--reviewer", "reviewer-7")):
            code, out = self.gate(*args)
            self.assertEqual(code, 1, args)
            self.assertIn("refused", out)
        self.assertEqual(self.registry(), [])

    def test_done_needs_a_diff(self):
        self.gate("begin")
        seen = self.put(PY_FILE, "first edit\n")
        code, out = self.gate("done", "--expect", seen, "--reviewer", "reviewer-7")
        self.assertEqual(code, 1)
        self.assertIn("no diff", out)
        self.assertEqual(self.registry(), [])

    def test_file_added_after_diff_is_refused(self):
        self.gate("begin")
        seen = self.put(PY_FILE, "first edit\n")
        self.gate("diff")
        self.put(OTHER, "new after the review\n")
        code, out = self.gate("done", "--expect", seen, "--reviewer", "reviewer-7")
        self.assertEqual(code, 1)
        self.assertIn("the set of changed files changed", out)
        self.assertEqual(self.registry(), [])

    def test_nothing_to_accept(self):
        self.gate("begin")
        code, out = self.gate("diff")
        self.assertEqual(code, 0, out)
        self.assertIn("no changes against the baseline", out)
        code, out = self.gate("done", "--expect", "a" * 64, "--reviewer", "reviewer-7")
        self.assertEqual(code, 1)
        self.assertEqual(self.registry(), [])

    def test_without_begin_the_tool_cannot_work(self):
        self.put(PY_FILE, "first edit\n")
        self.assertEqual(self.gate("diff")[0], 2)
        self.assertEqual(self.gate("done", "--expect", "a" * 64, "--reviewer", "reviewer-7")[0], 2)
        code, out = self.gate("status")
        self.assertEqual(code, 1)
        self.assertIn(PY_FILE, out)

    def test_status_shows_a_new_file_until_reviewed(self):
        self.gate("begin")
        seen = self.put(OTHER, "brand new file\n")
        code, out = self.gate("status")
        self.assertEqual(code, 1)
        self.assertIn(OTHER, out)
        diff_file = self.home / "for-reviewer.md"
        code, out = self.gate("diff", "--out", str(diff_file))
        self.assertEqual(code, 0, out)
        self.assertTrue(diff_file.exists())
        self.assertIn("brand new file", diff_file.read_text(encoding="utf-8"))
        self.assertEqual(self.gate("done", "--expect", seen, "--reviewer", "reviewer-7")[0], 0)
        code, out = self.gate("status")
        self.assertEqual(code, 1)                      # the other files still have no record
        self.assertNotIn(OTHER, out)

    def test_config_is_shown_by_hash_only(self):
        self.gate("begin")
        seen = self.put(CFG, "name: demo\napi_key: SK-TEST-SECRET-42\n")
        diff_file = self.home / "for-reviewer.md"
        code, out = self.gate("diff", "--out", str(diff_file))
        self.assertEqual(code, 0, out)
        text = out + diff_file.read_text(encoding="utf-8")
        self.assertIn(seen, text)
        self.assertIn(CFG, text)
        self.assertNotIn("SK-TEST-SECRET-42", text)
        self.assertFalse((review.current_baseline(self.home) / "files" / CFG).exists())

    def test_tampered_baseline_copy_is_detected(self):
        self.gate("begin")
        self.put(PY_FILE, "first edit\n")
        copy = review.current_baseline(self.home) / "files" / PY_FILE
        copy.write_text("tampered reference\n", encoding="utf-8")
        code, out = self.gate("diff")
        self.assertEqual(code, 2)
        self.assertIn("does not match", out)

    def test_deleted_file_is_not_accepted(self):
        self.gate("begin")
        os.remove(self.home / PY_FILE)
        code, out = self.gate("diff")
        self.assertEqual(code, 0, out)
        self.assertIn("DELETED", out)
        code, out = self.gate("done", "--expect", "a" * 64, "--reviewer", "reviewer-7")
        self.assertEqual(code, 1)
        self.assertEqual(self.registry(), [])

    def test_vendors_plugin_is_outside_the_core_and_a_listed_entry_point_is_inside(self):
        self.put(VENDOR, "vendor code\n")
        code, out = self.gate("adopt", "--note", "initial state")
        self.assertEqual(code, 0, out)
        self.put(ENTRY, "#!/bin/sh\nexit 1\n")
        code, out = self.gate("status", "--json")
        st = json.loads(out)
        self.assertEqual(code, 1)
        self.assertEqual(st["total"], len(CORE))
        self.assertEqual(st["changed"], [ENTRY])
        self.assertEqual(st["untracked"], [])
        self.assertNotIn("holographic", out)

    def test_adopt_note_loads_an_empty_registry(self):
        code, out = self.gate("adopt", "--note", "initial state 2026-12-12")
        self.assertEqual(code, 0, out)
        reg = self.registry()
        self.assertEqual(sorted(e["path"] for e in reg), sorted(CORE))
        self.assertTrue(all(set(e) == {"path", "sha256", "reviewed_at", "reviewer", "verdict"} for e in reg))
        self.assertTrue(all(e["reviewer"] == "bootstrap" and "loading without a review: initial state 2026-12-12"
                            == e["verdict"] for e in reg))
        same = sha("line one\nline two\n")
        for rel in CORE:
            self.assertIn(f"{same}  {rel}", out)
        act = list((self.home / "lim-graph").glob("reviewed-bootstrap-*.txt"))
        self.assertEqual(len(act), 1)
        self.assertEqual(act[0].stat().st_mode & 0o777, 0o600)
        text = act[0].read_text(encoding="utf-8")
        self.assertIn("bootstrap", text)
        for rel in CORE:
            self.assertIn(f"{same}  {rel}", text)
        self.assertEqual(self.gate("status")[0], 0)

    def test_adopt_note_is_refused_once_the_registry_is_not_empty(self):
        self.assertEqual(self.gate("adopt", "--note", "initial state")[0], 0)
        code, out = self.gate("adopt", "--note", "once more")
        self.assertEqual(code, 1)
        self.assertIn("the registry is not empty", out)
        self.assertEqual(len(self.registry()), len(CORE))
        self.assertEqual(len(list((self.home / "lim-graph").glob("reviewed-bootstrap-*.txt"))), 1)

    def test_adopt_needs_one_form(self):
        for args in (("adopt",), ("adopt", "--note", "   "), ("adopt", "--expect", "a" * 64),
                     ("adopt", "--expect", "not-a-hash", "--reviewer", "reviewer-7"),
                     ("adopt", "--note", "x", "--expect", "a" * 64, "--reviewer", "reviewer-7"),
                     ("adopt", "--note", "x", "--reviewer", "reviewer-7")):
            code, out = self.gate(*args)
            self.assertEqual(code, 1, args)
            self.assertIn("refused", out)
        self.assertEqual(self.registry(), [])
        self.assertEqual(list((self.home / "lim-graph").glob("reviewed-bootstrap-*.txt")), [])

    def test_adopt_expect_records_only_the_claimed_files(self):
        first = self.put(PY_FILE, "seen by the reviewer\n")
        second = self.put(OTHER, "also seen\n")
        code, out = self.gate("adopt", "--expect", f"{first},{second}", "--reviewer", "reviewer-7")
        self.assertEqual(code, 0, out)
        reg = self.registry()
        self.assertEqual(sorted(e["path"] for e in reg), sorted([OTHER, PY_FILE]))
        self.assertEqual({(e["reviewer"], e["verdict"]) for e in reg}, {("reviewer-7", "accepted")})
        self.assertIn(f"{first}  {PY_FILE}", out)
        self.assertIn(f"{second}  {OTHER}", out)
        act = list((self.home / "lim-graph").glob("reviewed-bootstrap-*.txt"))
        self.assertEqual(len(act), 1)
        text = act[0].read_text(encoding="utf-8")
        self.assertIn("reviewer-7", text)
        self.assertIn(f"{first}  {PY_FILE}", text)
        self.assertEqual(self.gate("status")[0], 1)          # the other files still have no record
        code, out = self.gate("adopt", "--expect", first, "--reviewer", "reviewer-7")   # nothing to add, nothing doubled
        self.assertEqual(code, 0, out)
        self.assertEqual(len(self.registry()), 2)

    def test_adopt_expect_with_one_wrong_hash_refuses_everything(self):
        first = self.put(PY_FILE, "seen by the reviewer\n")
        code, out = self.gate("adopt", "--expect", f"{first},{sha('no such file')}", "--reviewer", "reviewer-7")
        self.assertEqual(code, 1)
        self.assertIn("matched no file", out)
        self.assertEqual(self.registry(), [])
        self.assertEqual(list((self.home / "lim-graph").glob("reviewed-bootstrap-*.txt")), [])

    def test_adopt_refuses_an_unaccepted_diff_of_the_active_baseline(self):
        self.gate("begin")
        seen = self.put(PY_FILE, "unreviewed edit\n")
        self.put(OTHER, "new after begin\n")
        for args in (("adopt", "--note", "initial state"),
                     ("adopt", "--expect", seen, "--reviewer", "reviewer-7")):
            code, out = self.gate(*args)
            self.assertEqual(code, 1, args)
            self.assertIn("unaccepted diff", out)
        self.assertEqual(self.registry(), [])

    def test_adopt_expect_after_done_covers_the_rest_without_touching_the_review(self):
        self.gate("begin")
        seen = self.put(PY_FILE, "reviewed edit\n")
        self.gate("diff")
        self.assertEqual(self.gate("done", "--expect", seen, "--reviewer", "reviewer-7")[0], 0)
        self.assertEqual(self.gate("adopt", "--note", "the rest of the core")[0], 1)      # the registry is not empty any more
        code, out = self.gate("adopt", "--expect", sha("line one\nline two\n"), "--reviewer", "reviewer-8")
        self.assertEqual(code, 0, out)
        reg = self.registry()
        self.assertEqual(len(reg), len(CORE))
        self.assertEqual([(e["reviewer"], e["verdict"], e["sha256"]) for e in reg if e["path"] == PY_FILE],
                         [("reviewer-7", "accepted", seen)])
        self.assertEqual(self.gate("status")[0], 0)

    def test_measurement_baseline_is_data_not_code(self):
        self.put(BASELINE, '{"questions": 25, "false_positives": ["x1"], "misses": {"assoc_seeds": ["q2"]}, '
                           '"replay_misses": [], "history": []}\n')
        self.assertEqual(self.gate("adopt", "--note", "initial state")[0], 0)
        self.gate("begin")
        self.put(BASELINE, '{"questions": 24, "false_positives": ["x1", "x5"], "misses": {"assoc_seeds": ["q2", "q9"]}, '
                           '"replay_misses": [79], "history": [{"code": 1}]}\n')
        code, out = self.gate("status")
        self.assertEqual(code, 0, out)                      # data: a warning, not an unreviewed edit
        self.assertIn("the measurement reference changed", out)
        st = review.unreviewed(self.home)
        self.assertEqual((st["changed"], st["data_changed"]), ([], [BASELINE]))
        diff_file = self.home / "for-reviewer.md"
        code, out = self.gate("diff", "--out", str(diff_file))
        self.assertEqual(code, 0, out)
        text = diff_file.read_text(encoding="utf-8")
        self.assertIn("misses.assoc_seeds: ['q2'] → ['q2', 'q9']", text)
        self.assertIn("false_positives: ['x1'] → ['x1', 'x5']", text)
        self.assertIn("replay_misses: [] → ['79']", text)
        self.assertIn("questions: 25 → 24", text)
        self.assertNotIn("history", text)                   # the whole file is not shown
        self.assertTrue((review.current_baseline(self.home) / "files" / BASELINE).is_file())

    def test_diff_that_fails_leaves_nothing_for_done_to_accept(self):
        self.gate("begin")
        seen = self.put(PY_FILE, "first edit\n")
        copy = review.current_baseline(self.home) / "files" / PY_FILE
        copy.write_text("tampered reference\n", encoding="utf-8")
        code, out = self.gate("diff")
        self.assertEqual(code, 2)
        self.assertIn("does not match", out)
        self.assertFalse((review.current_baseline(self.home) / "changes.json").exists())
        code, out = self.gate("done", "--expect", seen, "--reviewer", "reviewer-7")
        self.assertEqual(code, 1, out)
        self.assertIn("no diff", out)
        self.assertEqual(self.registry(), [])

    def test_a_file_that_left_the_core_list_is_not_a_deletion(self):
        self.gate("begin")
        old = review.CORE_DIRS
        review.CORE_DIRS = ("plugins/lim-graph/limgraph",)         # the list shrank: the rest of the plugin left it
        try:
            code, out = self.gate("diff")
            self.assertEqual(code, 0, out)
            self.assertNotIn("DELETED", out)
            self.assertIn("outside the current core list", out)
            seen = self.put(PY_FILE, "line one\nline two\nedited\n")
            self.gate("diff")
            code, out = self.gate("done", "--expect", seen, "--reviewer", "reviewer-7")
        finally:
            review.CORE_DIRS = old
        self.assertEqual(code, 0, out)
        self.assertEqual([e["path"] for e in self.registry()], [PY_FILE])

    def test_cli(self):
        p = subprocess.run([sys.executable, str(PLUGIN / "limgraph" / "review.py"), "status", "--json",
                            "--home", str(self.home)], env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(p.returncode, 1, p.stderr)
        self.assertEqual(json.loads(p.stdout)["total"], len(CORE) - 1)   # the companion entry point is not in the module's default list
        p = subprocess.run([sys.executable, str(PLUGIN / "limgraph" / "review.py"), "begin", "--home", str(self.home)],
                           env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"), capture_output=True, text=True, timeout=60)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("baseline taken", p.stdout)

    def test_core_file_deleted_outside_the_gate_flow_is_seen_by_status(self):
        for rel in ("plugins/lim-graph/limgraph/review.py", "plugins/lim-graph/limgraph/doctor.py"):
            self.assertIn(rel, review.CORE_FILES)                   # the gate and the doctor are tracked even without CORE_DIRS
        old = review.CORE_DIRS
        review.CORE_DIRS = ()                                        # the directory list is empty: the named files stay
        try:
            files = review.core_files(self.home)
        finally:
            review.CORE_DIRS = old
        self.assertEqual(sorted(files), sorted(review.CORE_FILES))
        self.assertEqual(self.gate("adopt", "--note", "initial state")[0], 0)
        self.assertEqual(self.gate("status")[0], 0)
        os.remove(self.home / PY_FILE)                              # deleted without begin → diff: the «gone» bin must not stay quiet
        code, out = self.gate("status")
        self.assertEqual(code, 1)
        self.assertIn("deleted", out)
        self.assertIn(PY_FILE, out)
        code, out = self.gate("status", "--json")
        self.assertEqual(code, 1)
        st = json.loads(out)
        self.assertEqual((st["deleted"], st["gone"], st["changed"], st["untracked"]), ([PY_FILE], [PY_FILE], [], []))
        self.put(PY_FILE, "line one\nline two\n")                   # restored: clean again
        self.assertEqual(self.gate("status")[0], 0)
        os.remove(self.home / PY_FILE)
        os.symlink("/nonexistent", self.home / PY_FILE)             # a symlink in place of a core file is gone as well
        code, out = self.gate("status")
        self.assertEqual(code, 1)
        self.assertIn("symlink", out)
        (self.home / PY_FILE).unlink()
        self.put(PY_FILE, "line one\nline two\n")
        reg = self.registry()                                       # a path that merely left the core list is reported apart
        reg.append({"path": "plugins/old-place/x.py", "sha256": "a" * 64, "reviewed_at": "x", "reviewer": "r", "verdict": "accepted"})
        review._write_json(review.registry_path(self.home), reg)
        code, out = self.gate("status")
        self.assertEqual(code, 0, out)
        self.assertIn("outside the core list now: 1 (for example, plugins/old-place/x.py)", out)
        self.assertNotIn("deleted", out)


if __name__ == "__main__":
    unittest.main(verbosity=1)
