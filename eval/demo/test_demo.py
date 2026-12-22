"""Tests of the demonstration: the stand-ins answer in the shape of the real services, the one command passes, and a removed note
is a regression. Standard library, loopback only; the qmd of the machine is not used.

Run: python3 eval/demo/test_demo.py   (a few minutes: the measurement runs twice)
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run  # noqa: E402
import stub_qmd  # noqa: E402
import stubs  # noqa: E402


class StandIns(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="lim-demo-test-")
        self.addCleanup(self._tmp.cleanup)
        self.home, shelf = Path(self._tmp.name) / "home", Path(self._tmp.name) / "shelf"
        self.home.mkdir()
        run.copy_notes(shelf)
        run.build_index(shelf, self.home)

    def qmd(self, *args) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, str(HERE / "stub_qmd.py"), *args, "--format", "json"], capture_output=True, text=True,
                              env={**os.environ, "XDG_CACHE_HOME": str(self.home / "cache"), "PYTHONDONTWRITEBYTECODE": "1"})

    def test_the_qmd_stand_in_answers_in_the_shape_of_qmd(self):
        hits = json.loads(self.qmd("search", '"night" AND watch*', "-c", "notes", "-n", "5").stdout)
        self.assertEqual([h["file"] for h in hits], ["qmd://notes/quiet-hours.md"])
        self.assertEqual(set(hits[0]), {"docid", "score", "file", "line", "title", "snippet"})
        self.assertTrue(hits[0]["snippet"].startswith("@@ -"))
        self.assertEqual(json.loads(self.qmd("search", "zeppelin", "-c", "notes", "-n", "5").stdout), [])
        near = json.loads(self.qmd("vsearch", "puffin burrows on the slope", "-c", "notes", "-c", "research", "-n", "3").stdout)
        self.assertEqual(near[0]["file"], "qmd://research/puffins/burrows.md")
        missing = self.qmd("search", "watch", "-c", "nowhere", "-n", "5")
        self.assertEqual((missing.returncode, missing.stdout.strip()), (1, "Collection not found: nowhere"))

    def test_the_services_answer_in_the_shape_of_the_real_ones(self):
        server, url = stubs.serve()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)

        def ask(path: str, body: dict) -> dict:
            req = urllib.request.Request(url + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=10) as r:
                return json.loads(r.read())
        data = ask("/embeddings", {"model": "x", "input": ["strong tea", "a cow"]})["data"]
        self.assertEqual([(d["index"], len(d["embedding"])) for d in data], [(0, stub_qmd.DIM), (1, stub_qmd.DIM)])
        results = ask("/rerank", {"query": "strong tea", "documents": ["a cow", "tea, strong"]})["results"]
        self.assertEqual([r["relevance_score"] for r in results], [0.0, 1.0])


class OneCommand(unittest.TestCase):
    def test_the_demonstration_passes_and_a_removed_note_is_a_regression(self):
        with tempfile.TemporaryDirectory(prefix="lim-demo-test-") as tmp:
            report = Path(tmp) / "report.md"
            p = subprocess.run([sys.executable, str(HERE / "run.py"), "--stub-qmd", "--show-regression", "--report", str(report)],
                               capture_output=True, text=True, timeout=1500, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
            self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
            self.assertIn("A STUB (stub_qmd.py), not qmd", p.stdout)
            self.assertIn("NOT a measurement of the quality", p.stdout)
            first, _, second = p.stdout.partition("one note is gone")
            self.assertIn("Exit code 0 — passed", first)
            misses = re.search(r"assoc_all: ([^;]*);", first).group(1)
            self.assertEqual(misses, "d17, d26, d29")                 # the three the output explains one by one
            self.assertIn("REGRESSION: a new miss, qmd: d20", second)
            self.assertIn("Exit code 1 — regression", second)
            self.assertIn("- d26 — decision → notes, tasks, journal", report.read_text(encoding="utf-8"))
        self.assertEqual(list(run.EVAL.glob(".demo-*")), [])            # nothing is left behind


if __name__ == "__main__":
    unittest.main(verbosity=1)
