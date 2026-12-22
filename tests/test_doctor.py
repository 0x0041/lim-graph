"""Tests of the memory doctor on a synthetic home in a temporary folder: the real home is neither read nor written.

Run: python3 tests/test_doctor.py   (standard library only)

The synthetic home carries small copies of the databases and the board base (kanban.db, copied into the state
snapshot as well), a fake qmd, a fake provider (raised in its own process, as with the real one), a fake jobs status
script and a fake integrity verifier, stubs of the two named core files, a fresh backup log and the eval files; the
reranker and the embeddings answer from a local HTTP server started by the test. Exit codes are asserted the way
the scheduler reads them.
"""
import contextlib
import http.server
import io
import json
import os
import re
import shutil
import sqlite3
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

PLUGIN = Path(__file__).resolve().parent.parent
DOCTOR = PLUGIN / "limgraph" / "doctor.py"
sys.path.insert(0, str(PLUGIN))
sys.dont_write_bytecode = True
from limgraph import core, doctor, review  # noqa: E402

FACT = "The user grows basil on the balcony because it needs little care"
LOCKER = "The user's locker number is twelve"
NOTE = "control-note-about-the-beta-test"
NEGATIVES = ("x1\twhat is my locker number?\t\tnot in memory\tno-answer\n"
             "x2\twhich bus did I take last Tuesday?\t\tno personal history in memory\tno-answer\n"
             "x11\thello\t\tgreeting\tno-answer\n")
JOURNAL_LINE = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} code=[012] fail=\S* warn=\S*$")
NOTES = core.DEFAULTS["note_collection"]

MDB = """
create table facts (fact_id integer primary key, content text not null, category text, tags text, trust_score real,
  retrieval_count integer default 0, helpful_count integer default 0, created_at text, updated_at text, hrr_vector blob,
  unhelpful_count integer default 0);
create table fact_versions (version_id integer primary key, fact_id integer not null, seq integer not null,
  content text not null, category text, tags text, valid_from text, valid_to text, valid_to_exact integer not null default 0,
  status text not null, recorded_at text not null, recorded_on text not null, closed_at text, supersedes integer,
  superseded_by integer, trust_score real, src_via text, src_platform text, src_chat_type text, src_chat_id text,
  src_thread_id text, src_session_id text, src_user_id text, src_user_name text, src_origin text);
create table forgotten (fact_id integer, forgotten_at text not null, digests text not null);
create table entities (entity_id integer primary key, name text not null, entity_type text, aliases text, created_at text,
  name_key text);
create table entity_aliases (entity_id integer, alias text);
create table fact_entities (fact_id integer, entity_id integer);
create table fact_embeddings (fact_id integer, vector blob);
create virtual table facts_fts using fts5(content);
"""
SDB = """
create table sessions (id text primary key, source text not null, started_at real not null, title text);
create table messages (id integer primary key, session_id text not null, role text not null, content text,
  timestamp real not null, _compressed_summary integer not null default 0, active integer not null default 1);
create virtual table messages_fts using fts5(content);
"""
KDB = """
create table tasks (id text primary key, title text not null, body text, assignee text, status text not null,
  priority integer default 0, created_by text, created_at integer not null);
"""
BOARD = (("t1", "todo"), ("t2", "todo"), ("t3", "running"), ("t4", "done"), ("t5", "archived"))
FAKE_QMD = r'''import json, os, sys
mode = os.environ.get("FAKE_QMD_MODE", "ok")
args = sys.argv[1:]
if mode == "down":
    sys.stderr.write("qmd: service is down\n")
    sys.exit(1)
if args[:1] == ["status"]:
    files = "0" if mode == "empty" else "3"
    print("QMD Status\n\nDocuments\n  Total:    %s files indexed\n  Vectors:  %s embedded" % (files, files))
elif args[:1] == ["search"]:
    print("[]" if mode == "nohits" else json.dumps([{"file": "qmd://NOTE_COLLECTION/NOTE.md", "score": 0.9}], ensure_ascii=False))
else:
    sys.exit(64)
'''.replace("NOTE_COLLECTION", NOTES)
FAKE_PROVIDER = '''import json, os
class _Provider:
    def initialize(self, session_id=None):
        pass
    def shutdown(self):
        pass
    def handle_tool_call(self, name, args):
        meaning = {"status": os.environ.get("FAKE_STATUS", "ready"),
                   "waiting": int(os.environ.get("FAKE_WAITING", "0")), "model": "fake"}
        return json.dumps({"facts": 2, "facts_with_vector": 2, "search_by_meaning": meaning})
def load_memory_provider(name, register_skills=False):
    return None if os.environ.get("FAKE_PROVIDER") == "missing" else _Provider()
'''
FAKE_CONFIG = '''def load_config():
    return {"memory": {"provider": "fake"}}
def cfg_get(cfg, *keys, default=None):
    for key in keys:
        cfg = cfg.get(key) if isinstance(cfg, dict) else None
    return default if cfg is None else cfg
'''
FAKE_INTEGRITY = '''import os, sys
code = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "exit.code")).read().strip()
print({"0": "verify: OK", "1": "MODIFIED     /demo/modified.py\\nNEW          /demo/new.py",
       "2": "NO MANIFEST  /demo/manifest.sha256"}.get(code, "unexpected"))
sys.exit(int(code))
'''
JOBS_UP = '#!/bin/sh\necho "memory-backup: running"\necho "memory-qmd: running"\necho "no pause"\n'
JOBS_STOPPED = '#!/bin/sh\necho "memory-backup: stopped"\necho "memory-qmd: running"\necho "no pause"\n'
CORE_STUBS = ("plugins/lim-graph/limgraph/review.py", "plugins/lim-graph/limgraph/doctor.py")   # the named core files: stubs in the synthetic home


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, code, obj):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send(200, {"status": "ok"}) if self.path == "/health" else self._send(404, {})

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self._send(200, {"data": [{"embedding": [0.1, 0.2, 0.3]}]}) if self.path == "/v1/embeddings" else self._send(404, {})


def put(home: Path, rel: str, text: str, executable: bool = False) -> Path:
    p = home / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    if executable:
        p.chmod(0o755)
    return p


def add_fact(home: Path, text: str, fact_id: int) -> None:
    c = sqlite3.connect(home / "memory_store.db")
    c.execute("insert into facts (fact_id, content, category) values (?, ?, 'user_pref')", (fact_id, text))
    c.execute("insert into fact_versions (version_id, fact_id, seq, content, status, recorded_at, recorded_on, src_origin) "
              "values (?, ?, 1, ?, 'current', '2024-12-01 10:00:00', '2024-12-01', 'said')", (fact_id, fact_id, text))
    c.execute("insert into facts_fts (rowid, content) values (?, ?)", (fact_id, text))
    c.commit()
    c.close()


def write_eval(home: Path, code=0, regress=(), age=0.0, known=(), at=None) -> None:
    at = at or time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(time.time() - age))
    word = {0: "passed", 1: "regression", 2: "broken measurement"}[code]
    text = f"# Recall measurement\n\nRun: {at}. Exit code: **{code} — {word}**.\n\n"
    text += "".join(f"- REGRESSION: {r}\n" for r in regress)
    put(home, "eval/eval-report.md", text)
    put(home, "eval/baseline.json", json.dumps({"last": {"at": at, "code": code}, "false_positives": list(known),
                                                "misses": {"assoc_seeds": []}, "history": []}))
    put(home, "eval/questions.tsv", f"q1\twhere is the note about the beta test?\tnote:{NOTE}\t\tfact\n")
    put(home, "eval/negatives.tsv", NEGATIVES)


def make_board(path: Path, cards=BOARD) -> Path:
    """The board base (the embedded kanban) with cards (id, status)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(path)
    c.executescript(KDB)
    c.executemany("insert into tasks (id, title, status, created_at) values (?, ?, ?, 0)",
                  [(i, f"card {i}", s) for i, s in cards])
    c.commit()
    c.close()
    return path


def make_home(home: Path, facts=(FACT,), orphan=False, integrity=0) -> Path:
    store = sqlite3.connect(home / "memory_store.db")
    store.executescript(MDB)
    for i, text in enumerate(facts, 1):
        store.execute("insert into facts (fact_id, content, category) values (?, ?, 'user_pref')", (i, text))
        store.execute("insert into fact_versions (version_id, fact_id, seq, content, status, recorded_at, recorded_on, src_origin) "
                      "values (?, ?, 1, ?, 'current', '2024-12-01 10:00:00', '2024-12-01', 'said')", (i, i, text))
        store.execute("insert into facts_fts (rowid, content) values (?, ?)", (i, text))
    if orphan:
        store.execute("insert into facts (fact_id, content, category) values (?, 'A fact without a version', 'general')", (len(facts) + 1,))
    store.commit()
    store.close()
    state = sqlite3.connect(home / "state.db")
    state.executescript(SDB)
    state.execute("insert into sessions (id, source, started_at, title) values ('s1', 'cli', ?, 'Doctor check')",
                  (time.time() - 3600,))
    state.execute("insert into messages (id, session_id, role, content, timestamp) values "
                  "(1, 's1', 'user', 'a doctor check on a synthetic home', ?)", (time.time() - 3600,))
    state.execute("insert into messages_fts (rowid, content) values (1, 'a doctor check on a synthetic home')")
    state.commit()
    state.close()
    put(home, doctor.JOBS_SCRIPT, JOBS_UP, executable=True)
    put(home, doctor.INTEGRITY_SCRIPT, FAKE_INTEGRITY)
    put(home, str(Path(doctor.INTEGRITY_SCRIPT).parent / "exit.code"), str(integrity))
    for rel in CORE_STUBS:
        put(home, rel, "# a stub of a core file\n")
    put(home, doctor.BACKUP_LOG, time.strftime("%Y-%m-%d %H:%M", time.localtime(time.time() - 600)) +
        " ok: snapshot 20300101-000000 checked on the mirror\n")
    snap = home / doctor.SNAPSHOTS_DIR / time.strftime("%Y%m%d-%H%M%S", time.localtime(time.time() - 600))
    snap.mkdir(parents=True)
    shutil.copy2(make_board(home / "kanban.db"), snap / "kanban.db")      # the board base and its copy in the snapshot
    put(home, "hermes-agent/plugins/__init__.py", "")
    put(home, "hermes-agent/plugins/memory/__init__.py", FAKE_PROVIDER)
    put(home, "hermes-agent/hermes_cli/__init__.py", "")
    put(home, "hermes-agent/hermes_cli/config.py", FAKE_CONFIG)
    qmd_py = put(home, "bin/qmd.py", FAKE_QMD.replace("NOTE", NOTE))
    put(home, "bin/qmd", f'#!/bin/sh\nexec "{sys.executable}" "{qmd_py}" "$@"\n', executable=True)
    write_eval(home)
    return home


def env_for(home: Path, port: int) -> dict:
    return dict(os.environ, HERMES_HOME=str(home), HERMES_AGENT_DIR=str(home / "hermes-agent"),
                LIM_QMD_CLI=str(home / "bin" / "qmd"), LIM_DOCTOR_EVAL_DIR=str(home / "eval"),
                LIM_DOCTOR_RERANK_URL=f"http://127.0.0.1:{port}/health",
                LIM_DOCTOR_EMBED_URL=f"http://127.0.0.1:{port}/v1/embeddings",
                XDG_CACHE_HOME=str(home / "cache"), XDG_CONFIG_HOME=str(home / "config"),
                PYTHONDONTWRITEBYTECODE="1")


class Doctor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        cls.port = cls.httpd.server_address[1]
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="lim-doctor-test-")
        self.addCleanup(self._tmp.cleanup)
        self.home = Path(self._tmp.name)
        make_home(self.home)
        # the synthetic core (the stubs of the named core files) gets its initial record: the review layer is then clean
        with contextlib.redirect_stdout(io.StringIO()):
            review.main(["adopt", "--note", "a synthetic home for the test", "--home", str(self.home)])

    def doctor(self, *args, env=None, home=None):
        p = self.raw(*args, env=env, home=home)
        try:
            return p.returncode, json.loads(p.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            self.fail(f"the doctor did not print JSON (code {p.returncode}):\n{p.stdout}\n{p.stderr}")

    def raw(self, *args, env=None, home=None, json_out=True):
        """The doctor as the scheduler runs it: exit code and raw output."""
        cmd = [sys.executable, str(DOCTOR), "--home", str(home or self.home), *(["--json"] if json_out else []), *args]
        return subprocess.run(cmd, env=dict(env_for(home or self.home, self.port), **(env or {})), capture_output=True,
                              text=True, timeout=300)

    def checks(self, data, layer):
        return {c["name"]: c for c in (data["checks"].get(layer) or [])}

    def test_healthy_home_is_green(self):
        code, data = self.doctor()
        self.assertEqual(code, 0, data)
        self.assertEqual((data["fail"], data["warn"]), ([], []))
        self.assertEqual(data["layers"], list(doctor.LAYERS))
        self.assertEqual(self.checks(data, "vectors")["status"]["status"], "ok")
        self.assertEqual(self.checks(data, "graph")["stale"]["status"], "ok")
        self.assertEqual(self.checks(data, "negatives")["x11"]["status"], "ok")
        self.assertTrue((self.home / "lim-graph" / "graph.db").is_file())        # the empty graph was built

    def test_text_mode_report_marks_what_was_not_checked(self):
        p = self.raw("--layers", "db,search,provenance")
        self.assertEqual(p.returncode, 0, p.stderr)
        report = Path(json.loads(p.stdout.strip().splitlines()[-1])["report"])
        self.assertEqual(stat.S_IMODE(report.stat().st_mode), 0o600)
        text = report.read_text(encoding="utf-8")
        for needle in ("# Memory doctor", "checked with a live tool", "not checked", "## Layers", "state.db"):
            self.assertIn(needle, text)
        p = self.raw(json_out=False)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("# Memory doctor", p.stdout)
        self.assertIn("exit code: **0**", p.stdout)
        self.assertIn("not checked", p.stdout)
        nums = re.findall(r"^### (\d+)\. ", p.stdout, re.M)         # every section has a number of its own
        self.assertEqual(nums, [str(i) for i in range(1, len(doctor.LAYERS) + 1)])
        self.assertEqual(len(set(nums)), len(nums))

    def test_report_or_journal_failure_is_code_2_without_traceback(self):
        d = self.home / "logs" / "doctor"
        d.write_text("not a directory\n", encoding="utf-8")                # a regular file where the reports go
        p = self.raw("--quick", "--layers", "db")
        self.assertEqual(p.returncode, 2, p.stderr)
        self.assertNotIn("Traceback", p.stderr)
        self.assertIn("the doctor could not pass: the report was not written", p.stderr)
        data = json.loads(p.stdout.strip().splitlines()[-1])
        self.assertEqual((data["code"], data["report"]), (2, None))
        line = (self.home / "logs" / "doctor.log").read_text(encoding="utf-8").splitlines()[-1]
        self.assertTrue(line.endswith("code=2 fail=- warn=-"), line)         # the journal line carries the same code
        d.unlink()
        d.mkdir()
        (self.home / "logs" / "doctor.log").unlink()
        (self.home / "logs" / "doctor.log").mkdir()                          # now the journal cannot be written
        p = self.raw("--quick", "--layers", "db")
        self.assertEqual(p.returncode, 2, p.stderr)
        self.assertNotIn("Traceback", p.stderr)
        self.assertIn("the doctor could not pass: the journal was not written", p.stderr)
        report = Path(json.loads(p.stdout.strip().splitlines()[-1])["report"])
        self.assertIn("exit code: **2**", report.read_text(encoding="utf-8"))   # corrected in place, not left at 0
        self.assertEqual(stat.S_IMODE(report.stat().st_mode), 0o600)

    def test_report_and_baseline_mismatch_fails_recall(self):
        base = json.loads((self.home / "eval" / "baseline.json").read_text(encoding="utf-8"))
        base["last"]["code"] = 1                                       # the report says 0: edited by hand or the run was cut short
        put(self.home, "eval/baseline.json", json.dumps(base))
        code, data = self.doctor("--quick", "--layers", "recall")
        self.assertEqual(code, 1)
        self.assertIn("recall:baseline", data["fail"])
        self.assertIn("the report and the reference differ", self.checks(data, "recall")["baseline"]["text"])
        write_eval(self.home)
        base = json.loads((self.home / "eval" / "baseline.json").read_text(encoding="utf-8"))
        base["last"]["at"] = "2024-12-01 00:00:00"
        put(self.home, "eval/baseline.json", json.dumps(base))        # another time in the baseline: the same
        self.assertIn("recall:baseline", self.doctor("--layers", "recall")[1]["fail"])
        write_eval(self.home)                                          # consistent again: green
        self.assertEqual(self.doctor("--layers", "recall")[0], 0)

    def test_deleted_core_file_is_a_review_warning(self):
        os.remove(self.home / CORE_STUBS[0])                           # a core file deleted after adopt --note, without begin → diff
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(review.main(["status", "--home", str(self.home)]), 1)
        self.assertIn("deleted", out.getvalue())
        code, data = self.doctor("--layers", "review")
        self.assertEqual(code, 0, data)
        self.assertEqual(data["warn"], ["review:deleted"])
        self.assertIn(CORE_STUBS[0], self.checks(data, "review")["deleted"]["text"])

    def test_quick_mode_does_not_open_the_graph(self):
        graph = self.home / "lim-graph" / "graph.db"
        self.assertFalse(graph.exists())
        code, data = self.doctor("--quick", "--layers", "graph,negatives")
        self.assertEqual(code, 0, data)
        self.assertFalse(graph.exists())                               # core.Service() would have created it
        self.assertEqual([c["status"] for c in data["checks"]["graph"]], ["skip"])
        self.assertIn("quick mode", self.checks(data, "graph")["graph"]["text"])
        self.assertEqual(self.checks(data, "negatives")["probes"]["status"], "skip")
        self.assertEqual((data["fail"], data["warn"]), ([], []))

    def test_journal_line(self):
        self.assertEqual(self.doctor()[0], 0)
        line = (self.home / "logs" / "doctor.log").read_text(encoding="utf-8").splitlines()[-1]
        self.assertRegex(line, JOURNAL_LINE)
        self.assertTrue(line.endswith("code=0 fail=- warn=-"), line)
        add_fact(self.home, LOCKER, 2)
        code, data = self.doctor()
        self.assertEqual(code, 0)
        self.assertEqual(data["warn"], ["negatives:x1"])
        line = (self.home / "logs" / "doctor.log").read_text(encoding="utf-8").splitlines()[-1]
        self.assertRegex(line, JOURNAL_LINE)
        self.assertTrue(line.endswith("code=0 fail=- warn=negatives:x1"), line)
        (self.home / "state.db").write_bytes(b"not a database " * 64)
        code, data = self.doctor()
        self.assertEqual(code, 1)
        self.assertIn("db:state.db.quick_check", data["fail"])
        line = (self.home / "logs" / "doctor.log").read_text(encoding="utf-8").splitlines()[-1]
        self.assertRegex(line, JOURNAL_LINE)

    def test_broken_database_fails(self):
        (self.home / "state.db").write_bytes(b"this is not a database at all " * 64)
        code, data = self.doctor()
        self.assertEqual(code, 1)
        self.assertIn("db:state.db.quick_check", data["fail"])

    def test_unavailable_qmd_fails(self):
        code, data = self.doctor(env={"FAKE_QMD_MODE": "down"})
        self.assertEqual(code, 1)
        self.assertIn("search:qmd_status", data["fail"])
        code, data = self.doctor(env={"FAKE_QMD_MODE": "nohits"})
        self.assertEqual(code, 1)
        self.assertIn("search:control_search", data["fail"])
        code, data = self.doctor(env={"FAKE_QMD_MODE": "empty"})
        self.assertEqual(code, 1)
        self.assertIn("search:index_empty", data["fail"])

    def test_stale_eval_report_fails_recall(self):
        write_eval(self.home, age=3 * 86400)
        code, data = self.doctor()
        self.assertEqual(code, 1)
        self.assertIn("recall:freshness", data["fail"])
        write_eval(self.home, age=86400)                 # a day old is still fresh
        self.assertEqual(self.doctor()[0], 0)

    def test_known_false_positives_are_a_warning(self):
        write_eval(self.home, code=1, regress=["false positives: x1 (assoc_seeds+assoc_all+qmd); x2 (qmd)"],
                   known=["x1", "x2", "x3"])
        code, data = self.doctor()
        self.assertEqual(code, 0, data)
        self.assertEqual(data["warn"], ["recall:false_positives"])
        self.assertIn("all of them are in the reference", self.checks(data, "recall")["false_positives"]["text"])

    def test_new_miss_or_unknown_false_positive_fails_recall(self):
        write_eval(self.home, code=1, regress=["a new miss, assoc_seeds: q7"], known=["x1"])
        code, data = self.doctor()
        self.assertEqual(code, 1)
        self.assertIn("recall:regression", data["fail"])
        write_eval(self.home, code=1, regress=["false positives: x1 (assoc_seeds); x9 (qmd)"], known=["x1"])
        code, data = self.doctor()
        self.assertEqual(code, 1)
        self.assertIn("recall:false_positives", data["fail"])
        write_eval(self.home, code=1, regress=[])         # code 1 without a list of reasons cannot be explained
        self.assertIn("recall:regression", self.doctor()[1]["fail"])
        write_eval(self.home, code=2)
        code, data = self.doctor()
        self.assertEqual(code, 1)
        self.assertIn("recall:exit_code", data["fail"])
        (self.home / "eval" / "eval-report.md").write_text("# empty\n", encoding="utf-8")
        self.assertIn("recall:report", self.doctor()[1]["fail"])

    def test_negative_probe_that_surfaces_is_only_a_warning(self):
        add_fact(self.home, LOCKER, 2)
        code, data = self.doctor()
        self.assertEqual(code, 0, data)
        self.assertEqual(data["warn"], ["negatives:x1"])
        text = self.checks(data, "negatives")["x1"]["text"]
        self.assertIn("fact fact:2", text)
        report = Path(data["report"]).read_text(encoding="utf-8")
        self.assertIn("fact fact:2", report)
        self.assertNotIn("twelve", text + report)          # record names only, no text of facts
        self.assertNotIn(FACT, report)

    def test_integrity_codes(self):
        put(self.home, str(Path(doctor.INTEGRITY_SCRIPT).parent / "exit.code"), "1")
        code, data = self.doctor("--layers", "integrity")
        self.assertEqual(code, 0)
        self.assertEqual(data["warn"], ["integrity:differences"])
        self.assertIn("waits for the manifest", self.checks(data, "integrity")["differences"]["text"])
        put(self.home, str(Path(doctor.INTEGRITY_SCRIPT).parent / "exit.code"), "2")
        code, data = self.doctor("--layers", "integrity")
        self.assertEqual(code, 1)
        self.assertEqual(data["fail"], ["integrity:manifest"])

    def test_backup_lines(self):
        put(self.home, doctor.BACKUP_LOG, time.strftime("%Y-%m-%d %H:%M") + f" {doctor.BACKUP_SKIP_MARK} — skipped\n")
        code, data = self.doctor("--layers", "backup")
        self.assertEqual(code, 0)
        self.assertEqual(data["warn"], ["backup:mirror"])
        put(self.home, doctor.BACKUP_LOG, time.strftime("%Y-%m-%d %H:%M", time.localtime(time.time() - 30 * 3600)) +
            " ok: snapshot checked on the mirror\n")
        code, data = self.doctor("--layers", "backup")
        self.assertEqual(code, 1)
        self.assertIn("backup:freshness", data["fail"])

    def test_unreviewed_edit_is_a_warning(self):
        put(self.home, "plugins/lim-graph/limgraph/extra.py", "x = 1\n")
        code, data = self.doctor("--layers", "review")
        self.assertEqual(code, 0)
        self.assertEqual(data["warn"], ["review:untracked"])

    def test_quick_mode_skips_the_slow_checks(self):
        self.assertEqual(self.doctor()[0], 0)                                   # builds the graph once
        built = self.built_at()
        code, data = self.doctor("--quick")
        self.assertEqual(code, 0, data)
        self.assertEqual(data["warn"], [])
        self.assertEqual(self.checks(data, "vectors")["provider"]["status"], "skip")
        self.assertEqual(self.checks(data, "negatives")["probes"]["status"], "skip")
        self.assertEqual(self.checks(data, "search")["control_search"]["status"], "skip")
        self.assertEqual(self.built_at(), built)                                # nothing was rebuilt

    def built_at(self):
        c = sqlite3.connect(self.home / "lim-graph" / "graph.db")
        info = json.loads(c.execute("select value from meta where key='info'").fetchone()[0])
        c.close()
        return info.get("built_at")

    def test_layers_selects_a_subset(self):
        code, data = self.doctor("--layers", "db,recall")
        self.assertEqual(code, 0)
        self.assertEqual(data["layers"], ["db", "recall"])
        self.assertEqual(sorted(data["checks"]), ["db", "recall"])

    def test_reports_are_private_and_only_thirty_are_kept(self):
        d = self.home / "logs" / "doctor"
        d.mkdir(parents=True)
        for i in range(34):
            (d / f"20250101-{i:06d}.md").write_text("an old report\n", encoding="utf-8")
            (d / f"notes-{i}.md").write_text("a foreign file\n", encoding="utf-8")       # not a doctor report: stays
        code, data = self.doctor()
        self.assertEqual(code, 0)
        self.assertEqual(data["removed_reports"], 5)
        kept = sorted(p.name for p in d.iterdir() if re.match(r"^\d{8}-\d{6}(-\d+)?\.md$", p.name))
        self.assertEqual(len(kept), 30)
        self.assertEqual(stat.S_IMODE(Path(data["report"]).stat().st_mode), 0o600)
        self.assertEqual(len(list(d.glob("notes-*.md"))), 34)

    def test_no_environment_is_code_2(self):
        empty = self.home / "empty"
        empty.mkdir()
        code, data = self.doctor(home=empty)
        self.assertEqual(code, 2)
        self.assertIn("no environment", data["error"])
        self.assertTrue(data["report"].endswith(".md"))
        code, data = self.doctor(home=self.home / "nowhere")
        self.assertEqual(code, 2)
        self.assertIsNone(data["report"])
        p = self.raw("--layers", "nope")
        self.assertEqual(p.returncode, 2)
        self.assertIn("unknown layers", p.stderr)

    def test_doctor_without_numpy_cannot_check_vectors(self):
        code, data = self.doctor(env={"FAKE_STATUS": "unavailable: numpy is not installed"})
        self.assertEqual(code, 2)
        self.assertIn("numpy", data["error"])
        code, data = self.doctor(env={"FAKE_PROVIDER": "missing"})
        self.assertEqual(code, 1)
        self.assertIn("vectors:provider", data["fail"])
        code, data = self.doctor(env={"FAKE_WAITING": "3"})
        self.assertEqual(code, 0)
        self.assertEqual(data["warn"], ["vectors:waiting"])

    def test_fact_without_current_version_fails(self):
        home = self.home / "orphan"
        home.mkdir()
        make_home(home, orphan=True)
        code, data = self.doctor("--layers", "db", home=home)
        self.assertEqual(code, 1)
        self.assertIn("db:no_current_version", data["fail"])

    def test_dangling_link_and_stopped_job_are_warnings(self):
        c = sqlite3.connect(self.home / "lim-graph" / "graph.db")
        c.executescript(core.SCHEMA)
        c.execute("insert into links (src, dst, relation, note) values ('fact:1', 'fact:999', 'related_to', 'synthetic')")
        c.commit()
        c.close()
        put(self.home, doctor.JOBS_SCRIPT, JOBS_STOPPED, executable=True)
        code, data = self.doctor("--layers", "services,graph")
        self.assertEqual(code, 0, data)
        self.assertIn("graph:dangling_links", data["warn"])
        self.assertIn("services:jobs-stopped", data["warn"])

    def test_board_layer_is_green_when_the_board_is_in_place(self):
        code, data = self.doctor("--quick", "--layers", "board")
        self.assertEqual(code, 0, data)
        self.assertEqual((data["fail"], data["warn"]), ([], []))
        got = self.checks(data, "board")
        self.assertEqual(list(got), ["board_file", "board_check", "board_backup", "cards"])
        self.assertEqual([got[n]["status"] for n in ("board_file", "board_check", "board_backup")], ["ok"] * 3)
        self.assertEqual(got["cards"]["status"], "info")                      # a reference line, not a check
        for needle in ("in total 5", "todo 2", "running 1", "done 1", "archived 1", "triage 0", "blocked 0"):
            self.assertIn(needle, got["cards"]["text"])
        self.assertNotIn("outside the status list", got["cards"]["text"])
        for n in got:
            self.assertTrue(got[n]["how"].startswith(doctor.LIVE), got[n]["how"])
        self.assertIn(str(self.home / "kanban.db"), got["board_file"]["text"])
        self.assertIn("mode=ro", got["board_check"]["how"])
        p = self.raw("--quick", "--layers", "board", json_out=False)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("### 12. Task board (`board`) — ok", p.stdout)

    def test_board_without_the_file_fails(self):
        os.remove(self.home / "kanban.db")
        code, data = self.doctor("--quick", "--layers", "board")
        self.assertEqual(code, 1)
        self.assertEqual(data["fail"], ["board:board_file"])
        got = self.checks(data, "board")
        self.assertEqual(list(got), ["board_file"])
        self.assertIn("the board base is not found at the path", got["board_file"]["text"])
        self.assertIn(str(self.home / "kanban.db"), got["board_file"]["text"])

    def test_broken_board_fails_check(self):
        (self.home / "kanban.db").write_bytes(b"this is not a board at all " * 64)
        code, data = self.doctor("--quick", "--layers", "board")
        self.assertEqual(code, 1)
        self.assertEqual(data["fail"], ["board:board_check"])
        got = self.checks(data, "board")
        self.assertEqual(got["board_file"]["status"], "ok")
        self.assertIn("the board base does not open", got["board_check"]["text"])
        self.assertNotIn("board_backup", got)
        (self.home / "kanban.db").unlink()
        c = sqlite3.connect(self.home / "kanban.db")                        # a whole base, but not a board
        c.execute("create table other (a text)")
        c.commit()
        c.close()
        code, data = self.doctor("--quick", "--layers", "board")
        self.assertEqual(code, 1)
        self.assertEqual(data["fail"], ["board:board_check"])
        self.assertIn("there is no tasks table", self.checks(data, "board")["board_check"]["text"])

    def test_board_missing_from_the_snapshot_fails_backup(self):
        os.remove(next(iter((self.home / doctor.SNAPSHOTS_DIR).iterdir())) / "kanban.db")
        code, data = self.doctor("--quick", "--layers", "board")
        self.assertEqual(code, 1)
        self.assertEqual(data["fail"], ["board:board_backup"])
        got = self.checks(data, "board")
        self.assertEqual(got["board_check"]["status"], "ok")                # the base itself is whole
        self.assertIn("the board base does not enter the state snapshot", got["board_backup"]["text"])
        self.assertEqual(got["cards"]["status"], "info")

    def test_board_backup_is_not_checked_without_snapshots(self):
        shutil.rmtree(self.home / doctor.SNAPSHOTS_DIR)
        code, data = self.doctor("--quick", "--layers", "board")
        self.assertEqual(code, 0, data)
        self.assertEqual((data["fail"], data["warn"]), ([], []))
        got = self.checks(data, "board")
        self.assertEqual(got["board_backup"]["status"], "skip")
        self.assertIn("no state snapshots", got["board_backup"]["text"])

    def test_board_path_comes_from_the_environment(self):
        other = make_board(self.home / "elsewhere" / "board.db", (("t9", "review"), ("t10", "blocked"), ("t11", "weird")))
        shutil.copy2(other, next(iter((self.home / doctor.SNAPSHOTS_DIR).iterdir())) / "board.db")   # under its own name
        code, data = self.doctor("--quick", "--layers", "board", env={"HERMES_KANBAN_DB": str(other)})
        self.assertEqual(code, 0, data)
        got = self.checks(data, "board")
        self.assertIn(str(other), got["board_file"]["text"])
        self.assertIn("HERMES_KANBAN_DB", got["board_file"]["text"])
        text = got["cards"]["text"]
        for needle in ("in total 3", "review 1", "blocked 1", "todo 0"):
            self.assertIn(needle, text)
        self.assertIn("outside the status list 1", text)

    def test_board_root_comes_from_the_environment_and_the_profile_root(self):
        shared = self.home / "shared-root"
        make_board(shared / "kanban.db")
        code, data = self.doctor("--quick", "--layers", "board", env={"HERMES_KANBAN_HOME": str(shared)})
        self.assertEqual(code, 0, data)
        got = self.checks(data, "board")
        self.assertIn(str(shared / "kanban.db"), got["board_file"]["text"])
        self.assertIn("HERMES_KANBAN_HOME", got["board_file"]["text"])
        profile = self.home / "profiles" / "work"                 # a profile's home: the board is the root's one
        profile.mkdir(parents=True)
        make_home(profile)
        os.remove(profile / "kanban.db")
        code, data = self.doctor("--quick", "--layers", "board", home=profile)
        self.assertEqual(code, 0, data)
        got = self.checks(data, "board")
        self.assertEqual(got["board_file"]["status"], "ok")
        self.assertIn(str(self.home / "kanban.db"), got["board_file"]["text"])
        self.assertNotIn(str(profile / "kanban.db"), got["board_file"]["text"])

    def test_board_with_another_file_name_is_looked_up_by_that_name(self):
        db = make_board(self.home / "boards" / "my-board.db", (("t9", "review"),))
        snap = next(iter((self.home / doctor.SNAPSHOTS_DIR).iterdir()))
        shutil.copy2(db, snap / "my-board.db")
        os.remove(snap / "kanban.db")                               # the snapshot knows only the board's own name
        code, data = self.doctor("--quick", "--layers", "board", env={"HERMES_KANBAN_DB": str(db)})
        self.assertEqual(code, 0, data)
        got = self.checks(data, "board")
        self.assertEqual(got["board_backup"]["status"], "ok")
        self.assertIn("my-board.db", got["board_backup"]["text"])
        os.remove(snap / "my-board.db")
        code, data = self.doctor("--quick", "--layers", "board", env={"HERMES_KANBAN_DB": str(db)})
        self.assertEqual(code, 1)
        self.assertEqual(data["fail"], ["board:board_backup"])
        text = self.checks(data, "board")["board_backup"]["text"]
        self.assertIn("the board base does not enter the state snapshot", text)
        self.assertIn("there is no my-board.db", text)
        self.assertNotIn("kanban.db", text)


if __name__ == "__main__":
    unittest.main(verbosity=1)
