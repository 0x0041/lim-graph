"""Memory stack «doctor» in one run: layers → report → exit code → journal line.

The doctor is a foreign process: it sees its own provider instance, not the gateway's one. Whatever cannot be
checked from here is written into the report as «not checked» — never as «ok».

Layers (``--layers a,b``; default all), in the order of the design:
  db          four databases opened read-only: pragma quick_check = ok; every fact has exactly one current version
  vectors     the provider raised in its own process, as the import script does: fact_store stats →
              search_by_meaning.status = ready, waiting = 0
  services    the jobs status script, the reranker and the embeddings: a local service that is configured is asked; a cloud one
              is only named — the doctor makes no paid call for a check; none at all is WARN: the recall then works by words
              and its output is not filtered
  search      qmd status and a control search for a note the eval knows; live session_search is not checked here
  graph       core.Service(): stale: false, dangling_links: 0 — full mode only. --quick does not raise the Service
              at all (its constructor opens graph.db for writing and creates it): the layer is marked «not checked»
  recall      freshness and exit code of the last eval.sh (eval-report.md + baseline.json): code 2 or a report older
              than 2 days — FAIL; code 1 — WARN only when the whole reason is false positives on the negative
              questions and their set lies inside the recorded known defect, otherwise FAIL; a report whose code or
              time differs from baseline.json — FAIL (the measurement was cut short or the report was edited by hand)
  provenance  not implemented yet
  review      unreviewed edits of the memory core (review.unreviewed — the same as ``status --json``) — WARN,
              deleted core files included (WARN with the list)
  integrity   the integrity verifier of the guarded tree (``verify``): 0 — ok; 1 — WARN «waits for the manifest to be
              lifted after a review»; 2 — FAIL
  backup      last line of the backup log not older than 26 h: «ok:», or «mirror not mounted» with WARN
  negatives   two negative questions and a greeting through the working recall code: what surfaces in the top-5
              (record names, kinds and scores only); anything that surfaces is WARN — the floor let it through
  board       the task board (the embedded kanban): the base is in place — the path as kanban_home() of Hermes counts
              it (HERMES_KANBAN_HOME, else the root of the home — a profile shares the root's board; HERMES_KANBAN_DB,
              else <root>/kanban.db) — opens read-only with quick_check = ok and a tasks table, and enters the last
              state snapshot (state-snapshots/<latest>/<the same file name> — hermes backup --quick lists kanban.db
              among its state files); for reference — cards in total and by status. The same in --quick: reading only

The sections are numbered in this order; «review» and «integrity» are one item (8) by the design, shown here as two
layers 8 and 9 so that every number names exactly one section.

The services, integrity and backup layers check optional companion scripts that are not part of this repository (JOBS_SCRIPT,
INTEGRITY_SCRIPT, the backup log): when a script is absent, the layer reports it — as «not checked» with an explicit
--home, as a FAIL in a default run. A stack without them runs the doctor with ``--layers`` without these three.

Usage: doctor.py [--quick] [--layers db,vectors,…] [--home <dir>] [--json]
Exit code: 0 — green (warnings allowed); 1 — there is a FAIL; 2 — the doctor itself could not run (no environment).
Report: <home>/logs/doctor/<time>.md (mode 0600, last 30 kept); journal <home>/logs/doctor.log, one line per run:
  <time> code=<N> fail=<layer:check;…> warn=<…>
The report carries no text of facts or transcripts beyond record names.
Order of the final stage: report → journal. The journal line carries the code the report was written with. When the
report or the journal cannot be written, the doctor could not pass: code 2 and the reason on stderr without a
traceback, and the report on disk (if it was written) is rendered again with that code and the reason — a report
never claims a code other than the one the process exits with.

Reads only, with one exception that the eval makes as well: in the full mode a stale graph is rebuilt. In --quick the
graph is not opened at all. The provider is raised to be asked for its numbers. The negative probes of the full mode
go through the working recall, the cloud services included when the cloud is allowed (the setting ``cloud`` of LIM_GRAPH_SETTINGS, or
LIM_GRAPH_CLOUD=1) and their key is in the environment. A backup script, an integrity snapshot
and the gateway are never run.
Environment for tests: --home, LIM_QMD_CLI (qmd command), LIM_DOCTOR_EVAL_DIR, LIM_DOCTOR_RERANK_URL,
LIM_DOCTOR_EMBED_URL, LIM_GRAPH_SETTINGS (a JSON file of plugin settings: core.env_settings), HERMES_AGENT_DIR (repo with plugins/memory), LIM_MEMORY_PROVIDER, HERMES_KANBAN_HOME (board
root), HERMES_KANBAN_DB (path to the board base). Standard library only.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import sqlite3
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.dont_write_bytecode = True           # the doctor leaves no bytecode in the guarded tree
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from limgraph import core, relevance, review  # noqa: E402
from limgraph.secrets import api_key, cloud_allowed, qmd_env  # noqa: E402

LAYERS = ("db", "vectors", "services", "search", "graph", "recall", "provenance", "review", "integrity", "backup",
          "negatives", "board")
NUMBER = {"db": 1, "vectors": 2, "services": 3, "search": 4, "graph": 5, "recall": 6, "provenance": 7, "review": 8,
          "integrity": 9, "backup": 10, "negatives": 11, "board": 12}   # by the design review and integrity are one item (8)
TITLE = {"db": "Databases", "vectors": "Vectors", "services": "Services", "search": "Document search",
         "graph": "Association graph", "recall": "Recall measurement", "provenance": "Provenance",
         "review": "Review of core edits", "integrity": "Integrity", "backup": "Backup",
         "negatives": "Negative probes", "board": "Task board"}
KANBAN = "kanban.db"              # the board base at the root of the home; HERMES_KANBAN_DB names another path
BOARD_STATUSES = ("triage", "todo", "scheduled", "ready", "running", "blocked", "review", "done", "archived")
OK, WARN, FAIL, SKIP, INFO = "ok", "warn", "fail", "skip", "info"
RANK = {OK: 0, INFO: 0, SKIP: 0, WARN: 1, FAIL: 2}
MEANING = {0: "green", 1: "there is a FAIL", 2: "the doctor itself could not pass"}
BADGE = {FAIL: "**FAIL**", WARN: "**warning**", OK: "ok", SKIP: "not checked", INFO: "reference"}
LIVE, NOT = "checked with a live tool", "not checked"
EVAL_MAX_AGE = 48                 # hours: an eval report older than 2 days is a FAIL
BACKUP_MAX_AGE = 26              # hours
REPORT_KEEP = 30
MARK = "LIM_DOCTOR_STATS "
K = 5
DBS = (("state.db", "state.db", "session transcripts"),
       ("memory_store.db", "memory_store.db", "facts"),
       ("lim-graph/graph.db", "graph.db", "the association graph"),
       ("lim-graph/memory.db", "memory.db", "evidence, digests and the forgotten store"))
REQUIRED_DB = ("state.db", "memory_store.db")
JOBS_SCRIPT = "scripts/jobs-status"                               # the jobs status script of the companion stack
INTEGRITY_SCRIPT = "plugins/integrity-guard/integrity.py"         # the integrity verifier of the guarded tree
BACKUP_LOG = "logs/backup.log"
BACKUP_OK_MARK = "ok:"                                            # the line of a successful run of the backup script
BACKUP_SKIP_MARK = "mirror not mounted"                           # the line the backup script writes when it skipped the mirror
SNAPSHOTS_DIR = "state-snapshots"
FALLBACK_PROBES = (("probe-1", "what is my locker number?", "", "not in memory"),
                   ("probe-2", "what is the population of Iceland?", "", "not from memory"),
                   ("probe-3", "hello", "", "greeting"))
_RE_RUN = re.compile(r"Run:\s*(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\.?\s*Exit code:\s*\*\*(\d)")
_RE_REGRESS = re.compile(r"^-\s*REGRESSION:\s*(.+)$", re.M)
_RE_BROKEN = re.compile(r"^-\s*BROKEN MEASUREMENT:\s*(.+)$", re.M)
_RE_STAMPED = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2})\s+(.+)$")
_RE_SNAPSHOT = re.compile(r"^\d{8}-\d{6}$")
_RE_REPORT = re.compile(r"^\d{8}-\d{6}(-\d+)?\.md$")


class Env(Exception):
    """The doctor itself cannot run: there is no environment to check in (exit code 2)."""


def chk(name: str, status: str, text: str, how: str) -> dict:
    return {"name": name, "status": status, "text": text, "how": how}


def live(what: str) -> str:
    return f"{LIVE}: {what}"


def unverified(why: str) -> str:
    return f"{NOT}: {why}"


def run(cmd: list, timeout: float, env: dict | None = None) -> tuple:
    """(return code, stdout, stderr); the code is None when the command did not start or did not finish in time."""
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, errors="replace", env=env)
    except (OSError, subprocess.SubprocessError) as e:
        return None, "", f"{type(e).__name__}: {e}"
    return p.returncode, p.stdout, p.stderr


def http(url: str, body: bytes | None = None, timeout: float = 6.0) -> tuple:
    """(HTTP status, body); the status is None when the endpoint did not answer."""
    headers = {"Content-Type": "application/json"} if body is not None else {}
    try:
        with urllib.request.urlopen(urllib.request.Request(url, data=body, headers=headers), timeout=timeout) as r:
            return r.status, r.read(1 << 16).decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, ""
    except (urllib.error.URLError, OSError, ValueError) as e:
        return None, f"{type(e).__name__}: {e}"


def ro(path: Path) -> sqlite3.Connection:
    """A database opened read-only; raises sqlite3.Error when it is not a readable database."""
    c = sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro", uri=True, timeout=5)
    c.execute("pragma query_only=1")
    return c


def eval_dir() -> Path:
    return Path(os.environ.get("LIM_DOCTOR_EVAL_DIR") or HERE.parent / "eval")


def tsv_rows(path: Path) -> list:
    """(id, question, third column, comment) of an eval TSV; comments and empty lines are skipped."""
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return []
    rows = []
    for line in text.splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        p = line.split("\t")
        if len(p) >= 2 and p[0].strip() and p[1].strip():
            rows.append((p[0].strip(), p[1].strip(), p[2] if len(p) > 2 else "", p[3] if len(p) > 3 else ""))
    return rows


def control_note() -> str | None:
    """The first note the eval expects to exist (questions.tsv, ``note:<stem>``): the control search looks for it."""
    for _rid, _q, third, _comment in tsv_rows(eval_dir() / "questions.tsv"):
        for e in third.split(";"):
            e = e.strip()
            if e.startswith("note:") and len(e) > 5:
                return e[5:]
    return None


def pick_probes() -> list:
    """Two negative questions and a greeting from eval/negatives.tsv; the built-in three when it is not there."""
    rows = tsv_rows(eval_dir() / "negatives.tsv")

    def greeting(r) -> bool:
        return "greeting" in r[3].lower() or "farewell" in r[3].lower() or "hello" in r[3].lower()

    hello = next((r for r in rows if greeting(r)), None)
    got = [r for r in rows if not greeting(r)][:2] + ([hello] if hello else [])
    return got if got else list(FALLBACK_PROBES)


class Ctx:
    def __init__(self, home: Path, quick: bool, explicit: bool):
        self.home = home
        self.quick = quick
        self.explicit = explicit
        self.cli = shlex.split(os.environ.get("LIM_QMD_CLI") or "qmd")
        try:
            self.settings = core.env_settings()
        except (OSError, ValueError) as e:
            raise Env(f"the settings of LIM_GRAPH_SETTINGS cannot be read: {e}") from None
        if explicit:                         # another home: its own stores, not the paths of the settings
            self.settings = {k: v for k, v in self.settings.items() if k not in ("graph_db", "facts_db", "state_db")}
        s = {**core.DEFAULTS, **self.settings}
        self.cloud = cloud_allowed(self.settings.get("cloud"))
        self.key_name = str(s["api_key_env"] or "")
        self.embed_url = os.environ.get("LIM_DOCTOR_EMBED_URL") or s["embedding_url"] or s["fallback_embedding_url"]
        self.embed_model = s["embedding_model"] or s["fallback_embedding_model"] or "default"
        self.note_collection = str(s["note_collection"])
        self.rerank_url = os.environ.get("LIM_DOCTOR_RERANK_URL") or ""
        self.rerank = relevance.load_config(home / "lim-graph" / "relevance.json")

    def require_home(self) -> None:
        if not self.home.is_dir():
            raise Env(f"home not found: {self.home}")
        if not any((self.home / rel).is_file() for rel in REQUIRED_DB):
            raise Env(f"no environment: the home {self.home} has neither memory_store.db nor state.db")


# ---------- 1. databases ----------
def quick_check(path: Path) -> str | None:
    """The text of pragma quick_check ('ok' or an error line); None when the file is not a readable database."""
    try:
        c = ro(path)
    except sqlite3.Error:
        return None
    try:
        row = c.execute("pragma quick_check").fetchone()
        return str(row[0]) if row else ""
    except sqlite3.Error:
        return None
    finally:
        c.close()


def facts_checks(path: Path) -> list:
    """Every fact of the store has exactly one current version; nothing forgotten is left in the store."""
    how = live("reading memory_store.db in mode=ro")
    try:
        c = ro(path)
        names = {r[0] for r in c.execute("select name from sqlite_master where type='table'")}
    except sqlite3.Error as e:
        return [chk("schema", FAIL, f"the fact store cannot be read: {e}", unverified("the base did not open"))]
    try:
        for t in ("facts", "fact_versions"):
            if t not in names:
                return [chk("schema", FAIL, f"the fact store has no table {t}", how)]
        total = c.execute("select count(*) from facts").fetchone()[0]
        current = c.execute("select count(*) from fact_versions where status='current'").fetchone()[0]
        no_current = c.execute("select count(*) from facts f where not exists "
                               "(select 1 from fact_versions v where v.fact_id = f.fact_id and v.status = 'current')"
                               ).fetchone()[0]
        sample = [str(r[0]) for r in c.execute(
            "select f.fact_id from facts f where not exists "
            "(select 1 from fact_versions v where v.fact_id = f.fact_id and v.status = 'current') "
            "order by f.fact_id limit 6")]
        ghosts = c.execute("select count(*) from fact_versions v where v.status = 'current' "
                           "and not exists (select 1 from facts f where f.fact_id = v.fact_id)").fetchone()[0]
        doubles = c.execute("select count(*) from (select fact_id from fact_versions where status = 'current' "
                            "group by fact_id having count(*) > 1)").fetchone()[0]
        left = 0
        if "forgotten" in names:
            left = c.execute("select count(*) from forgotten g where exists "
                             "(select 1 from facts f where f.fact_id = g.fact_id)").fetchone()[0]
    finally:
        c.close()
    out = [chk("no_current_version", FAIL if no_current else OK,
               (f"facts without a current version: {no_current} of {total} (fact:{', fact:'.join(sample)}) — "
                f"the recall will not see them") if no_current else
               f"facts {total}, without a current version 0 (current versions {current})", how)]
    if ghosts:
        out.append(chk("ghost_current", FAIL, f"current versions without a fact: {ghosts}", how))
    if doubles:
        out.append(chk("double_current", FAIL, f"facts with several current versions: {doubles}", how))
    if left:
        out.append(chk("forgotten_left", FAIL, f"forgotten facts left in the store: {left} — erasing is not finished", how))
    return out


def layer_db(ctx: Ctx, _svc, _now: float) -> list:
    out = []
    for rel, name, what in DBS:
        p = ctx.home / rel
        if not p.is_file():
            if rel in REQUIRED_DB:
                out.append(chk(f"{name}.quick_check", FAIL, f"no base file ({what})", unverified("the file is absent")))
            elif name == "graph.db":
                out.append(chk(f"{name}.quick_check", INFO, "no graph.db — the graph layer will build it", unverified("no file yet")))
            else:
                out.append(chk(f"{name}.quick_check", INFO, f"no memory.db ({what}) — appears with the evidence store",
                               unverified("no base yet")))
            continue
        res = quick_check(p)
        if res is None:
            out.append(chk(f"{name}.quick_check", FAIL, f"does not open or does not read as an SQLite base ({what}) — the file is broken",
                           live("reading mode=ro")))
        elif res != "ok":
            out.append(chk(f"{name}.quick_check", FAIL, f"quick_check: {res[:160]} ({what})", live("reading mode=ro")))
        else:
            out.append(chk(f"{name}.quick_check", OK, f"quick_check — ok ({what})", live("reading mode=ro")))
    if (ctx.home / "memory_store.db").is_file():
        out += facts_checks(ctx.home / "memory_store.db")
    return out


# ---------- 2. vectors: the provider in its own process ----------
def _find_repo(home: Path) -> Path | None:
    cands = []
    env = os.environ.get("HERMES_AGENT_DIR")
    if env:
        cands.append(Path(env))
    cands.append(home / "hermes-agent")
    exe = shutil.which("hermes")
    if exe:
        cands.extend(Path(exe).resolve().parents)
    for c in cands:
        if (c / "plugins" / "memory" / "__init__.py").is_file():
            return c
    return None


def _active_provider() -> str:
    try:
        from hermes_cli.config import cfg_get, load_config  # type: ignore

        return cfg_get(load_config(), "memory", "provider", default=None) or ""
    except Exception:  # noqa: BLE001 — older cores name it differently; ask the CLI
        p = subprocess.run(["hermes", "config", "get", "memory.provider"], capture_output=True, text=True, timeout=30)
        return p.stdout.strip().splitlines()[-1] if p.returncode == 0 and p.stdout.strip() else ""


def provider_stats_child(home: Path) -> dict:
    """Runs in the child process: the working provider is loaded and asked, as the fact import does.
    Only numbers are returned — no config values and no text of facts."""
    try:
        repo = _find_repo(home)
        if repo is None:
            return {"ok": False, "env": True, "error": "the hermes-agent repository is not found (HERMES_AGENT_DIR, <home>/hermes-agent, hermes in PATH)"}
        sys.path.insert(0, str(repo))
        os.environ["HERMES_HOME"] = str(home)
        from plugins.memory import load_memory_provider  # noqa: PLC0415

        name = os.environ.get("LIM_MEMORY_PROVIDER") or _active_provider()
        if not name:
            return {"ok": False, "env": True, "error": "memory.provider is not in the config"}
        p = load_memory_provider(name, register_skills=False)
        if p is None:
            return {"ok": False, "env": False, "error": f"the provider {name} did not load"}
        p.initialize(session_id=f"lim-doctor-{time.strftime('%Y%m%d-%H%M%S')}")
        try:
            st = json.loads(p.handle_tool_call("fact_store", {"action": "stats"}))
        finally:
            p.shutdown()
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "env": False, "error": f"{type(e).__name__}: {e}"[:300]}
    if not isinstance(st, dict):
        return {"ok": False, "env": False, "error": f"fact_store stats returned not an object: {type(st).__name__}"}
    sbm = st.get("search_by_meaning")
    off = not isinstance(sbm, dict)
    return {"ok": True, "provider": name, "facts": st.get("facts"),
            "facts_with_vector": None if off else sbm.get("facts_with_vector"),
            "status": str(sbm) if off else str(sbm.get("status")), "waiting": 0 if off else sbm.get("waiting"),
            "model": None if off else sbm.get("model")}


def provider_stats(home: Path) -> dict:
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    rc, out, err = run([sys.executable, str(Path(__file__).resolve()), "--_provider-stats", "--home", str(home)],
                       300, env=env)
    line = next((x for x in reversed(out.splitlines()) if x.startswith(MARK)), None)
    if line is None:
        raise Env("the provider did not answer from its own process: " + ((err or "").strip() or f"code {rc}")[:200])
    try:
        return json.loads(line[len(MARK):])
    except ValueError:
        raise Env("the answer of the provider cannot be read") from None


def layer_vectors(ctx: Ctx, _svc, _now: float) -> list:
    if ctx.quick:
        return [chk("provider", SKIP, "the provider was not raised (--quick) — the state of the vectors is not checked",
                    unverified("--quick"))]
    res = provider_stats(ctx.home)
    if not res.get("ok"):
        if res.get("env"):
            raise Env(f"the vectors cannot be checked: {res.get('error')}")
        return [chk("provider", FAIL, f"the provider did not rise in its own process: {res.get('error')}", unverified("the provider fell"))]
    how = live("the provider in its own process, fact_store stats")
    status = str(res.get("status") or "")
    if "numpy" in status:
        raise Env("the interpreter of the doctor has no numpy — run the doctor with the interpreter of the Hermes environment, as eval.sh does "
                  f"(the provider answered: {status[:120]})")
    out = []
    if status == "ready":
        out.append(chk("status", OK, f"search_by_meaning.status = ready (provider {res.get('provider')}, model "
                                     f"{res.get('model')}; facts {res.get('facts')}, with a vector {res.get('facts_with_vector')})", how))
    else:
        out.append(chk("status", FAIL, f"search_by_meaning.status = {status or 'not in the answer'} — the meaning search is not ready", how))
    waiting = res.get("waiting")
    waiting = int(waiting) if isinstance(waiting, (int, float)) else 0
    out.append(chk("waiting", WARN if waiting else OK,
                   f"facts waiting for a vector: {waiting}" if waiting else "waiting = 0 — the vector queue is empty", how))
    out.append(chk("gateway", SKIP, "the state of the provider of the gateway is not visible from a foreign process: the gateway may run on the old "
                                    "environment and show ready while the session runs on the previous one; a live tool of the session checks it (fact_store stats)",
                   unverified("only the session sees it")))
    return out


# ---------- 3. services ----------
def no_cloud(ctx: Ctx, name: str) -> str:
    """Why the cloud does not answer for a service that is not configured."""
    return f"; the cloud is on, but there is no key {name or '(api_key_env is empty)'}" if ctx.cloud else "; the cloud is off (the setting «cloud»)"


def rerank_check(ctx: Ctx) -> dict:
    """The reranker: an address for the check (LIM_DOCTOR_RERANK_URL) or the local endpoint of relevance.json is asked; the
    cloud one is named and not asked — a check is not worth a paid call."""
    if ctx.rerank_url:
        code, body = http(ctx.rerank_url, timeout=6)
        return chk("rerank", OK if code == 200 else FAIL,
                   "the reranker answers on /health" if code == 200 else f"the reranker does not answer ({ctx.rerank_url}): {code or body}",
                   live("GET " + ctx.rerank_url) if code is not None else unverified("the endpoint did not answer"))
    cfg = ctx.rerank
    if not cfg["enabled"]:
        return chk("rerank", WARN, "the relevance floor is off (relevance.json: enabled=false) — the output is not filtered", live("reading relevance.json"))
    local = cfg["rerank"]["fallback_endpoint"] or cfg["endpoint"]
    cloud = bool(cfg["rerank"]["model"]) and bool(api_key(cfg["rerank"]["api_key_env"], ctx.cloud).strip())
    if local and not ctx.quick:
        try:
            relevance.Reranker(local).score("connection check", ["connection check"])
        except relevance.RerankUnavailable as e:
            return chk("rerank", WARN if cloud else FAIL, f"the local reranker does not answer ({local}): {e}"
                       + (" — the cloud one is configured, a failure of the cloud would leave the output unfiltered" if cloud else ""),
                       live("POST " + local))
        return chk("rerank", OK, f"the local reranker answers ({local})", live("POST " + local))
    if local or cloud:
        what = f"the cloud reranker {cfg['rerank']['model']} is configured" if cloud else f"the local reranker {local} is configured"
        return chk("rerank", SKIP, what + " — it was not asked from here", unverified("--quick" if local else "a paid call"))
    return chk("rerank", WARN, "no reranker is configured: the recall output is not filtered and says so" + no_cloud(ctx, cfg["rerank"]["api_key_env"]),
               live("reading relevance.json and the environment"))


def embeddings_check(ctx: Ctx) -> dict:
    """The embeddings: a local endpoint that is configured is asked for one vector; the cloud pair is named and not asked."""
    if ctx.quick:
        return chk("embeddings", SKIP, "the embeddings were not asked (--quick)", unverified("--quick"))
    if not ctx.embed_url:
        if api_key(ctx.key_name, ctx.cloud).strip():
            return chk("embeddings", SKIP, "the cloud embeddings are configured — they were not asked from here", unverified("a paid call"))
        return chk("embeddings", WARN, "no embedder is configured: the facts are searched by words alone and the answer says so" + no_cloud(ctx, ctx.key_name),
                   live("reading the settings and the environment"))
    payload = json.dumps({"model": ctx.embed_model, "input": ["connection check"]}).encode()
    code, body = http(ctx.embed_url, payload, timeout=60)
    dim = 0
    if code == 200:
        try:
            data = json.loads(body).get("data")
            dim = len(data[0].get("embedding") or []) if isinstance(data, list) and data and isinstance(data[0], dict) else 0
        except (ValueError, AttributeError, KeyError, TypeError):
            dim = 0
    return chk("embeddings", OK if dim else FAIL,
               f"the embeddings are computed (model {ctx.embed_model}, vector length {dim})" if dim else
               f"the embeddings endpoint does not answer or returned no vector ({ctx.embed_url}): {code or body}",
               live("POST " + ctx.embed_url) if code is not None else unverified("the endpoint did not answer"))


def layer_services(ctx: Ctx, _svc, _now: float) -> list:
    out = []
    jobs = ctx.home / JOBS_SCRIPT
    if not jobs.is_file():
        out.append(chk("jobs", SKIP if ctx.explicit else FAIL, f"no {JOBS_SCRIPT} — the background jobs are not checked",
                       unverified("the script is not in the home")))
    else:
        cmd = [str(jobs), "status"] if os.access(jobs, os.X_OK) else ["bash", str(jobs), "status"]
        rc, so, se = run(cmd, 30)
        lines = [x.strip() for x in so.splitlines() if x.strip()]
        if rc != 0 or not lines:
            out.append(chk("jobs", FAIL, "the jobs status script failed: " + ((se or so).strip() or f"code {rc}")[:160],
                           live("jobs status")))
        else:
            stopped = [x.split(":")[0].strip() for x in lines if x.endswith("stopped")]
            paused = [x for x in lines if x.startswith("pause") and "no pause" not in x]
            out.append(chk("jobs-stopped" if stopped else "jobs-running", WARN if stopped else OK,
                           ("the background jobs are stopped: " if stopped else "the background jobs: ") + "; ".join(lines),
                           live("jobs status")))
            if paused:
                out.append(chk("jobs-paused", WARN, "the jobs are on pause — " + paused[0], live("jobs status")))
    out.append(rerank_check(ctx))
    out.append(embeddings_check(ctx))
    out.append(chk("gateway-age", SKIP, "the age of the gateway against the current environment is not checked from a foreign process",
                   unverified("the start time of the gateway process is not visible here")))
    return out


# ---------- 4. search ----------
def qmd_hits(cli: list, expr: str, collection: str, n: int, cloud: bool = False) -> list:
    rc, out, err = run(list(cli) + ["search", expr, "-c", collection, "-n", str(n), "--format", "json"], 30, qmd_env(cloud=cloud))
    if rc != 0:
        raise RuntimeError(f"qmd search failed: {(err or out).strip()[:160] or rc}")
    try:
        data = json.loads(out or "[]")
    except ValueError:
        raise RuntimeError(f"qmd did not return JSON: {out.strip()[:160]}") from None
    if not isinstance(data, list):
        raise RuntimeError("qmd did not return a list of hits")
    return [str(h.get("file", "")).replace("qmd://", "") for h in data if isinstance(h, dict)]


def search_note(cli: list, stem: str, coll: str, cloud: bool = False) -> bool:
    """One word of the note name at a time (qmd takes no OR): the note must come back among the hits."""
    target = f"{coll}/{stem}.md"
    for tok in core.query_tokens(stem.replace("-", " "))[:5]:
        if target in qmd_hits(cli, core._fts_term(tok), coll, 5, cloud):
            return True
    return False


def layer_search(ctx: Ctx, _svc, _now: float) -> list:
    out = []
    rc, so, se = run(list(ctx.cli) + ["status"], 60, qmd_env(cloud=ctx.cloud))
    if rc != 0 or not so.strip():
        out.append(chk("qmd_status", FAIL, "qmd status failed (" + " ".join(ctx.cli) + "): " +
                       ((se or so).strip() or f"code {rc}")[:160], live("qmd status")))
    else:
        total = re.search(r"Total:\s+(\d+)\s+files indexed", so)
        vec = re.search(r"Vectors:\s+(\d+)\s+embedded", so)
        if total and int(total.group(1)) == 0:
            out.append(chk("index_empty", FAIL, "the qmd index is empty: 0 files", live("qmd status")))
        else:
            out.append(chk("qmd_status", OK, "qmd status answers" +
                           (f": files {total.group(1)}, with vectors {vec.group(1) if vec else '?'}" if total else ""),
                           live("qmd status")))
    if ctx.quick:
        out.append(chk("control_search", SKIP, "the control search for a note was not run (--quick)", unverified("--quick")))
    else:
        stem = control_note()
        if not stem:
            out.append(chk("control_search", SKIP, "no control note: questions.tsv has no note: expectations",
                           unverified("no reference")))
        else:
            coll = ctx.note_collection
            try:
                found = search_note(ctx.cli, stem, coll, ctx.cloud)
                why = ""
            except RuntimeError as e:
                found, why = False, f": {e}"
            out.append(chk("control_search", OK if found else FAIL,
                           f"the control note is found by the qmd search: {coll}/{stem}.md" if found else
                           f"the control note is not found by the qmd search: {coll}/{stem}.md{why} — the index lost the notes or the search is silent",
                           live(f"qmd search in the collection {coll}")))
    out.append(chk("session_search", SKIP, "the live search over the session history (session_search) is not checked from a foreign process",
                   unverified("a live tool of the session")))
    return out


# ---------- 5. graph ----------
def make_service(ctx: Ctx) -> "core.Service":
    """The working code in this process, on the databases of this home; qmd stays the one the eval uses. Only the
    full mode raises it: core.Service() opens graph.db for writing (schema, file creation when it is absent)."""
    paths = dict(core.default_paths())
    paths.update({"hermes_home": ctx.home, "graph_db": ctx.home / "lim-graph" / "graph.db",
                  "facts_db": ctx.home / "memory_store.db", "state_db": ctx.home / "state.db"})
    settings = {**ctx.settings, "auto_rebuild": False}
    if os.environ.get("LIM_DOCTOR_EMBED_URL"):
        settings.update(embedding_url=ctx.embed_url, embedding_model=ctx.embed_model)
    if len(ctx.cli) == 1:
        settings["qmd_cli"] = ctx.cli[0]
    return core.Service(settings=settings, paths=paths)


def layer_graph(ctx: Ctx, svc, _now: float) -> list:
    """Full mode only: in --quick run_doctor does not raise the Service and marks the whole layer «not checked»."""
    out = []
    t0 = time.time()
    svc.ensure_fresh()                   # auto_rebuild is off: a stale or empty graph is rebuilt synchronously, as assoc_rebuild does
    st = svc.stats()
    out.append(chk("rebuild", OK, f"the graph is fresh or rebuilt ({time.time() - t0:.1f} s; built {st.get('built_at')}, "
                                  f"{st.get('build_seconds')} s)", live("core.Service(): a rebuild from facts, documents and transcripts")))
    kinds = st.get("in_memory") or {}
    if not any(kinds.values()):
        out.append(chk("empty", FAIL, "the graph is empty after the build: the sources are not read (memory_store.db, the qmd index, state.db)",
                       live("core.Service()")))
    stale = bool(st.get("stale"))
    out.append(chk("stale", WARN if stale else OK,
                   "the graph is stale: the sources changed during the check — assoc_recall will rebuild it on the fly" if stale
                   else "stale: false", live("core.Service().stats()")))
    dangling = int(st.get("dangling_links") or 0)
    out.append(chk("dangling_links", WARN if dangling else OK,
                   f"dangling explicit links: {dangling} — they lead to nodes that are not in the graph; remove them with assoc_unlink or wait for the record"
                   if dangling else "dangling_links: 0", live("core.Service().stats()")))
    return out


# ---------- 6. recall: the last measurement ----------
def recall_checks(text: str, base, now: float) -> list:
    how = live("reading the report and the reference of the last measurement; the measurement itself is not repeated here")
    out = []
    m = _RE_RUN.search(text)
    if not m:
        return [chk("report", FAIL, "eval-report.md has no run line — the recall is not checked (no measurement — no green)",
                    unverified("the report of the measurement cannot be read"))]
    at, code = m.group(1), int(m.group(2))
    hours = (now - time.mktime(time.strptime(at, "%Y-%m-%d %H:%M:%S"))) / 3600
    if hours > EVAL_MAX_AGE:
        out.append(chk("freshness", FAIL, f"the measurement report is older than 2 days ({hours:.0f} h; the last run {at}) — the recall has not been checked for long", how))
    elif hours < -1:
        out.append(chk("freshness", FAIL, f"the date of the report is in the future ({at}) — check the clock", how))
    else:
        out.append(chk("freshness", OK, f"the last run {at}, {hours:.0f} h ago (the norm — not older than 2 days)", how))
    regress = _RE_REGRESS.findall(text)
    broken = _RE_BROKEN.findall(text)
    if code == 0 and not broken:
        out.append(chk("exit_code", OK, "the exit code of the measurement is 0 — passed", how))
    elif code == 2 or broken:
        out.append(chk("exit_code", FAIL, "the last measurement is broken (code 2): the recall is not checked" +
                       (" — " + "; ".join(broken)[:200] if broken else ""), how))
    elif code == 1:
        false_ids, other = [], []
        for r in regress:
            if r.startswith("false positives:"):
                false_ids += re.findall(r"(\S+?)\s*\(", r.split(":", 1)[1])
            else:
                other.append(r)
        if other or not regress:
            out.append(chk("regression", FAIL, "the measurement gave code 1 not only because of false positives: " +
                           ("; ".join(other)[:300] if other else "the report has no list of regressions"), how))
        else:
            known = base.get("false_positives") if isinstance(base, dict) else None
            shown = ", ".join(sorted(set(false_ids)))
            if not isinstance(known, list):
                out.append(chk("false_positives", FAIL, f"measurement code 1: false positives ({shown}) — baseline.json has no reference, "
                                                        "the defect cannot be confirmed as known", how))
            else:
                new = sorted(set(false_ids) - {str(x) for x in known})
                if new:
                    out.append(chk("false_positives", FAIL, f"false positives outside the reference: {', '.join(new)} "
                                                            f"(false in total {len(set(false_ids))})", how))
                else:
                    out.append(chk("false_positives", WARN, f"measurement code 1 only because of false positives on the negative questions: "
                                                            f"{shown} — all of them are in the reference ({len(known)} recorded); "
                                                            "calibrate the floor on your own data", how))
    else:
        out.append(chk("exit_code", FAIL, f"unknown measurement code {code}", how))
    if not isinstance(base, dict):
        out.append(chk("baseline", WARN, "baseline.json cannot be read or is not a JSON object — the report and the reference are not compared",
                       unverified("the reference cannot be read")))
    else:
        last = base.get("last")
        if isinstance(last, dict) and (str(last.get("code")) != str(code) or last.get("at") != at):
            out.append(chk("baseline", FAIL, f"the report and the reference differ (in the report: {at}, code {code}; in the reference: "
                                             f"{last.get('at')}, code {last.get('code')}) — the measurement was cut short or the report was edited; "
                                             "repeat eval.sh", how))
    return out


def load_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def layer_recall(ctx: Ctx, _svc, now: float) -> list:
    d = eval_dir()
    try:
        text = (d / "eval-report.md").read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        text = ""
    return recall_checks(text, load_json(d / "baseline.json"), now)


# ---------- 7. provenance ----------
def layer_provenance(ctx: Ctx, _svc, _now: float) -> list:
    return [chk("not_implemented", SKIP, "not implemented: the check of quotations, the verified share and the candidates older than TTL "
                                         "will appear in this layer — the provenance is not checked yet", unverified("the layer is not implemented"))]


# ---------- 8–9. review and integrity ----------
def layer_review(ctx: Ctx, _svc, _now: float) -> list:
    how = live("the review gate status: the hashes of the core files against the registry")
    out = [chk("full_check", SKIP, "the full check of the layer (closing the differences of integrity by a review) is not implemented — "
                                   "below are the unreviewed edits", unverified("not implemented"))]
    try:
        st = review.unreviewed(ctx.home)
    except review.ReviewError as e:
        return out + [chk("registry", FAIL, str(e), unverified("the registry cannot be read"))]
    deleted = st.get("deleted") or []
    if deleted:                         # before the «core» line: the last file of the core may be the one deleted
        more = deleted[6:]
        out.append(chk("deleted", WARN, f"core files disappeared from the disk outside the begin → diff flow: {', '.join(deleted[:6])}" +
                                        (f" and {len(more)} more" if more else "") +
                                        " — the gate does not accept such a deletion; restore the file or decide explicitly", how))
    if not st["total"]:
        out.append(chk("core", SKIP, "this home has no files of the memory core — nothing to review", unverified("no core in the home")))
        return out
    if st["changed"]:
        more = st["changed"][6:]
        out.append(chk("changed", WARN, f"changed after the review record: {', '.join(st['changed'][:6])}" +
                                        (f" and {len(more)} more" if more else "") + " — an edit is accepted only by hash (done --expect)", how))
    if st["untracked"]:
        more = st["untracked"][6:]
        out.append(chk("untracked", WARN, f"without a review record {len(st['untracked'])} of {st['total']} core files: "
                                          f"{', '.join(st['untracked'][:6])}" + (f" and {len(more)} more" if more else "") +
                                          ". The initial state is accepted by the review gate adopt; edits after begin — diff and done", how))
    data = st.get("data_changed") or []
    if data:
        out.append(chk("eval_baseline", WARN, "the measurement reference changed after the review record: " + ", ".join(data) +
                                        " — data, not code: judged by the code that writes it (eval.py)", how))
    if not st["changed"] and not st["untracked"] and not deleted:
        out.append(chk("status", OK, f"the core code matches the records of the reviewer: {st['total']} files" +
                                     ("; only the measurement reference changed" if data else ""), how))
    return out


def layer_integrity(ctx: Ctx, _svc, _now: float) -> list:
    script = ctx.home / INTEGRITY_SCRIPT
    if not script.is_file():
        return [chk("verify", SKIP if ctx.explicit else FAIL, f"no {INTEGRITY_SCRIPT} — the integrity is not checked",
                    unverified("the script is not in the home"))]
    how = live("integrity verify")
    rc, out, err = run([sys.executable, str(script), "verify"], 180)
    if rc == 0:
        return [chk("verify", OK, "the guarded files match the integrity manifest", how)]
    if rc == 2:
        return [chk("manifest", FAIL, "there is no integrity manifest — the guarded files are not checked: " +
                                      (out or err).strip()[:160], how)]
    if rc != 1:
        return [chk("verify", FAIL, f"integrity verify did not run: {(err or out).strip()[:160] or rc}", how)]
    lines = [x for x in out.splitlines() if x.strip()]
    kinds: dict = {}
    covered = 0
    try:
        latest = {e["path"]: e for e in review.load_registry(ctx.home)}
    except review.ReviewError:
        latest = {}
    for line in lines:
        kind, _sep, path = line.partition("  ")
        kinds[kind.strip()] = kinds.get(kind.strip(), 0) + 1
        rel = os.path.relpath(path.strip(), str(ctx.home))
        p = ctx.home / rel
        if rel in latest and not rel.startswith("..") and p.is_file() and latest[rel].get("sha256") == review.sha256_file(p):
            covered += 1
    tally = ", ".join(f"{k} {v}" for k, v in sorted(kinds.items()))
    return [chk("differences", WARN, f"waits for the manifest to be lifted after a review: differences {len(lines)} ({tally}); "
                                     f"closed by a review by hash — {covered}. Do not rewrite the manifest: it is lifted after a review", how)]


# ---------- 10. backup ----------
def layer_backup(ctx: Ctx, _svc, now: float) -> list:
    out = []
    how = live("reading the backup journal; the backup itself is not started — the script is closed")
    log = ctx.home / BACKUP_LOG
    try:
        lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        lines = []
    last = next((m for line in reversed(lines) if (m := _RE_STAMPED.match(line))), None)
    if last is None:
        out.append(chk("log", FAIL, f"{BACKUP_LOG} has no backup lines — the freshness of the copies cannot be checked", unverified("no journal")))
    else:
        stamp, text = last.group(1), last.group(2).strip()
        hours = (now - time.mktime(time.strptime(stamp, "%Y-%m-%d %H:%M"))) / 3600
        fresh = -1 <= hours <= BACKUP_MAX_AGE
        if not fresh:
            out.append(chk("freshness", FAIL, f"the last backup {stamp} — older than 26 h ({hours:.0f} h): no copies for too long", how))
        if BACKUP_SKIP_MARK in text:
            out.append(chk("mirror", WARN, f"{BACKUP_SKIP_MARK} — skipped ({stamp}): the mirror is not updated, the local snapshots stay", how))
        elif BACKUP_OK_MARK in text[:60]:
            out.append(chk("last_run", OK if fresh else WARN, f"the last run {stamp}: {text[:120]}", how))
        else:
            out.append(chk("last_run", WARN, f"the last line looks neither like a success nor like a skip ({stamp}): {text[:120]}", how))
    snaps = ctx.home / SNAPSHOTS_DIR
    names = sorted(p.name for p in snaps.iterdir() if p.is_dir() and _RE_SNAPSHOT.match(p.name)) if snaps.is_dir() else []
    if not names:
        out.append(chk("local_snapshot", WARN, f"no local snapshots ({SNAPSHOTS_DIR})", live(f"reading the directory {SNAPSHOTS_DIR}")))
    else:
        hours = (now - time.mktime(time.strptime(names[-1], "%Y%m%d-%H%M%S"))) / 3600
        out.append(chk("local_snapshot", OK if -1 <= hours <= BACKUP_MAX_AGE else WARN,
                       f"the last local snapshot {names[-1]}, {hours:.0f} h ago" if -1 <= hours <= BACKUP_MAX_AGE else
                       f"no fresh local snapshot: the last {names[-1]} ({hours:.0f} h ago)", live(f"reading the directory {SNAPSHOTS_DIR}")))
    return out


# ---------- 11. negative probes ----------
def layer_negatives(ctx: Ctx, svc, _now: float) -> list:
    if ctx.quick:
        return [chk("probes", SKIP, "the negative probes were not run (--quick)", unverified("--quick"))]
    out = []
    for pid, q, _third, _comment in pick_probes():
        try:
            r = svc.recall(q, limit=K, depth=3)
        except Exception as e:  # noqa: BLE001 — the working code fell on the probe
            out.append(chk(pid, FAIL, f"the recall fell on the probe «{q}»: {type(e).__name__}: {e}", unverified("assoc_recall fell")))
            continue
        if not isinstance(r, dict) or r.get("error"):
            out.append(chk(pid, FAIL, f"assoc_recall returned an error on the probe «{q}»: "
                                     f"{r.get('error') if isinstance(r, dict) else repr(r)[:120]}", live("assoc_recall")))
            continue
        top = [(n, v) for v, n in (r.get("seeds") or [])[:K]] + \
              [(x.get("node"), x.get("score")) for x in (r.get("results") or [])[:K] if isinstance(x, dict)]
        seen, surfaced = set(), []
        for n, v in top:
            kind = (svc._nodes.get(n) or {}).get("kind") if n else None
            if n and n not in seen and kind in ("fact", "doc"):
                seen.add(n)
                surfaced.append(f"{'fact' if kind == 'fact' else 'note'} {n} ({v})")
        weak = "; ".join(n for n in (r.get("notes") or []) if "unavailable" in n)
        if surfaced:
            out.append(chk(pid, WARN, f"on the question «{q}» surfaced: " + "; ".join(surfaced) +
                                      (f" (some channels did not work: {weak})" if weak else "") +
                                      " — the floor let it through: calibrate it on your own data", live("assoc_recall, top-5")))
        elif weak:
            out.append(chk(pid, WARN, f"on the question «{q}» nothing surfaced, but the probe was not run by every channel: {weak}", live("assoc_recall, top-5")))
        else:
            out.append(chk(pid, OK, f"on the question «{q}» nothing surfaced", live("assoc_recall, top-5")))
    return out


# ---------- 12. board: the task board ----------
def board_path(ctx: Ctx) -> Path:
    """As kanban_home() of hermes_cli/kanban_db.py does: HERMES_KANBAN_HOME, else the root of the home — a profile's
    home <root>/profiles/<name> shares the board of <root> by design (the dispatcher and the workers must see one
    board); then HERMES_KANBAN_DB when set, else <root>/kanban.db."""
    override = os.environ.get("HERMES_KANBAN_HOME", "").strip()
    if override:
        root = Path(override).expanduser()
    else:
        root = ctx.home
        if root.parent.name == "profiles":
            root = root.parent.parent
    env = os.environ.get("HERMES_KANBAN_DB")
    return Path(env).expanduser() if env else root / KANBAN


def board_counts(c: sqlite3.Connection) -> tuple:
    """(total, {status: n}, outside the list): cards of the board by status, read-only."""
    rows = {str(s): int(n) for s, n in c.execute("select status, count(*) from tasks group by status")}
    by = {s: rows.get(s, 0) for s in BOARD_STATUSES}
    return sum(rows.values()), by, sum(rows.values()) - sum(by.values())


def layer_board(ctx: Ctx, _svc, _now: float) -> list:
    """The task board (the embedded kanban): the base is in place, opens read-only and enters the state snapshots;
    cards by status for reference. The same in --quick — no models, reading only."""
    p = board_path(ctx)
    via = next((k for k in ("HERMES_KANBAN_DB", "HERMES_KANBAN_HOME") if os.environ.get(k, "").strip()), "")
    where = str(p) + (f" ({via})" if via else "")
    if not p.is_file():
        return [chk("board_file", FAIL, f"the board base is not found at the path {where}", unverified("the file is absent"))]
    out = [chk("board_file", OK, f"the board base is in place: {where} ({p.stat().st_size} bytes)", live("file check"))]
    how = live(f"reading {p.name} in mode=ro")
    try:
        c = ro(p)
    except sqlite3.Error as e:
        return out + [chk("board_check", FAIL, f"the board base does not open: {e}", unverified("the base did not open"))]
    try:
        names = {r[0] for r in c.execute("select name from sqlite_master where type='table'")}
        row = c.execute("pragma quick_check").fetchone()
        qc = str(row[0]) if row else ""
        counts = board_counts(c) if qc == "ok" and "tasks" in names else None
    except sqlite3.Error as e:
        return out + [chk("board_check", FAIL, f"the board base does not open: {e}", how)]
    finally:
        c.close()
    if qc != "ok":
        return out + [chk("board_check", FAIL, f"the board base does not open: quick_check: {qc[:160] or 'no answer'}", how)]
    if "tasks" not in names:
        return out + [chk("board_check", FAIL, "the board base does not open: there is no tasks table in the base", how)]
    out.append(chk("board_check", OK, "the board base opens read-only, quick_check — ok, the tasks table is there", how))
    snaps = ctx.home / SNAPSHOTS_DIR
    dirs = sorted(q.name for q in snaps.iterdir() if q.is_dir() and _RE_SNAPSHOT.match(q.name)) if snaps.is_dir() else []
    how_snap = live(f"reading the directory {SNAPSHOTS_DIR}; the snapshot itself is not taken")
    if not dirs:
        out.append(chk("board_backup", SKIP, "not checked: there are no state snapshots — whether the board base enters the snapshot is not visible",
                       unverified("no state snapshots")))
    else:
        name = p.name                       # the snapshot carries the base under its own name, whatever it is
        copy = snaps / dirs[-1] / name
        if copy.is_file() and copy.stat().st_size > 0:
            out.append(chk("board_backup", OK, f"the board base enters the last state snapshot {dirs[-1]} "
                                               f"({name}, {copy.stat().st_size} bytes); the snapshots are collected by hermes backup --quick, "
                                               f"{KANBAN} — in its list of state files", how_snap))
        else:
            out.append(chk("board_backup", FAIL, f"the board base does not enter the state snapshot {dirs[-1]}: "
                                                 f"there is no {name} in {snaps / dirs[-1]}", how_snap))
    total, by, other = counts
    text = f"cards in total {total}: " + ", ".join(f"{s} {n}" for s, n in by.items())
    out.append(chk("cards", INFO, text + (f"; outside the status list {other}" if other else ""), how))
    return out


LAYER_FUNCS = {"db": layer_db, "vectors": layer_vectors, "services": layer_services, "search": layer_search,
               "graph": layer_graph, "recall": layer_recall, "provenance": layer_provenance, "review": layer_review,
               "integrity": layer_integrity, "backup": layer_backup, "negatives": layer_negatives, "board": layer_board}


# ---------- report, journal, exit code ----------
def verdict(checks: list) -> str:
    return max((c["status"] for c in checks), key=lambda s: RANK.get(s, 0)) if checks else SKIP


def layer_word(status: str, checks: list) -> str:
    word = {FAIL: "fail", WARN: "warnings"}.get(status, "ok")
    return word + (", some checks were not run" if any(c["status"] == SKIP for c in checks) and status != FAIL else "")


def render(home: Path, quick: bool, selected: list, results: dict, code: int, fatal: str | None, started: str) -> str:
    checks = [c for layer in selected for c in results.get(layer, [])]
    fails = [f"{layer}:{c['name']}" for layer in selected for c in results.get(layer, []) if c["status"] == FAIL]
    warns = [f"{layer}:{c['name']}" for layer in selected for c in results.get(layer, []) if c["status"] == WARN]
    n_live = sum(1 for c in checks if c["how"].startswith(LIVE) and c["status"] in (OK, WARN, FAIL))
    n_not = sum(1 for c in checks if c["status"] == SKIP)
    L = [f"# Memory doctor — {started}", "",
         f"Home: `{home}` · mode: {'quick (--quick)' if quick else 'full'} · exit code: **{code}** — {MEANING[code]}.", "",
         f"Fails: {len(fails)} · warnings: {len(warns)} · checked with a live tool: {n_live} · not checked: {n_not}."]
    if fatal:
        L.append(f"- **THE DOCTOR COULD NOT PASS:** {fatal}")
    if fails:
        L += ["", "## Fails", ""] + [f"- `{layer}` — {c['text']}" for layer in selected for c in results.get(layer, [])
                                     if c["status"] == FAIL]
    if warns:
        L += ["", "## Warnings", ""] + [f"- `{layer}` — {c['text']}" for layer in selected for c in results.get(layer, [])
                                        if c["status"] == WARN]
    L += ["", "## Layers", ""]
    for layer in LAYERS:
        if layer not in selected:
            continue
        got = results.get(layer)
        head = f"### {NUMBER[layer]}. {TITLE[layer]} (`{layer}`)"
        if got is None:
            L += [head + " — not checked: the doctor stopped before the layer", ""]
            continue
        L.append(head + f" — {layer_word(verdict(got), got)}")
        for c in got:
            L.append(f"- {BADGE.get(c['status'], c['status'])} `{c['name']}`: {c['text']} — {c['how']}.")
        L.append("")
    L += ["The doctor is a foreign process: it sees its own state of the provider, not the one of the gateway. What is not checked is marked. "
          "The report has no text of facts and of the correspondence beyond record names. The last 30 reports are kept; "
          "the journal of runs — `logs/doctor.log`.", ""]
    return "\n".join(L)


def write_report(home: Path, text: str, stamp: str, path: Path | None = None) -> tuple:
    """(path, removed old reports, error). The report is written with mode 0600; the oldest ones go one by one.
    With ``path`` the text replaces that already written report in place (the second write after the journal
    failed): the same file, no new name and no rotation."""
    d = home / "logs" / "doctor"
    first = path is None                 # the first write names a new report and rotates; the replacement in place does not
    try:
        if first:
            d.mkdir(parents=True, exist_ok=True, mode=0o700)
            path, n = d / f"{stamp}.md", 1
            while path.exists():
                n += 1
                path = d / f"{stamp}-{n}.md"
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        else:
            fd = os.open(path, os.O_WRONLY | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
    except OSError as e:
        return None, 0, f"the report was not written: {e}"
    removed = 0
    if first:
        try:
            old = sorted(p for p in d.iterdir() if _RE_REPORT.match(p.name))[:-REPORT_KEEP]
        except OSError:
            old = []                    # the rotation is a courtesy: without the listing the run is still complete
        for p in old:
            try:
                os.remove(p)            # one file at a time; only the doctor's own reports match the name
                removed += 1
            except OSError:
                pass
    return path, removed, None


def write_journal(home: Path, line: str) -> str | None:
    path = home / "logs" / "doctor.log"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        with os.fdopen(fd, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError as e:
        return f"the journal was not written: {e}"
    return None


def parse_layers(value: str) -> list:
    got, seen = [], set()
    for x in (value or "").split(","):
        x = x.strip()
        if x and x not in seen:
            seen.add(x)
            got.append(x)
    return got or list(LAYERS)


def run_doctor(a: argparse.Namespace) -> int:
    started = time.strftime("%Y-%m-%d %H:%M:%S")
    now = time.time()
    home = Path(a.home or os.environ.get("HERMES_HOME") or Path.home() / ".hermes").expanduser()
    try:
        home = home.resolve()
    except OSError:
        pass
    ctx = Ctx(home, quick=a.quick, explicit=a.home is not None)
    selected = parse_layers(a.layers)
    unknown = [x for x in selected if x not in LAYERS]
    if unknown:
        print(f"error: unknown layers: {', '.join(unknown)}; layers: {', '.join(LAYERS)}", file=sys.stderr)
        return 2
    results: dict = {}
    fatal = None
    try:
        ctx.require_home()
        svc, svc_error = None, ""
        for layer in selected:
            needs_svc = not ctx.quick and layer in ("graph", "negatives")   # --quick: the Service is never raised
            if needs_svc and svc is None and not svc_error:
                try:
                    svc = make_service(ctx)     # full mode only: core.Service() opens graph.db for writing and creates it
                except Exception as e:  # noqa: BLE001
                    svc_error = f"{type(e).__name__}: {e}"
            if layer == "graph" and ctx.quick:
                results[layer] = [chk("graph", SKIP, "not checked: quick mode — the graph is checked in the full run only",
                                      unverified("--quick"))]
                continue
            if needs_svc and svc is None:
                results[layer] = [chk("service", FAIL, f"the graph did not open: {svc_error}", unverified("the graph did not open"))]
                continue
            try:
                results[layer] = LAYER_FUNCS[layer](ctx, svc, now)
            except Env:
                raise
            except Exception as e:  # noqa: BLE001 — a fallen check is a failed check, not a fallen doctor
                results[layer] = [chk("crash", FAIL, f"the check fell: {type(e).__name__}: {e}"[:300], unverified("a crash of the check"))]
    except Env as e:
        fatal = str(e)
    fails = [f"{layer}:{c['name']}" for layer in selected for c in results.get(layer, []) if c["status"] == FAIL]
    warns = [f"{layer}:{c['name']}" for layer in selected for c in results.get(layer, []) if c["status"] == WARN]
    broken = fatal                       # why the doctor itself cannot pass (exit code 2), when it cannot
    report, removed = None, 0
    stage_error = None                   # the report or the journal could not be written
    try:
        if home.is_dir():
            report, removed, error = write_report(home, render(home, a.quick, selected, results,
                                                               2 if broken else (1 if fails else 0), broken, started),
                                                  time.strftime("%Y%m%d-%H%M%S", time.localtime(now)))
            broken = broken or error
        code = 2 if broken else (1 if fails else 0)
        line = f"{started} code={code} fail={';'.join(fails) or '-'} warn={';'.join(warns) or '-'}"
        stage_error = write_journal(home, line) if home.is_dir() else f"the journal was not written: the home {home} does not exist"
    except Exception as e:  # noqa: BLE001 — report → journal must not kill the doctor with a traceback
        stage_error = f"report/journal: {type(e).__name__}: {e}"
    if stage_error:
        broken, code = broken or stage_error, 2
        if report is not None:
            # The report on disk must not claim a code other than the one the process exits with: it is rendered again.
            try:
                _p, _n, error = write_report(home, render(home, a.quick, selected, results, code, broken, started), "",
                                             path=report)
            except Exception as e:  # noqa: BLE001
                error = f"{type(e).__name__}: {e}"
            if error:                  # the report could not be corrected: it is taken away rather than left misleading
                try:
                    os.remove(report)
                except OSError:
                    pass
                report = None
                broken += f"; the report was removed ({error})"
    out = {"code": code, "at": started, "home": str(home), "quick": a.quick, "layers": selected,
           "checks": {layer: results.get(layer) for layer in selected},
           "fail": fails, "warn": warns, "report": str(report) if report else None,
           "error": broken, "removed_reports": removed}
    if a.json:
        print(json.dumps(out, ensure_ascii=False))
    else:
        text = None
        if report is not None:
            try:
                text = Path(report).read_text(encoding="utf-8")
            except OSError:
                text = None
        print(text if text is not None else render(home, a.quick, selected, results, code, broken, started))
        print(f"Report: {report or 'not written'}; journal: {home / 'logs' / 'doctor.log'}; exit code {code} — {MEANING[code]}.")
    if broken:
        print(f"the doctor could not pass: {broken}", file=sys.stderr)
    return code


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(prog="lim-graph-doctor", description="The memory doctor in one run.")
    ap.add_argument("--quick", action="store_true",
                    help="without models and the graph: the quick checks only (the graph is checked in the full run only)")
    ap.add_argument("--layers", default="", metavar="a,b,…", help=f"layers separated by commas (default all: {', '.join(LAYERS)})")
    ap.add_argument("--home", default=None, help="another home instead of ~/.hermes (tests)")
    ap.add_argument("--json", action="store_true", help="the result machine-readable instead of the report")
    ap.add_argument("--_provider-stats", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a._provider_stats:
        home = Path(a.home or os.environ.get("HERMES_HOME") or Path.home() / ".hermes").expanduser()
        print(MARK + json.dumps(provider_stats_child(home), ensure_ascii=False))
        return 0
    return run_doctor(a)


if __name__ == "__main__":
    raise SystemExit(main())
