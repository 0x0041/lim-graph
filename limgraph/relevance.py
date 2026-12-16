"""Relevance floor on a local reranker for associative recall (standard library only).

Without a floor the recall fills its output on every question, including one about what the memory does
not hold, so «found» and «not found» look the same. The floors were measured on an eval set (25 regular
and 14 negative questions; reranker qwen3-reranker-0.6b): above them no false fact or document remains on
the negatives while the regular questions keep the maximum number of hits.

Floors by source: direct seeds 0.02; graph neighbours 0.03; qmd documents 0.30 (the measured minimum is
0.13; up to 0.62 the result is the same, so the working value keeps a margin); sessions 0.30. A document
or a session is governed by its own floor in whichever list it comes from; an entity node is never scored
and passes as is. Sessions form a separate list and never make a «found».

Order of operations, as measured: the floor drops candidates from the whole pool first, then the native
top-k is taken from the survivors in their native order (never re-sorted by the reranker score), so the
next survivor is pulled into a freed place.

When the reranker does not answer — connection error, timeout, not JSON, not every score, a response the HTTP
client could not read (a broken answer, a too long line, an incomplete read) — nothing is dropped silently: the
candidates go out unfiltered in native order with ``relevance: null``, the status is ``unavailable`` with a
warning in the output and a warning in the log. Whatever the scorer raises is wrapped the same way.

Override file ~/.hermes/lim-graph/relevance.json (optional): keys ``seeds``, ``graph``, ``qmd``,
``sessions`` (numbers 0..1), ``endpoint`` (str), ``enabled`` (bool), ``retired`` and ``candidate`` (lists of
regular expressions — the status markers of a document). A missing file means the defaults; an unreadable file
or a wrong value keeps the default and is reported in ``warnings``.

The status of a document is a property apart from its relevance. ``doc_status`` reads it from the head of the
document (title + the first characters — the same text the reranker scores; case-insensitive) by the marker
lists of ``DEFAULT_MARKERS`` (retired and candidate), and from the path: a document under a ``removed``
directory is retired. ``split_status`` is applied after the floor in every document path — the recall, the qmd
channel of the measurement: a retired document never returns in seeds or results and never makes a «found»
(it is shown apart with its relevance); a candidate stays in the results with the status ``candidate``.
The default markers are English status lines (``Status: retired``, ``Status: candidate`` and the like) —
unverified defaults, not measured on a corpus: the floors were measured on notes whose status lines followed
another convention. A collection that writes its status lines in another wording sets its own lists in the
override file.
"""
from __future__ import annotations

import http.client
import json
import logging
import math
import os
import re
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_ENDPOINT = "http://127.0.0.1:8188/v1/rerank"
DEFAULT_FLOORS = {"seeds": 0.02, "graph": 0.03, "qmd": 0.30, "sessions": 0.30}
FLOOR_KEYS = ("seeds", "graph", "qmd", "sessions")
BATCH = 32            # documents per request
TIMEOUT = 20          # seconds per request
STATUS_ON, STATUS_OFF, STATUS_UNAVAILABLE = "on", "off", "unavailable"
GROUPS = ("seeds", "results")
STATUS_RETIRED, STATUS_CANDIDATE = "retired", "candidate"
# The default status markers: English status lines — unverified defaults, not measured on a corpus (the floors
# were measured on notes whose status lines followed another convention). Other wordings go through the
# override file. Compiled case-insensitive, so a lower-case ``status:`` is read the same way.
DEFAULT_MARKERS = {
    "retired": [r"Status:\s*(no longer (?:valid|applies|holds)|retired|removed|canceled|cancelled|withdrawn|revoked)"],
    "candidate": [r"Status:\s*(candidate|unconfirmed|not confirmed|provisional)"],
}
MARKER_KEYS = ("retired", "candidate")
REMOVED_DIR = "removed"      # a document under a directory of this name is retired by its path


class RerankUnavailable(Exception):
    """The reranker did not answer: connection error, timeout, not JSON, not every score, an unreadable response."""


def config_path() -> Path:
    home = Path(os.environ.get("HERMES_HOME") or Path.home() / ".hermes")
    return home / "lim-graph" / "relevance.json"


def load_config(path=None) -> dict:
    """Defaults, overridden by the relevance.json at ``path`` (default ~/.hermes/lim-graph/relevance.json).

    Returns {\"enabled\": bool, \"endpoint\": str, \"floors\": {seeds, graph, qmd, sessions}, \"markers\": {retired, candidate},
    \"source\": str | None, \"warnings\": [str]}. Only a valid value replaces its default; an invalid one is reported."""
    cfg = {"enabled": True, "endpoint": DEFAULT_ENDPOINT, "floors": dict(DEFAULT_FLOORS),
           "markers": {k: list(v) for k, v in DEFAULT_MARKERS.items()}, "source": None, "warnings": []}
    p = Path(path) if path is not None else config_path()
    try:
        text = p.read_text(encoding="utf-8")
    except FileNotFoundError:
        return cfg
    except (OSError, UnicodeDecodeError) as e:
        cfg["warnings"].append(f"the floor file cannot be read ({p}): {type(e).__name__} — the default floors apply")
        return cfg
    try:
        data = json.loads(text)
    except ValueError as e:
        cfg["warnings"].append(f"the floor file is not JSON ({p}): {e} — the default floors apply")
        return cfg
    if not isinstance(data, dict):
        cfg["warnings"].append(f"the floor file is not a JSON object ({p}) — the default floors apply")
        return cfg
    cfg["source"] = str(p)
    for key in FLOOR_KEYS:
        if key not in data:
            continue
        v = data[key]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0.0 <= v <= 1.0:
            cfg["warnings"].append(f"floor \"{key}\" in {p.name} is not a number from 0 to 1 — {DEFAULT_FLOORS[key]} kept")
            continue
        cfg["floors"][key] = float(v)
    for key in MARKER_KEYS:
        if key not in data:
            continue
        v = data[key]
        if isinstance(v, list) and all(isinstance(x, str) for x in v):
            try:
                for x in v:
                    re.compile(x, re.I)
            except re.error as e:
                cfg["warnings"].append(f"markers \"{key}\" in {p.name} do not compile ({e}) — defaults kept")
                continue
            cfg["markers"][key] = list(v)          # the list replaces the default one; an empty list turns the markers off
        else:
            cfg["warnings"].append(f"markers \"{key}\" in {p.name} are not a list of strings — defaults kept")
    if "endpoint" in data:
        v = data["endpoint"]
        if isinstance(v, str) and v.startswith(("http://", "https://")):
            cfg["endpoint"] = v
        else:
            cfg["warnings"].append(f"endpoint in {p.name} is not an http(s) address — {DEFAULT_ENDPOINT} kept")
    if "enabled" in data:
        v = data["enabled"]
        if isinstance(v, bool):
            cfg["enabled"] = v
        else:
            cfg["warnings"].append(f"enabled in {p.name} is not true/false — true kept")
    return cfg


class Reranker:
    """Local reranker in the Cohere format: {\"query\", \"documents\", \"top_n\"} → {\"results\": [{\"index\", \"relevance_score\"}]}."""

    def __init__(self, endpoint: str = DEFAULT_ENDPOINT, timeout: float = TIMEOUT, batch: int = BATCH):
        self.endpoint = endpoint
        self.timeout = timeout
        self.batch = max(1, int(batch))

    def score(self, query: str, texts: list[str]) -> list[float]:
        """One score per text in the order of ``texts``. Requests hold at most ``batch`` documents; the indexes
        of an answer are mapped back to their place in ``texts``. Raises RerankUnavailable."""
        out: list[float | None] = [None] * len(texts)
        for start in range(0, len(texts), self.batch):
            chunk = texts[start:start + self.batch]
            body = json.dumps({"query": query, "documents": chunk, "top_n": len(chunk)}).encode()
            req = urllib.request.Request(self.endpoint, data=body, headers={"Content-Type": "application/json"}, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    data = json.loads(r.read())
                results = data["results"]
            except (urllib.error.URLError, OSError, http.client.HTTPException, ValueError, TypeError, KeyError, IndexError) as e:
                raise RerankUnavailable(f"{type(e).__name__}: {e}") from e   # HTTPException is neither OSError nor ValueError: IncompleteRead, LineTooLong, BadStatusLine
            if not isinstance(results, list):
                raise RerankUnavailable("answer without a results list")
            got: set[int] = set()
            for item in results:
                try:
                    i, s = int(item["index"]), float(item["relevance_score"])
                except (KeyError, TypeError, ValueError, IndexError):
                    raise RerankUnavailable("a results item without index or relevance_score") from None
                if not 0 <= i < len(chunk) or i in got or not math.isfinite(s):
                    raise RerankUnavailable(f"index {i} outside the batch or a score that is not a number")
                got.add(i)
                out[start + i] = s
            if len(got) != len(chunk):
                raise RerankUnavailable(f"scores {len(got)} of {len(chunk)}")
        return out  # type: ignore[return-value]


def floor_for(kind: str, group: str, floors: dict) -> float | None:
    """The floor of a candidate by its kind and the list it comes from; None — never dropped (an entity)."""
    if kind == "entity":
        return None
    if kind == "session":
        return floors["sessions"]
    if kind == "doc":
        return floors["qmd"]
    return floors["seeds" if group == "seeds" else "graph"]


_RX: dict[str, re.Pattern] = {}


def _rx(pattern: str) -> re.Pattern:
    rx = _RX.get(pattern)
    if rx is None:
        rx = _RX[pattern] = re.compile(pattern, re.I)
    return rx


def doc_status(text: str, path: str | None, markers: dict | None = None) -> str | None:
    """Status of a document by the markers in the head of its text (case-insensitive) and by its path:
    \"retired\" — a retired marker of the list or a document under a ``removed`` directory;
    \"candidate\" — a candidate marker of the list (retired wins when both are present); None — an acting document."""
    if path and f"/{REMOVED_DIR}/" in f"/{path}":
        return STATUS_RETIRED
    m = DEFAULT_MARKERS if markers is None else markers
    text = text or ""
    if any(_rx(p).search(text) for p in m.get("retired", DEFAULT_MARKERS["retired"])):
        return STATUS_RETIRED
    if any(_rx(p).search(text) for p in m.get("candidate", DEFAULT_MARKERS["candidate"])):
        return STATUS_CANDIDATE
    return None


def split_status(order, text_of, path_of, markers: dict | None = None) -> tuple:
    """Splits an ordered list of nodes by the status of their documents: ([kept, in order], [retired, in order],
    {node: STATUS_CANDIDATE}). A node without a path — a fact, an entity, a session — is never checked and stays."""
    kept, retired, statuses = [], [], {}
    for n in order:
        path = path_of(n)
        status = doc_status(text_of(n), path, markers) if path else None
        if status == STATUS_RETIRED:
            retired.append(n)
        else:
            if status:
                statuses[n] = status
            kept.append(n)
    return kept, retired, statuses


def select(pools: dict, kind_of, scores: dict | None, floors: dict, caps: dict) -> dict:
    """Survivors of the floors in native order, cut to the caps with backfill.

    ``pools``: {\"seeds\": [node, ...], \"results\": [node, ...]} — the candidates in native order before any cut.
    A session of either pool goes to the separate list \"sessions\" (seeds first, then graph neighbours) and
    never returns to seeds or results. ``scores``: node → reranker score; None means the reranker is
    unavailable and nothing is dropped. ``caps``: {\"seeds\": n, \"results\": n, \"sessions\": n}.
    Returns {\"seeds\": [...], \"results\": [...], \"sessions\": [...]}."""
    content = {"seeds": [], "results": []}
    sessions: list[str] = []
    seen: set[str] = set()
    for group in GROUPS:
        for node in pools.get(group, ()):
            if node in seen:
                continue
            seen.add(node)
            if kind_of(node) == "session":
                sessions.append(node)
            else:
                content[group].append(node)

    def cut(order: list[str], group: str) -> list[str]:
        if scores is None:
            return order[: caps[group]]
        alive = []
        for node in order:
            floor = floor_for(kind_of(node), group, floors)
            value = scores.get(node)
            if floor is None or (value is not None and value >= floor):
                alive.append(node)
        return alive[: caps[group]]

    return {"seeds": cut(content["seeds"], "seeds"), "results": cut(content["results"], "results"),
            "sessions": cut(sessions, "sessions")}


class RelevanceFilter:
    """The floor on one recall: scores the pool with the reranker, then ``select``.

    ``config`` — the result of load_config (default: the file of overrides or the defaults); ``scorer`` —
    anything with ``score(query, texts) -> list[float]`` (default: Reranker); ``log`` — a logger."""

    def __init__(self, config: dict | None = None, scorer=None, log=None):
        self.cfg = config if config is not None else load_config()
        self.scorer = scorer if scorer is not None else Reranker(self.cfg.get("endpoint") or DEFAULT_ENDPOINT)
        self.log = log if log is not None else logging.getLogger("lim-graph.relevance")
        for w in self.cfg.get("warnings") or []:
            self.log.warning("lim-graph: %s", w)

    @property
    def floors(self) -> dict:
        return dict(self.cfg.get("floors") or DEFAULT_FLOORS)

    @property
    def markers(self) -> dict:
        return {k: list(v) for k, v in (self.cfg.get("markers") or DEFAULT_MARKERS).items()}

    def apply(self, query: str, pools: dict, kind_of, text_of, caps: dict) -> dict:
        """Returns the lists of ``select`` plus status (\"on\" | \"off\" | \"unavailable\"), floors (applied; empty when
        nothing was applied), relevance ({node: score rounded to 3 | None} for every shown node) and warning."""
        floors = self.floors
        out = select(pools, kind_of, None, floors, caps)      # the native cut: the answer whenever nothing is filtered
        out.update(status=STATUS_ON, floors=floors, relevance={}, warning=None)
        if not self.cfg.get("enabled", True):
            out.update(status=STATUS_OFF, floors={}, relevance={n: None for n in out["seeds"] + out["results"] + out["sessions"]})
            return out
        need, seen = [], set()
        for group in GROUPS:
            for node in pools.get(group, ()):
                if node not in seen and kind_of(node) != "entity":
                    seen.add(node)
                    need.append(node)
        if not need:
            out["relevance"] = {n: None for n in out["seeds"] + out["results"] + out["sessions"]}
            return out
        try:
            values = self.scorer.score(query, [text_of(n) for n in need])
            if len(values) != len(need) or any(
                    isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in values):
                raise RerankUnavailable(f"scores {len(values)} of {len(need)}")
        except Exception as e:  # noqa: BLE001 — RerankUnavailable and anything else the scorer raised: the output goes out unfiltered, never a traceback
            detail = str(e) if isinstance(e, RerankUnavailable) else f"{type(e).__name__}: {e}"
            message = f"relevance not assessed: the reranker is unavailable ({detail}) — candidates go out unfiltered in native order"
            self.log.warning("lim-graph: %s", message)
            out.update(status=STATUS_UNAVAILABLE, floors={}, warning=message,
                       relevance={n: None for n in out["seeds"] + out["results"] + out["sessions"]})
            return out
        scores = dict(zip(need, values))
        out = select(pools, kind_of, scores, floors, caps)
        shown = out["seeds"] + out["results"] + out["sessions"]
        out.update(status=STATUS_ON, floors=floors, warning=None,
                   relevance={n: (None if n not in scores else round(scores[n], 3)) for n in shown})
        return out
