"""Relevance floor on a reranker for associative recall (standard library only).

Without a floor the recall fills its output on every question, including one about what the memory does not hold, so «found»
and «not found» look the same. A reranker scores every candidate against the question and the candidates under the floor
of their kind are dropped.

Floors by source: direct seeds (``seeds``), graph neighbours (``graph``), qmd documents (``qmd``), sessions (``sessions``). A
document or a session is governed by its own floor in whichever list it comes from; an entity node is never scored and
passes as is. Sessions form a separate list and never make a «found». The defaults are starting points: the scale
depends on the reranker and on the language of the memory. Calibrate on your own data — the lowest floor that lets nothing through on the questions the memory cannot answer.

A short question over the notes section: a document of the section ``notes`` under a question of at most
``short_max_tokens`` words (default 3) has the floor ``qmd_short`` — a few words give the reranker little to hold on to, and
the scores of right notes sink with them. The rule works only when the caller names the section (``select`` and ``apply``:
``section`` — the name for the whole pool or a function of a node; ``n_tokens`` — the number of words of the question, by
default counted from ``query``); a call without the section keeps the common floor.

Order of operations: the floor drops candidates from the whole pool first, then the top-k is taken from the survivors —
in their native order, or by the score with ``by_score`` — so the next survivor is pulled into a freed place. With
``per_folder`` (default 2; None or 0 — off) the results hold at most ``per_folder`` documents of one folder (``folder_of``: the
topic for the collection ``research``, the package for ``sources``, otherwise the directory; a file in the root of its
collection has no folder and is not limited) — the freed place goes to the next survivor in the same order. Seeds are direct
hits and are not diversified; a fact, a session and an entity have no folder.

Variants of the question (``apply(..., variants=[...])``): the question and its expanded form — synonyms
and entity aliases; the manual synonyms are the key ``synonyms`` of the override file (read here; the text
of the expanded question is built by the caller, limgraph.docs). Every variant is scored against every
document of the pool; the score of a document is the maximum over the variants, so the floor compares a document by its best
variant. A reranker that fails on any variant is unavailable.

When the reranker does not answer or none is configured — connection error, timeout, not JSON, not every score, a response the
HTTP client could not read — nothing is dropped silently: the candidates go out unfiltered in native order with
``relevance: null``, the status is ``unavailable`` with a warning in the output and a warning in the log. An output nobody
filtered is never presented as a filtered one. Whatever the scorer raises is wrapped the same way.

Override file ~/.hermes/lim-graph/relevance.json (optional): keys ``seeds``, ``graph``, ``qmd``,
``qmd_short``, ``sessions`` (numbers 0..1), ``short_max_tokens`` (a whole number, default 3), ``per_folder``
(a whole number, default 2), ``synonyms`` ({term: synonym | [synonyms]}), ``sections`` ({section: collection | [collections]}),
``chunk_sections`` (a list of sections), ``endpoint`` (str), ``rerank`` and ``floors_cloud`` (below), ``enabled`` (bool), ``gate`` (bool) and
``own_words`` (a list of strings) — the gate of core.not_a_question, ``retired`` and ``candidate`` (lists of regular expressions
— the status markers of a document). A missing file means the defaults; an unreadable file or a wrong value keeps the default
and is reported in ``warnings``.

The cloud reranker: the block ``rerank`` of the override file names it — ``endpoint`` (https://openrouter.ai/api/v1/rerank),
``model`` (mongodb/rerank-3), ``api_key_env`` (OPENROUTER_API_KEY), ``timeout`` (30) and ``fallback_endpoint`` (a local service;
unset by default; a file that does not name it — the top-level ``endpoint``). It is called only when the owner allowed the
cloud (the plugin setting ``cloud``, off by default, or LIM_GRAPH_CLOUD=1 outside Hermes) and the environment holds the key, and it gets the text of the question and of every candidate: facts, fragments of documents, first messages of sessions.
The request carries ``model`` and ``Authorization: Bearer <key>``; the key is read at every request and is never logged or
written. An empty ``model`` turns the cloud off: the local service at ``endpoint`` alone, no header.

A local reranker is optional: any service in the Cohere format named in ``endpoint`` or ``rerank.fallback_endpoint``. Two
rerankers score on different scales, so the floors are two sets: ``floors`` (the local one) and ``floors_cloud`` (the block of
the override file; a key it does not name takes the value of ``floors``); the active set is chosen by the reranker that
actually answered. When the cloud does not answer — no key, a network error, a timeout, a non-JSON answer, an HTTP error
status — and a local service is set, the same call goes there and the local floors are applied: status ``on`` and one note
(``note`` of the output, the ``notes`` of the recall, the log; never ``warning`` — the output is filtered, by the local
reranker). The fallback holds for the rest of the recall (every variant of the question); the next recall starts with the
cloud again. When nobody answers — ``unavailable``.

The status of a document is a property apart from its relevance. ``doc_status`` reads it from the head of the
document (title + the first characters; case-insensitive) by the marker lists of ``DEFAULT_MARKERS`` (retired and candidate),
and from the path: a document under a ``removed`` directory is retired. A retired document never returns in seeds or results
and never makes a «found» (it is shown apart with its relevance); a candidate stays in the results with the status
``candidate``. The default markers are English status lines (``Status: retired``, ``Status: candidate`` and the like); a
collection that writes them in another wording sets its own lists in the override file.
"""
from __future__ import annotations

import http.client
import ipaddress
import json
import logging
import math
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from . import secrets

DEFAULT_ENDPOINT = ""          # a local reranker: unset, nothing local is called until the settings name it
# The defaults are starting points; calibrate on your own data (see the module docstring).
DEFAULT_FLOORS = {"seeds": 0.02, "graph": 0.03, "qmd": 0.30, "sessions": 0.30, "qmd_short": 0.25}
FLOOR_KEYS = ("seeds", "graph", "qmd", "sessions", "qmd_short")
# The cloud reranker — the block ``rerank`` of the override file, Cohere format over OpenRouter: the key is the environment
# variable ``api_key_env`` (os.environ, else the environment file of Hermes — limgraph.secrets); without the consent (the setting ``cloud``)
# or without the key it is not called. A local service at ``fallback_endpoint``, when set, answers when the cloud does not.
DEFAULT_RERANK = {"endpoint": "https://openrouter.ai/api/v1/rerank", "model": "mongodb/rerank-3",
                  "api_key_env": "OPENROUTER_API_KEY", "timeout": 30, "fallback_endpoint": DEFAULT_ENDPOINT}
RERANK_URL_KEYS = ("endpoint", "fallback_endpoint")
CLOUD, LOCAL = "cloud", "local"   # Reranker.used: the reranker that answered
DEFAULT_SHORT_MAX_TOKENS = 3   # words of a short question: the documents of the notes section then have the floor qmd_short
DEFAULT_PER_FOLDER = 2         # documents of one folder in the results, at most; 0 — off
# The sections (limgraph.docs.SECTIONS) whose long documents the reranker reads by the chunk of the index that holds the hit of
# the search instead of the head: the head of a diary or of a task seldom holds the words of the answer, and the window the
# vector search prints is too short to show them; the whole chunk around that window does.
DEFAULT_CHUNK_SECTIONS = ("notes", "tasks", "system", "journal", "research", "library")
COUNT_KEYS = ("short_max_tokens", "per_folder")
# A jargon word or an abbreviation → the spelling the memory keeps: the built-in default of the expansion, two neutral examples.
# One dictionary for every path: load_config lays the key ``synonyms`` of relevance.json over it term by term, the recall
# (core._synonyms) adds the plugin setting on top. A term of up to four letters is met as a whole word only
# (limgraph.docs._mentioned_in), so its other forms are terms of their own.
DEFAULT_SYNONYMS = {
    "k8s": ["Kubernetes"],
    "postgres": ["PostgreSQL"],
}
SECTION_NOTES = "notes"        # the section whose documents have the floor qmd_short under a short question
DOC_KINDS = ("doc", "qmd")     # a document of the qmd index: the kind of a graph node and the name of the channel
BATCH = 40            # documents per request: the pool of a recall is one request (core.RERANK_POOL and the quotas)
BATCH_CHARS = 120_000 # …and at most so many characters per request: the documents are whole chunks of the index (2 500–3 000 characters), a batch is cut further while its documents take more together; a single longer document goes alone
TIMEOUT = 20          # seconds per request
STATUS_ON, STATUS_OFF, STATUS_UNAVAILABLE = "on", "off", "unavailable"
GROUPS = ("seeds", "results")
STATUS_RETIRED, STATUS_CANDIDATE = "retired", "candidate"
# English status lines — the defaults. Compiled case-insensitive, so ``status:`` is read the same way.
DEFAULT_MARKERS = {
    "retired": [r"Status:\s*(no longer (?:valid|applies|holds|in force)|retired|removed|cancell?ed|withdrawn|revoked)"],
    "candidate": [r"Status:\s*(candidate|unconfirmed|not confirmed|provisional)"],
}
MARKER_KEYS = ("retired", "candidate")
REMOVED_DIR = "removed"      # a document under a directory of this name is retired by its path


class RerankUnavailable(Exception):
    """The reranker did not answer: connection error, timeout, not JSON, not every score, an unreadable response."""


def config_path() -> Path:
    home = Path(os.environ.get("HERMES_HOME") or Path.home() / ".hermes")
    return home / "lim-graph" / "relevance.json"


def _count(v, default: int) -> int:
    """A whole non-negative number from the configuration; anything else — the default."""
    return v if isinstance(v, int) and not isinstance(v, bool) and v >= 0 else default


def _synonyms_ok(key, value) -> bool:
    """A term with a string or a list of strings — the shape of ``synonyms`` and of ``sections`` alike."""
    return isinstance(key, str) and bool(key.strip()) and (
        isinstance(value, str) or (isinstance(value, list) and all(isinstance(x, str) for x in value)))


def load_config(path=None) -> dict:
    """Defaults, overridden by the relevance.json at ``path`` (default ~/.hermes/lim-graph/relevance.json).

    Returns {"enabled": bool, "endpoint": str, "floors": {seeds, graph, qmd, sessions, qmd_short}, "floors_cloud": {the same keys},
    "rerank": {endpoint, model, api_key_env, timeout, fallback_endpoint}, "markers": {retired, candidate},
    "short_max_tokens": int, "per_folder": int, "synonyms": {term: [synonyms]}, "chunk_sections": [sections],
    "sections": {section: [collections]} | None, "gate": bool, "own_words": [str], "source": str | None,
    "warnings": [str]}. Only a valid value replaces its default; an invalid one is reported."""
    cfg = {"enabled": True, "endpoint": DEFAULT_ENDPOINT, "floors": dict(DEFAULT_FLOORS),
           "markers": {k: list(v) for k, v in DEFAULT_MARKERS.items()}, "short_max_tokens": DEFAULT_SHORT_MAX_TOKENS,
           "per_folder": DEFAULT_PER_FOLDER, "synonyms": dict(DEFAULT_SYNONYMS), "source": None, "warnings": [],
           "chunk_sections": list(DEFAULT_CHUNK_SECTIONS), "floors_cloud": dict(DEFAULT_FLOORS), "rerank": dict(DEFAULT_RERANK),
           "sections": None, "gate": True, "own_words": []}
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
    cfg["floors_cloud"] = dict(cfg["floors"])      # the cloud scale: the same numbers until the file names its own set
    if "floors_cloud" in data:
        v = data["floors_cloud"]
        if isinstance(v, dict):
            for key in FLOOR_KEYS:
                if key not in v:
                    continue
                x = v[key]
                if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or not 0.0 <= x <= 1.0:
                    cfg["warnings"].append(f"floor \"{key}\" in floors_cloud of {p.name} is not a number from 0 to 1 — {cfg['floors_cloud'][key]} kept")
                    continue
                cfg["floors_cloud"][key] = float(x)
        else:
            cfg["warnings"].append(f"floors_cloud in {p.name} is not an object of floors — the floors of the local reranker kept")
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
    for key in COUNT_KEYS:
        if key not in data:
            continue
        v = data[key]
        default = DEFAULT_SHORT_MAX_TOKENS if key == "short_max_tokens" else DEFAULT_PER_FOLDER
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            cfg["warnings"].append(f"\"{key}\" in {p.name} is not a whole non-negative number — {default} kept")
            continue
        cfg[key] = v
    if "chunk_sections" in data:
        v = data["chunk_sections"]
        if isinstance(v, list) and all(isinstance(x, str) and x.strip() for x in v):
            cfg["chunk_sections"] = list(v)       # the list replaces the default one; an empty list turns the chunks off in every section
        else:
            cfg["warnings"].append(f"chunk_sections in {p.name} is not a list of non-empty strings — {list(DEFAULT_CHUNK_SECTIONS)} kept")
    if "sections" in data:
        v = data["sections"]
        if isinstance(v, dict) and v and all(_synonyms_ok(k, x) for k, x in v.items()):
            cfg["sections"] = {k: ([x] if isinstance(x, str) else list(x)) for k, x in v.items()}     # replaces the whole table
        else:
            cfg["warnings"].append(f"sections in {p.name} is not an object \"section → collection or a list of collections\" — the default sections kept")
    if "own_words" in data:
        v = data["own_words"]
        if isinstance(v, list) and all(isinstance(x, str) for x in v):
            cfg["own_words"] = [x for x in v if x.strip()]
        else:
            cfg["warnings"].append(f"own_words in {p.name} is not a list of strings — ignored")
    if "synonyms" in data:
        v = data["synonyms"]
        if isinstance(v, dict) and all(_synonyms_ok(k, x) for k, x in v.items()):
            # over the built-ins (DEFAULT_SYNONYMS): the same term is replaced, an empty list removes it, the other built-ins stay
            cfg["synonyms"] = {**cfg["synonyms"], **{k: ([x] if isinstance(x, str) else list(x)) for k, x in v.items()}}
        else:
            cfg["warnings"].append(f"synonyms in {p.name} is not an object \"term → synonym or a list of synonyms\" — defaults kept")
    if "endpoint" in data:
        v = data["endpoint"]
        if v == "" or (isinstance(v, str) and v.startswith(("http://", "https://"))):
            cfg["endpoint"] = v
        else:
            cfg["warnings"].append(f"endpoint in {p.name} is not an http(s) address — no local reranker is set")
    # the cloud reranker: the defaults (the fallback — the local endpoint above, unset by default), then the valid values of the block
    rerank = {**DEFAULT_RERANK, "fallback_endpoint": cfg["endpoint"]}
    if "rerank" in data:
        v = data["rerank"]
        if isinstance(v, dict):
            for key in RERANK_URL_KEYS:
                if key in v:
                    if isinstance(v[key], str) and (v[key].startswith(("http://", "https://")) or (not v[key] and key == "fallback_endpoint")):
                        rerank[key] = v[key].strip()
                    else:
                        cfg["warnings"].append(f"{key} in rerank of {p.name} is not an http(s) address — {rerank[key] or 'unset'} kept")
            if "model" in v:
                if isinstance(v["model"], str):
                    rerank["model"] = v["model"].strip()          # an empty string turns the cloud off: the local service alone, when it is set
                else:
                    cfg["warnings"].append(f"model in rerank of {p.name} is not a string — {DEFAULT_RERANK['model']} kept")
            if "api_key_env" in v:
                if isinstance(v["api_key_env"], str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", v["api_key_env"].strip()):
                    rerank["api_key_env"] = v["api_key_env"].strip()
                else:
                    cfg["warnings"].append(f"api_key_env in rerank of {p.name} is not a name of an environment variable — {DEFAULT_RERANK['api_key_env']} kept")
            if "timeout" in v:
                x = v["timeout"]
                if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or not 0 < x <= 600:
                    cfg["warnings"].append(f"timeout in rerank of {p.name} is not a number from 0 to 600 — {DEFAULT_RERANK['timeout']} kept")
                else:
                    rerank["timeout"] = float(x)
        else:
            cfg["warnings"].append(f"rerank in {p.name} is not an object — defaults kept ({DEFAULT_RERANK['model']} through {DEFAULT_RERANK['endpoint']})")
    cfg["rerank"] = rerank
    for key in ("enabled", "gate"):
        if key in data:
            if isinstance(data[key], bool):
                cfg[key] = data[key]
            else:
                cfg["warnings"].append(f"{key} in {p.name} is not true/false — true kept")
    return cfg


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect would carry the Authorization header to another address: it is a failure instead — here for every request
    that carries the key (the reranker and the embeddings of the facts)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _key_address_ok(url: str) -> bool:
    """May the key go to this address? Over https — anywhere; over plain http — only to this machine or a private network
    (a local server named as the cloud one): the key never travels to a public host in the clear."""
    try:
        parts = urllib.parse.urlsplit(url)
        host = (parts.hostname or "").strip().lower()
    except ValueError:
        return False
    if parts.scheme == "https":
        return True
    if parts.scheme != "http" or not host:
        return False
    if host in ("localhost", "127.0.0.1", "::1") or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_private
    except ValueError:
        return False


def _batches(texts: list[str], batch: int, chars: int) -> list:
    """[(the place of the first document, the documents)]: at most ``batch`` documents and ``chars`` characters per request — a
    document that does not fit starts the next request; a single document longer than ``chars`` goes alone."""
    out, start, size = [], 0, 0
    for i, t in enumerate(texts):
        if i > start and (i - start >= batch or size + len(t) > chars):
            out.append((start, texts[start:i]))
            start, size = i, 0
        size += len(t)
    if start < len(texts):
        out.append((start, texts[start:]))
    return out


class Reranker:
    """A reranker in the Cohere format: {"query", "documents", "top_n"} → {"results": [{"index", "relevance_score"}]}.

    The local service: ``endpoint``, no model in the body, no authorization header. The cloud one (``model`` set, the block
    ``rerank`` of relevance.json): the body carries ``model`` and the header ``Authorization: Bearer <key>``, the key read afresh
    at every request from the environment variable ``api_key_env`` (os.environ, else the environment file of Hermes —
    limgraph.secrets); it is never logged, never written, never returned. With ``fallback_endpoint`` a cloud call that cannot be
    made — no key — or that fails — a network error, a timeout, a non-JSON answer, an HTTP error status — is answered by the
    local service at that endpoint: the whole call (every batch) by one reranker, so the scores are of one scale. ``used`` names
    the reranker that answered ("cloud" | "local"), ``note`` holds the one note of the fallback (None without it), ``calls`` and
    ``tokens`` count the HTTP requests made and the tokens the answers report. ``reset()`` returns to the cloud for the
    next recall, so a fallback holds inside one recall only. Without a model and without an endpoint there is no reranker:
    every call is RerankUnavailable. ``consent`` — the setting ``cloud`` of the caller (None — LIM_GRAPH_CLOUD): without it the key
    is not read and the cloud is not called."""

    def __init__(self, endpoint: str = DEFAULT_ENDPOINT, timeout: float = TIMEOUT, batch: int = BATCH, *,
                 model: str | None = None, api_key_env: str | None = None, fallback_endpoint: str | None = None, consent=None):
        self.endpoint = endpoint
        self.timeout = timeout
        self.batch = max(1, int(batch))
        self.model = (model or "").strip() or None
        self.api_key_env = (api_key_env or "").strip() or DEFAULT_RERANK["api_key_env"]
        self.consent = consent
        self.fallback = None
        if self.cloud and fallback_endpoint and fallback_endpoint != endpoint:
            self.fallback = Reranker(fallback_endpoint)          # the local service with its own timeout
        self.used = CLOUD if self.cloud else LOCAL
        self.note: str | None = None
        self.calls = 0          # HTTP requests made by this reranker (the fallback counts on its own)
        self.tokens = 0         # total_tokens of the answers that report them (the cloud); 0 when they do not
        self._active = self

    @classmethod
    def from_config(cls, cfg: dict, cloud=None) -> "Reranker":
        """The reranker of a configuration of ``load_config``: the cloud one of the block ``rerank`` when the cloud is allowed
        (``cloud`` — the setting of the caller, limgraph.secrets.cloud_allowed) and the block names a model (an empty model turns
        it off), else the local service — the fallback of the block or ``endpoint``, which may be unset."""
        block = cfg.get("rerank") if isinstance(cfg.get("rerank"), dict) else {}
        named = isinstance(block.get("model"), str) and bool(block["model"].strip())
        if named and not secrets.cloud_allowed(cloud):
            local = block.get("fallback_endpoint") or cfg.get("endpoint") or DEFAULT_ENDPOINT
            return cls(DEFAULT_ENDPOINT if local == (block.get("endpoint") or DEFAULT_RERANK["endpoint"]) else local)   # the cloud address under the name of a local one is still the cloud
        if named:
            return cls(block.get("endpoint") or DEFAULT_RERANK["endpoint"], block.get("timeout") or DEFAULT_RERANK["timeout"], BATCH,
                       model=block["model"], api_key_env=block.get("api_key_env"),
                       fallback_endpoint=block.get("fallback_endpoint") or cfg.get("endpoint") or None, consent=cloud)
        return cls(cfg.get("endpoint") or DEFAULT_ENDPOINT)

    @property
    def cloud(self) -> bool:
        return self.model is not None

    def _key(self) -> str | None:
        return (secrets.api_key(self.api_key_env, self.consent) or "").strip() or None

    @property
    def has_key(self) -> bool:
        """The cloud reranker has its key (a local one needs none)."""
        return not self.cloud or self._key() is not None

    def reset(self) -> None:
        """A new recall: the primary again (the cloud only with its key at hand), the note cleared."""
        self.note = None
        self._active = self
        if self.cloud and self.fallback is not None and self._key() is None:
            self._active = self.fallback
            self.note = (f"cloud reranker {self.model} not called: no key {self.api_key_env} in the environment — "
                         f"the local reranker {self.fallback.endpoint}, its floors act")
        self.used = CLOUD if self._active.cloud else LOCAL

    def score(self, query: str, texts: list[str]) -> list[float]:
        """One score per text in the order of ``texts``, from the reranker that answers: the active one; when the cloud
        fails and there is a fallback — the local one, with ``note`` filled. Raises RerankUnavailable when nobody answers."""
        if not texts:
            return []
        active = self._active
        try:
            values = active._score(query, texts)
        except RerankUnavailable as e:
            if self.fallback is None or active is self.fallback:
                raise
            self._active = self.fallback
            self.note = (f"cloud reranker {self.model} unavailable ({e}) — fallback to the local reranker "
                         f"{self.fallback.endpoint}, its floors act")
            values = self.fallback._score(query, texts)      # the local one fails too — unavailable
        self.used = CLOUD if self._active.cloud else LOCAL
        return values

    def _score(self, query: str, texts: list[str]) -> list[float]:
        """The requests to this reranker: at most ``batch`` documents and ``BATCH_CHARS`` characters per request (a single document longer
        than that goes alone), the indexes of an answer mapped back to their place in ``texts``. The body of the cloud carries ``model``
        and the header the key; the local one — neither. No instruction to the model: neither a field nor a text before the question."""
        if not self.endpoint:
            raise RerankUnavailable("no reranker is configured")
        key = self._key() if self.cloud else None
        if self.cloud and key is None:
            raise RerankUnavailable(f"no key {self.api_key_env} in the environment")
        if self.cloud and not _key_address_ok(self.endpoint):     # the key goes to https, or to this machine over http — never to a public host in the clear
            raise RerankUnavailable(f"the key {self.api_key_env} is not sent to {self.endpoint}: https or a local server only")
        out: list[float | None] = [None] * len(texts)
        for start, chunk in _batches(texts, self.batch, BATCH_CHARS):
            body = {"query": query, "documents": chunk, "top_n": len(chunk)}
            headers = {"Content-Type": "application/json"}
            if self.cloud:
                body = {"model": self.model, **body}
                headers["Authorization"] = f"Bearer {key}"
            req = urllib.request.Request(self.endpoint, data=json.dumps(body).encode(), headers=headers, method="POST")
            self.calls += 1
            try:
                opener = urllib.request.build_opener(_NoRedirect) if self.cloud else urllib.request.build_opener()   # a redirect would carry the key to another address: a failure instead
                with opener.open(req, timeout=self.timeout) as r:
                    data = json.loads(r.read())
                results = data["results"]
            except (urllib.error.URLError, OSError, http.client.HTTPException, ValueError, TypeError, KeyError, IndexError) as e:
                raise RerankUnavailable(f"{type(e).__name__}: {e}") from e   # HTTPException is neither OSError nor ValueError: IncompleteRead, LineTooLong, BadStatusLine; HTTPError (4xx, 5xx) is a URLError
            self._count_tokens(data)
            if not isinstance(results, list):
                raise RerankUnavailable("an answer without a results list")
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

    def _count_tokens(self, data) -> None:
        """The tokens of one answer, when it reports them: ``usage.total_tokens`` (OpenRouter), else the sum of its parts."""
        usage = data.get("usage") if isinstance(data, dict) else None
        if not isinstance(usage, dict):
            return
        try:
            total = usage.get("total_tokens")
            if isinstance(total, (int, float)) and not isinstance(total, bool):
                self.tokens += int(total)
            else:
                self.tokens += sum(int(usage[k]) for k in ("prompt_tokens", "completion_tokens") if isinstance(usage.get(k), (int, float)))
        except (TypeError, ValueError):
            pass


def count_tokens(text: str) -> int:
    """Words of a question for the rule of the short question: the pieces separated by spaces, with a letter or a digit."""
    return sum(1 for w in (text or "").split() if any(ch.isalnum() for ch in w))


def floor_for(kind: str, group: str, floors: dict, n_tokens: int | None = None, section=None, short_max_tokens: int | None = None) -> float | None:
    """The floor of a candidate by its kind and the list it comes from; None — never dropped (an entity).

    A document of the qmd channel (``kind`` "doc" or "qmd") of the section ``notes`` under a short question —
    ``n_tokens`` words, at most ``short_max_tokens`` (default DEFAULT_SHORT_MAX_TOKENS) — has the floor
    ``qmd_short``. Without ``n_tokens`` and ``section`` — ``qmd``."""
    if kind == "entity":
        return None
    if kind == "session":
        return floors["sessions"]
    if kind in DOC_KINDS:
        limit = DEFAULT_SHORT_MAX_TOKENS if short_max_tokens is None else short_max_tokens
        if n_tokens is not None and n_tokens <= limit and str(section or "").strip().lower() == SECTION_NOTES:
            return floors.get("qmd_short", floors["qmd"])      # a floors dictionary without the new key keeps the common floor
        return floors["qmd"]
    return floors["seeds" if group == "seeds" else "graph"]


def query_variants(query: str, variants=None) -> list[str]:
    """The questions the pool is scored with: ``query``, then every non-empty string of ``variants`` that is not
    ``query`` yet (a single string is one variant). Without variants — [query]."""
    out: list[str] = []
    for v in [query] + ([variants] if isinstance(variants, str) else list(variants or [])):
        if isinstance(v, str) and v.strip() and v not in out:
            out.append(v)
    return out or [query]


def folder_of(path) -> str | None:
    """The folder of a document by its path — ``qmd://<collection>/<path>``, ``<collection>/<path>`` or the id of a
    graph document ``doc:<collection>/<path>``: for the collection ``research`` — the topic (the first component of
    the path), for ``sources`` — the package inside the topic (``<topic>/<any folder>/<package>/…``: the third component),
    otherwise — the directory of the path. None — a file in the root of its collection or a path without a collection: not limited."""
    p = str(path or "").strip()
    for prefix in ("qmd://", "doc:"):
        if p.startswith(prefix):
            p = p[len(prefix):]
    coll, sep, rest = p.partition("/")
    coll = coll.strip("/")
    names = [x for x in rest.split("/") if x and x != "."] if sep else []
    if not coll or len(names) < 2:
        return None
    if coll == "research":
        return f"{coll}/{names[0]}"
    if coll == "sources" and len(names) >= 4:
        return f"{coll}/{names[0]}/{names[2]}"
    return f"{coll}/{'/'.join(names[:-1])}"


_RX: dict[str, re.Pattern] = {}


def _rx(pattern: str) -> re.Pattern:
    rx = _RX.get(pattern)
    if rx is None:
        rx = _RX[pattern] = re.compile(pattern, re.I)
    return rx


def doc_status(text: str, path: str | None, markers: dict | None = None) -> str | None:
    """Status of a document by the markers in the head of its text (case-insensitive) and by its path:
    "retired" — a retired marker of the list or a document under a ``removed`` directory;
    "candidate" — a candidate marker of the list (retired wins when both are present); None — an acting document."""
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


def select(pools: dict, kind_of, scores: dict | None, floors: dict, caps: dict, per_folder: int | None = None,
           path_of=None, n_tokens: int | None = None, section=None, short_max_tokens: int | None = None,
           skip=None, by_score: bool = False) -> dict:
    """Survivors of the floors in native order, cut to the caps with backfill.

    ``pools``: {"seeds": [node, ...], "results": [node, ...]} — the candidates in native order before any cut.
    A session of either pool goes to the separate list "sessions" (seeds first, then graph neighbours) and
    never returns to seeds or results. ``scores``: node → reranker score; None means the reranker is
    unavailable and nothing is dropped. ``caps``: {"seeds": n, "results": n, "sessions": n}.
    ``per_folder`` (None or 0 — off) with ``path_of`` (node → the path of its document, see ``folder_of``):
    the results hold at most ``per_folder`` documents of one folder, the freed place goes to the next survivor
    in native order; seeds and sessions are not diversified. ``section`` and ``n_tokens`` — the rule of the short
    question (``floor_for``): the section is a name for the whole pool or a function of a node.
    ``skip`` — a function node → True for a record that leaves before the cut (a retired document): it takes no
    place, the next survivor takes the freed one; the output then holds ``skipped``: {group: [the records that left
    and would have passed the floor, at most ``cap``, by the score when ``by_score``]} — for the caller to report them
    apart. ``by_score`` — the seeds and the results go out by the score of the reranker (the greater first, then the
    identifier), not in native order; sessions and an unfiltered output stay native.
    Returns {"seeds": [...], "results": [...], "sessions": [...]} (+ "skipped" when ``skip`` is given)."""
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

    def section_of(node):
        return section(node) if callable(section) else section

    skipped: dict = {"seeds": [], "results": [], "sessions": []}

    def cut(order: list[str], group: str) -> list[str]:
        cap = caps[group]
        gone: list[str] = []
        if skip is not None:                     # the records that leave before the cut: no place of theirs is held
            rest: list[str] = []
            for n in order:
                (gone if skip(n) else rest).append(n)
            order = rest
        if scores is None:
            if skip is not None:
                skipped[group] = gone[:cap]
            return order[:cap]

        def passes(node) -> bool:
            floor = floor_for(kind_of(node), group, floors, n_tokens, section_of(node), short_max_tokens)
            value = scores.get(node)
            return floor is None or (value is not None and value >= floor)

        by_rank = (lambda n: -(scores[n] if scores.get(n) is not None else -1.0)) if by_score else None   # a stable sort: an equal score keeps the native order
        alive = [node for node in order if passes(node)]
        if by_rank and group != "sessions":
            alive.sort(key=by_rank)              # by the score of the reranker, the greater first; an equal score — as they stood
        if skip is not None:
            left = [n for n in gone if passes(n)]
            if by_rank and group != "sessions":
                left.sort(key=by_rank)
            skipped[group] = left[:cap]
        if not per_folder or group != "results" or path_of is None:
            return alive[:cap]
        kept: list[str] = []
        used: dict[str, int] = {}
        for node in alive:
            if len(kept) >= cap:
                break
            folder = folder_of(path_of(node)) if kind_of(node) in DOC_KINDS else None
            if folder is not None:
                if used.get(folder, 0) >= per_folder:
                    continue
                used[folder] = used.get(folder, 0) + 1
            kept.append(node)
        return kept

    out = {"seeds": cut(content["seeds"], "seeds"), "results": cut(content["results"], "results"),
           "sessions": cut(sessions, "sessions")}
    if skip is not None:
        out["skipped"] = skipped
    return out


class RelevanceFilter:
    """The floor on one recall: scores the pool with the reranker, then ``select``.

    ``config`` — the result of load_config (default: the file of overrides or the defaults); ``scorer`` —
    anything with ``score(query, texts) -> list[float]`` (default: Reranker); ``log`` — a logger; ``cloud`` — the
    consent of the caller for the default scorer (None — LIM_GRAPH_CLOUD)."""

    def __init__(self, config: dict | None = None, scorer=None, log=None, cloud=None):
        self.cfg = config if config is not None else load_config()
        self.log = log if log is not None else logging.getLogger("lim-graph.relevance")
        self.scorer = scorer if scorer is not None else Reranker.from_config(self.cfg, cloud)
        for w in self.cfg.get("warnings") or []:
            self.log.warning("lim-graph: %s", w)

    @property
    def floors(self) -> dict:
        return dict(self.cfg.get("floors") or DEFAULT_FLOORS)

    @property
    def floors_cloud(self) -> dict:
        """The floors of the cloud reranker (``floors_cloud`` of the configuration — the cloud scores on another scale);
        a configuration without the set keeps the local floors."""
        v = self.cfg.get("floors_cloud")
        return {**self.floors, **v} if isinstance(v, dict) else self.floors

    def _floors_of(self, scorer) -> dict:
        """The active set: the cloud one when the scorer says the cloud answered (``Reranker.used``), else the local one.
        A scorer without ``used`` (a stand-in) gets the local set."""
        return self.floors_cloud if getattr(scorer, "used", None) == CLOUD else self.floors

    def _attach_note(self, out: dict) -> None:
        """The note of the fallback (``Reranker.note``), once per recall: in the output (``note``; not ``warning`` — the
        output is filtered, by the local reranker) and in the log. The caller takes it from the output where it needs it:
        Service.recall puts it among its notes, limgraph.docs.lookup into its JSON."""
        note = getattr(self.scorer, "note", None)
        if not isinstance(note, str) or not note:
            return
        out["note"] = note
        self.log.warning("lim-graph: %s", note)

    @property
    def markers(self) -> dict:
        return {k: list(v) for k, v in (self.cfg.get("markers") or DEFAULT_MARKERS).items()}

    @property
    def short_max_tokens(self) -> int:
        """Words of a short question (``floor_for``); the default when the configuration has no valid number."""
        return _count(self.cfg.get("short_max_tokens"), DEFAULT_SHORT_MAX_TOKENS)

    @property
    def per_folder(self) -> int:
        """Documents of one folder in the results, at most (0 — off)."""
        return _count(self.cfg.get("per_folder"), DEFAULT_PER_FOLDER)

    @property
    def synonyms(self) -> dict:
        """{term: [synonyms]} of the override file — for the expanded question the caller builds (limgraph.docs)."""
        v = self.cfg.get("synonyms")
        return {k: list(x) for k, x in (v if isinstance(v, dict) else DEFAULT_SYNONYMS).items()}

    @property
    def sections(self) -> dict | None:
        """{section: [collections]} of the override file; None — limgraph.docs.SECTIONS."""
        v = self.cfg.get("sections")
        return v if isinstance(v, dict) and v else None

    @property
    def gate(self) -> bool:
        """Is the gate of core.not_a_question on?"""
        return self.cfg.get("gate", True) is not False

    @property
    def own_words(self) -> tuple:
        """The words of the installation that make a text a question to the memory (core.not_a_question)."""
        return tuple(self.cfg.get("own_words") or ())

    @property
    def chunk_sections(self) -> list:
        """The sections (limgraph.docs.SECTIONS) whose long documents the reranker reads by the chunk of the vector
        search (limgraph.docs.texts); the default when the configuration has no valid list."""
        v = self.cfg.get("chunk_sections")
        return list(v) if isinstance(v, list) else list(DEFAULT_CHUNK_SECTIONS)

    def apply(self, query: str, pools: dict, kind_of, text_of, caps: dict, variants=None, *, per_folder=None,
              path_of=None, n_tokens=None, section=None, skip=None, by_score=False) -> dict:
        """Returns the lists of ``select`` plus status ("on" | "off" | "unavailable"), floors (applied; empty when
        nothing was applied), relevance ({node: score rounded to 3 | None} for every shown node) and warning.

        ``variants`` — the question and its expanded forms (strings; a single string is one variant): every
        document of the pool is scored with every variant, a document keeps the maximum. ``per_folder`` —
        None: the configuration (default 2); 0: off; acts only together with ``path_of`` (node →
        ``qmd://<collection>/<path>``; the id of a graph document ``doc:<collection>/<path>`` fits as is).
        ``section`` — the section of the documents: a name for the whole pool or a function of a node; together
        with ``n_tokens`` (default: the words of ``query``) at most ``short_max_tokens`` the documents of the
        section ``notes`` get the floor ``qmd_short``. Without the section nothing changes.
        ``skip`` and ``by_score`` — as in ``select``: the retired records leave before the cut (the output holds
        them in ``skipped``, with their scores in ``relevance``), the seeds and the results go out by the score.
        The reranker is asked through ``self.scorer``: a cloud-capable one (Reranker with a model) starts every call from
        its primary (``reset``) and the floors are the set of the reranker that actually answered — ``floors_cloud`` for
        the cloud, ``floors`` for the local service (a fallback, a stand-in); with a fallback the output carries one
        ``note`` (never ``warning``: the output is filtered, by the local reranker)."""
        reset = getattr(self.scorer, "reset", None)
        if callable(reset):
            reset()                     # a cloud-capable reranker: every recall starts with its primary, the fallback holds inside one recall
        floors = self.floors   # nobody has answered yet: the local set — the set of the reranker that answers is taken after the scoring (an empty pool shows this one, not floors_cloud)
        per_folder = self.per_folder if per_folder is None else per_folder
        n_tokens = count_tokens(query) if n_tokens is None else n_tokens
        out = select(pools, kind_of, None, floors, caps, skip=skip)      # the native cut: the answer whenever nothing is filtered (the retired still leave)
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
            texts = [text_of(n) for n in need]
            scores: dict = {}
            for variant in query_variants(query, variants):    # every variant against every document of the pool: the maximum is over the whole pool
                values = self.scorer.score(variant, texts)
                if len(values) != len(need) or any(
                        isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in values):
                    raise RerankUnavailable(f"scores {len(values)} of {len(need)}")
                for node, value in zip(need, values):
                    if node not in scores or value > scores[node]:
                        scores[node] = value
        except Exception as e:  # noqa: BLE001 — RerankUnavailable and anything else the scorer raised: the output goes out unfiltered, never a traceback
            detail = str(e) if isinstance(e, RerankUnavailable) else f"{type(e).__name__}: {e}"
            message = f"relevance not assessed: the reranker is unavailable ({detail}) — candidates go out unfiltered in native order"
            self.log.warning("lim-graph: %s", message)
            out.update(status=STATUS_UNAVAILABLE, floors={}, warning=message,
                       relevance={n: None for n in out["seeds"] + out["results"] + out["sessions"]})
            return out
        floors = self._floors_of(self.scorer)                  # the set of the reranker that actually answered
        out = select(pools, kind_of, scores, floors, caps, per_folder=per_folder, path_of=path_of,
                     n_tokens=n_tokens, section=section, short_max_tokens=self.short_max_tokens, skip=skip, by_score=by_score)
        shown = out["seeds"] + out["results"] + out["sessions"]
        left = sum((out.get("skipped") or {}).values(), [])     # the retired records that would have passed: reported apart, with their scores
        out.update(status=STATUS_ON, floors=floors, warning=None,
                   relevance={n: (None if n not in scores else round(scores[n], 3)) for n in shown + left})
        self._attach_note(out)
        return out
