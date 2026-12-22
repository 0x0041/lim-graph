"""The adapter for the embeddings of qmd: OpenRouter behind an OpenAI-compatible endpoint on 127.0.0.1 that answers with the
model id the client asked for.

Why: qmd 2.9.0 names a remote embedder as ``http://<host>:<port>/v1#<model-id>`` and checks after every answer that
``body.model`` equals that id (``dist/remote-embed.js``). OpenRouter names the model as the provider that served the request
names it («Qwen/Qwen3-Embedding-8B» from one provider, «qwen/qwen3-embedding-8b» from another), so the check fails by chance
and ``qmd embed -f`` stops with «Invalid remote embedding response». The adapter makes the check hold: it forwards the
request to https://openrouter.ai/api/v1/embeddings with the key of the environment and rewrites one field of the answer,
``model``, to the id the client sent; the rest of the answer passes as is.

Large requests: a batch of qmd with long pieces may take longer than qmd waits, while a batch of short ones takes a few
seconds. So a request is cut into sub-batches of whole inputs — at most ``SUB_MAX_INPUTS`` inputs and ``SUB_MAX_CHARS``
characters each — that go upstream in parallel under the same semaphore and are joined back by index in the order of the
input; a sub-batch is repeated by the common rules, and its failure is a 502 naming the sub-batch and its size. One input
longer than ``INPUT_MAX_CHARS`` is vectorised from its beginning: the cut is the end of a sentence or a paragraph nearest
before the limit, never a bare number of characters (``textcut.cut``).

Surface: ``POST /v1/embeddings`` (the JSON of the client: ``model``, ``input``, ``encoding_format``, ``dimensions``; up to
``MAX_BODY`` bytes) and ``GET /health`` → ``{"ok": true}``; any other path is 404. One call goes upstream at most
``len(RETRY_DELAYS) + 1`` times: 429, 5xx, a network error or a timeout are repeated after a pause of 2 seconds — only
when the failed attempt was fast (``RETRY_FAST``, 3 seconds); the worst case, 3 + 2 + ``UPSTREAM_TIMEOUT`` = 28 seconds,
leaves a margin to the window of qmd (30), and a call never waits for a place past that window. A failure is HTTP 502 with
a short text (no key, no upstream headers). The key (``limgraph.secrets.api_key``) travels in the outbound ``Authorization``
header only — to https or to this machine alone (``relevance._key_address_ok``: any other address is 502 without a request),
and a redirect of the upstream is never followed (``relevance._NoRedirect``: a 3xx is 502 without a repeat). At most
``MAX_INFLIGHT`` upstream calls run at once (the setting ``embed_proxy_concurrency``); a call that finds no place within
``QUEUE_WAIT`` fails like a network error. The log carries codes and counters — never a body, never the key. The server
listens on 127.0.0.1 without an authorization of its own: any process of the machine may use it, and pays with your key.

The server is a daemon thread started by ``register(ctx)`` of the plugin when the cloud is allowed (the setting ``cloud``, off by
default) and the key is known, and stopped on unload; a port
that cannot be bound is one note in the log, never a failure of the plugin.

Known bound: qmd gives one request 30 seconds and reads at most 8 MB of an answer (``dist/remote-http.js``:
``TIMEOUT_MS``, ``MAX_RESPONSE_BYTES`` — 64 inputs × 4096 floats fit); a slower upstream is abandoned by qmd whatever the
adapter does — the limits above are chosen so that one sub-batch answers well inside that window.

Standard library only.
"""
from __future__ import annotations

import atexit
import concurrent.futures
import http.client
import json
import logging
import re
import socket
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable

from . import VERSION
from . import relevance, secrets

log = logging.getLogger("limgraph.embed_proxy")

DEFAULT_PORT = 8199
HOST = "127.0.0.1"
PATH_EMBEDDINGS = "/v1/embeddings"
PATH_HEALTH = "/health"
UPSTREAM_URL = "https://openrouter.ai/api/v1/embeddings"
KEY_NAME = "OPENROUTER_API_KEY"
CLIENT_WINDOW = 30.0                       # seconds qmd gives one request (dist/remote-http.js: TIMEOUT_MS)
UPSTREAM_TIMEOUT = 23.0                    # seconds per upstream call: 3 + 2 + 23 = 28 s, a margin to the window of qmd
RETRY_DELAYS: tuple = (2.0,)               # the pause before the second (and last) attempt
RETRY_FAST = 3.0                           # an attempt that failed slower than this is not repeated: RETRY_FAST + pause + timeout = 28 s
RETRY_STATUSES = frozenset([429, *range(500, 600)])
PROVIDER_ORDER: tuple = ()                 # empty: the router picks the provider by itself. One name (the setting
                                           # ``embed_provider_order``) pins it: a stable vector, see the README
MAX_INFLIGHT = 24                          # upstream calls at once (the setting ``embed_proxy_concurrency``): a measurement asks
                                           # from several threads, two or three calls each at the same moment
QUEUE_WAIT = 10.0                          # seconds a call waits for a free place, then it is a failure — never past the window
SUB_MAX_INPUTS = 16                        # inputs of one sub-batch (qmd sends up to 64)
SUB_MAX_CHARS = 64_000                     # characters of one sub-batch: small enough to answer inside the window even on a slow day
INPUT_MAX_CHARS = 16_000                   # a longer input is vectorised from its beginning up to this guide, cut at a sentence or a paragraph end
MAX_BODY = 8 * 1024 * 1024                 # the request of the client: up to 8 MB
MAX_UPSTREAM_BODY = 64 * 1024 * 1024       # the answer of the upstream: anything larger is invalid
MAX_ERROR_BODY = 64 * 1024                 # how much of an upstream error body is read for its message
MAX_MESSAGE = 200                          # the excerpt of the upstream message in a 502
FORWARDED_FIELDS = ("model", "input", "encoding_format", "dimensions")
_CHUNK = 64 * 1024
# The rules of a good cut live in ``textcut`` (one code with the semantic chunks of the documents, ``chunks``); the
# names of this module stay where the adapter and its tests use them.
from .textcut import ABBREV as _ABBREV  # noqa: E402
from .textcut import CLOSERS as _CLOSERS  # noqa: E402
from .textcut import NUMBER as _NUMBER  # noqa: E402
from .textcut import OPENERS as _OPENERS  # noqa: E402
from .textcut import SENTENCE as _SENTENCE  # noqa: E402
from .textcut import SPACES as _SPACES  # noqa: E402
from .textcut import cut, cut as _cut  # noqa: E402
from .textcut import pairs as _pairs  # noqa: E402
from .textcut import period_is_abbreviation as _period_is_abbreviation  # noqa: E402
from .textcut import token_start as _token_start  # noqa: E402
from .textcut import word_ends_cleanly as _word_ends_cleanly  # noqa: E402


def _error(message: str) -> bytes:
    return json.dumps({"error": {"message": message, "type": "embed_proxy"}}, ensure_ascii=False).encode("utf-8")


def _dump(answer: dict) -> bytes:
    return json.dumps(answer, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _scrub(text: str, secret: str) -> str:
    """``text`` without the value of the key — for every line the adapter writes out."""
    return text.replace(secret, "***") if secret and secret in text else text


def _whole(value, default: int, lowest: int = 0) -> int:
    """A whole number from the settings (``embed_proxy_port``, ``embed_proxy_concurrency``) not below ``lowest``; ``default``
    when the setting is absent or is not such a number."""
    try:
        number = int(value) if value is not None and str(value).strip() else default
    except (TypeError, ValueError):
        return default
    return number if lowest <= number <= 65535 else default


def _port(value) -> int:
    """The port behind the setting ``embed_proxy_port``: a whole number 0-65535 (0 — any free port), else ``DEFAULT_PORT``."""
    return _whole(value, DEFAULT_PORT)


def _inflight(value) -> int:
    """The places behind the setting ``embed_proxy_concurrency``: a whole number 1-65535, else ``MAX_INFLIGHT``."""
    return _whole(value, MAX_INFLIGHT, lowest=1)


class _Network(Exception):
    """A call that never got an HTTP status: a refused connection, a timeout, a broken answer line, no free place."""


class _Handler(BaseHTTPRequestHandler):
    """The routes of the adapter. The body of the client is read in chunks up to ``Content-Length``; an answer that goes
    out before the body was read closes the connection — the unread bytes are not the next request."""

    protocol_version = "HTTP/1.1"                # keep-alive: qmd sends many requests over one connection
    server_version = "lim-graph-embed-proxy/" + VERSION
    sys_version = ""                             # the version of Python is not the business of the client
    timeout = 60                                 # a stalled client does not hold its thread forever

    @property
    def proxy(self) -> "EmbedProxy":
        return self.server.proxy  # type: ignore[attr-defined]  # set by EmbedProxy.start()

    def log_message(self, format, *args):  # noqa: A002 — the signature of the base class
        """The base class prints the request line to stderr; the adapter writes its own line (codes and counters)."""

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == PATH_HEALTH:
            self._send(200, b'{"ok": true}')
        elif path == PATH_EMBEDDINGS:
            self._deny(405, "method not allowed", allow="POST")
        else:
            self._deny(404, "not found")

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        if path != PATH_EMBEDDINGS:
            if path == PATH_HEALTH:              # the body of a foreign path is not read
                self._deny(405, "method not allowed", allow="GET")
            else:
                self._deny(404, "not found")
            return
        length = self._content_length()
        if length is None:
            self._deny(411, "content-length required")
            return
        if length > MAX_BODY:
            self._deny(413, "request too large")
            return
        started = time.monotonic()
        try:
            raw = self._read_exact(length)
        except (OSError, ValueError):
            # The client went away or sent less than it announced: nobody to answer. What is left of its bytes is not a
            # request — the connection goes, it is not kept alive for a line made of them.
            self.close_connection = True
            return
        status, body, _attempts = self.proxy.embed(raw)
        self._send(status, body, started=started)

    def _content_length(self):
        if self.headers.get("Transfer-Encoding"):
            return None
        value = (self.headers.get("Content-Length") or "").strip()
        return int(value) if value.isdigit() else None

    def _read_exact(self, length: int) -> bytes:
        parts, left = [], length
        while left > 0:
            chunk = self.rfile.read(min(_CHUNK, left))
            if not chunk:
                raise ValueError("incomplete body")
            parts.append(chunk)
            left -= len(chunk)
        return b"".join(parts)

    def _deny(self, status: int, message: str, allow: "str | None" = None) -> None:
        self._send(status, _error(message), close=True, allow=allow)

    def _send(self, status: int, body: bytes, close: bool = False, started: "float | None" = None,
              allow: "str | None" = None) -> None:
        self.proxy.note(status, started)
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            if allow:
                self.send_header("Allow", allow)
            if close:
                self.send_header("Connection", "close")
                self.close_connection = True
            self.end_headers()
            for i in range(0, len(body), _CHUNK):
                self.wfile.write(body[i:i + _CHUNK])
        except OSError:
            self.close_connection = True          # the client closed its side: nothing to do


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 16
    proxy: "EmbedProxy" = None


class EmbedProxy:
    """One server on ``host:port`` (``port=0`` — any free port, the tests). ``key_fn`` gives the key at call time;
    ``upstream``, ``timeout``, ``retry_delays``, ``retry_fast``, ``max_inflight``, ``queue_wait``, ``sub_max_inputs``,
    ``sub_max_chars``, ``input_max_chars`` and ``sleep_fn`` are the seams of the tests. ``start`` and ``stop`` are
    idempotent; ``start`` returns ``False`` (one note in the log, no exception) when the port cannot be bound."""

    def __init__(self, port: int = DEFAULT_PORT, *, host: str = HOST, upstream: str = UPSTREAM_URL,
                 key_fn: "Callable[[], str] | None" = None, key_name: str = KEY_NAME,
                 timeout: float = UPSTREAM_TIMEOUT, retry_delays: tuple = RETRY_DELAYS, retry_fast: float = RETRY_FAST,
                 max_inflight: int = MAX_INFLIGHT, queue_wait: float = QUEUE_WAIT,
                 sub_max_inputs: int = SUB_MAX_INPUTS, sub_max_chars: int = SUB_MAX_CHARS,
                 input_max_chars: int = INPUT_MAX_CHARS, sleep_fn: "Callable[[float], None]" = time.sleep,
                 provider_order: "tuple | None" = PROVIDER_ORDER, cloud=None) -> None:
        self.host, self.port, self.upstream = host, _port(port), upstream
        self.key_name = key_name
        self.key_fn = key_fn or (lambda: secrets.api_key(key_name, cloud))
        self.provider_order = tuple(provider_order or ())      # empty — the choice of the provider stays with the router
        self.timeout, self.retry_delays, self.retry_fast = float(timeout), tuple(retry_delays), float(retry_fast)
        self.max_inflight, self.queue_wait = _inflight(max_inflight), float(queue_wait)
        self.sub_max_inputs = max(1, _whole(sub_max_inputs, SUB_MAX_INPUTS, lowest=1))
        self.sub_max_chars = max(1, int(sub_max_chars))
        self.input_max_chars = max(1, int(input_max_chars))
        self._sleep = sleep_fn
        self._gate = threading.BoundedSemaphore(self.max_inflight)   # the upstream calls at once
        self.inflight = 0
        self._server = None
        self._thread = None
        self._lock = threading.Lock()
        self.counters = {"requests": 0, "ok": 0, "retries": 0, "errors": 0, "rewritten": 0, "sub_batches": 0, "truncated": 0}

    @property
    def running(self) -> bool:
        return self._server is not None

    def url(self) -> str:
        """What goes into ``embed`` of the qmd config: ``http://127.0.0.1:<port>/v1`` (the model id follows after ``#``)."""
        return "http://%s:%d/v1" % (self.host, self.port)

    def start(self) -> bool:
        with self._lock:
            if self._server is not None:
                return True
            try:
                server = _Server((self.host, self.port), _Handler)
            except OSError as e:
                log.warning("embed_proxy: port %d on %s is busy or not bindable (%s) — the adapter is not started; "
                            "qmd gets no cloud embeddings through it", self.port, self.host,
                            e.strerror or ("errno %d" % (e.errno or 0)))
                return False
            server.proxy = self
            self.port = server.server_address[1]
            self._server = server
            self._thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.5},
                                            name="lim-graph-embed-proxy", daemon=True)
            self._thread.start()
            atexit.register(self._stop_at_exit)
        log.info("embed_proxy: listening on %s:%d -> %s", self.host, self.port, self.upstream)
        return True

    def stop(self) -> None:
        """Stop the server and free the port; nothing when it is not running."""
        with self._lock:
            server, thread, self._server, self._thread = self._server, self._thread, None, None
            counters = dict(self.counters)
        if server is None:
            return
        mine = thread is threading.current_thread()
        if not mine:
            server.shutdown()                    # returns when serve_forever has left its loop (within poll_interval)
        server.server_close()
        if thread is not None and not mine:
            thread.join(timeout=5)
        log.info("embed_proxy: stopped on %s:%d (requests=%d ok=%d retries=%d errors=%d rewritten=%d)",
                 self.host, self.port, counters["requests"], counters["ok"], counters["retries"],
                 counters["errors"], counters["rewritten"])

    def _stop_at_exit(self) -> None:
        try:
            self.stop()
        except Exception:  # noqa: BLE001 — an exit hook never raises
            pass

    def note(self, status: int, started: "float | None" = None) -> None:
        """A finished request: codes and counters only (never a body, never the key)."""
        with self._lock:
            self.counters["requests"] += 1
            if status == 200:
                self.counters["ok"] += 1
            elif status >= 500:
                self.counters["errors"] += 1
            counters = dict(self.counters)
        log.debug("embed_proxy: -> %d (%s ms)", status,
                  "%d" % ((time.monotonic() - started) * 1000) if started is not None else "-")
        if status == 200 and counters["ok"] % 100 == 0:
            log.info("embed_proxy: ok=%(ok)d retries=%(retries)d errors=%(errors)d rewritten=%(rewritten)d "
                     "sub_batches=%(sub_batches)d truncated=%(truncated)d", counters)

    def _bump(self, name: str, by: int = 1) -> None:
        with self._lock:
            self.counters[name] += by

    def _split(self, texts: list) -> list:
        """The sub-batches of a request: contiguous slices of whole inputs (the text of an input is never cut here — qmd
        has cut the documents itself), at most ``sub_max_inputs`` inputs and ``sub_max_chars`` characters each; an input
        that is long alone makes a sub-batch of its own."""
        subs, start, chars = [], 0, 0
        for i, text in enumerate(texts):
            if i > start and (i - start >= self.sub_max_inputs or chars + len(text) > self.sub_max_chars):
                subs.append((start, i))
                start, chars = i, 0
            chars += len(text)
        subs.append((start, len(texts)))
        return subs

    def embed(self, raw: bytes) -> "tuple[int, bytes, int]":
        """The way of one request: the JSON of the client → whole inputs (a long one cut at a sentence end) → sub-batches
        upstream in parallel → one answer with ``model`` rewritten and ``data`` in the order of the input. Returns the
        status for the client, its body and the number of upstream attempts."""
        try:
            payload = json.loads(raw)
        except ValueError:
            return 400, _error("invalid JSON"), 0
        if not isinstance(payload, dict):
            return 400, _error("a JSON object is expected"), 0
        model = payload.get("model")
        if not isinstance(model, str) or not model.strip():
            return 400, _error("model is required"), 0
        inputs = payload.get("input")
        if isinstance(inputs, str):
            inputs = [inputs]
        if not isinstance(inputs, list) or not inputs or not all(isinstance(t, str) for t in inputs):
            return 400, _error("input must be a string or a list of strings"), 0
        texts = []
        for text in inputs:
            if len(text) > self.input_max_chars:
                text = _cut(text, self.input_max_chars)
                self._bump("truncated")
            texts.append(text)
        key = (self.key_fn() or "").strip()
        if not key:
            return 502, _error("no api key: %s is not set" % self.key_name), 0
        if not relevance._key_address_ok(self.upstream):
            # The key goes over https, or to this machine over http — never to a public host in the clear; the check
            # is the one of the embeddings and the reranker of the plugin, made before any request.
            return 502, _error("the key does not go to the upstream: https or a local server only"), 0
        rest = {name: payload[name] for name in ("model", "encoding_format", "dimensions") if name in payload}
        if self.provider_order:
            # One provider, no fallback: the answers of different providers are not the same vector for one text, and a
            # question vectorised by another provider reorders the candidates on the brink of the top.
            rest["provider"] = {"order": list(self.provider_order[:1]), "allow_fallbacks": False}
        subs = self._split(texts)
        if len(subs) == 1:
            status, answer, attempts = self._upstream({**rest, "input": texts}, model, key)
            return status, _dump(answer) if status == 200 else _error(str(answer)), attempts
        self._bump("sub_batches", len(subs) - 1)
        results = [None] * len(subs)
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(len(subs), self.max_inflight),
                                                   thread_name_prefix="lim-graph-embed-sub") as pool:
            futures = [pool.submit(self._upstream, {**rest, "input": texts[a:b]}, model, key) for a, b in subs]
            for i, future in enumerate(futures):
                try:
                    results[i] = future.result()
                except Exception as e:  # noqa: BLE001 — a failure of a worker is a failure of the request, never a traceback to the client
                    results[i] = (502, "upstream failed: %s" % type(e).__name__, 0)
        attempts = sum(r[2] for r in results)
        for i, (status, answer, _n) in enumerate(results):
            if status != 200:
                a, b = subs[i]
                size = "%d inputs, %d chars" % (b - a, sum(len(t) for t in texts[a:b]))
                return 502, _error("sub-batch %d of %d (%s): %s" % (i + 1, len(subs), size, answer)), attempts
        merged, data, usage = None, [], {}
        for (a, b), (_status, answer, _n) in zip(subs, results):
            if merged is None:
                merged = {name: value for name, value in answer.items() if name not in ("data", "usage")}
            for local, item in enumerate(answer["data"]):
                item["index"] = a + local             # the place in the request, in the order of the input
                data.append(item)
            for name, value in (answer.get("usage") or {}).items():
                if isinstance(value, int) and not isinstance(value, bool):
                    usage[name] = usage.get(name, 0) + value
        merged.update(data=data, model=model)
        if usage:
            merged["usage"] = usage
        return 200, _dump(merged), attempts

    def _again(self, attempt: int, begun: float) -> bool:
        """May the failed attempt be repeated? Attempts are limited, and a failure that took ``retry_fast`` or more — the
        wait for a place included — has spent the window of qmd: nobody is waiting for a second answer."""
        return attempt < len(self.retry_delays) and time.monotonic() - begun < self.retry_fast

    def _attempt(self, data: bytes, key: str, deadline: float) -> "tuple[int, bytes]":
        """One upstream call under the gate: at most ``max_inflight`` run at once; a call never waits for a place longer than
        ``queue_wait`` nor past the ``deadline`` of its request — then it fails like a network error (and is repeated by the
        common rules when it was fast)."""
        wait = min(self.queue_wait, deadline - time.monotonic())
        if not self._gate.acquire(timeout=max(0.0, wait)):
            raise _Network("busy: %d upstream calls in flight" % self.inflight)
        try:
            with self._lock:
                self.inflight += 1
            return self._call(data, key)
        finally:
            with self._lock:
                self.inflight -= 1
            self._gate.release()

    def _upstream(self, body: dict, model: str, key: str) -> "tuple[int, object, int]":
        """The attempts against the upstream for one sub-batch: (200, the parsed answer with ``model`` rewritten and
        ``data`` ordered by index, attempts) or (502, the reason, attempts)."""
        data = _dump(body)
        delays = self.retry_delays
        begun, attempts = time.monotonic(), 0
        deadline = begun + CLIENT_WINDOW                # the window of qmd: the waits for a place are inside it
        for attempt in range(len(delays) + 1):
            attempts += 1
            try:
                status, raw = self._attempt(data, key, deadline)
            except _Network as e:
                if self._again(attempt, begun):
                    self._bump("retries")
                    self._sleep(delays[attempt])
                    continue
                return 502, str(e), attempts
            if status in RETRY_STATUSES and self._again(attempt, begun):
                self._bump("retries")
                self._sleep(delays[attempt])
                continue
            break
        if status != 200:
            return 502, self._upstream_error(status, raw, key), attempts
        try:
            parsed = json.loads(raw)
        except ValueError:
            return 502, "invalid upstream answer: not JSON", attempts
        items = parsed.get("data") if isinstance(parsed, dict) else None
        wanted = len(body["input"])
        if (not isinstance(items, list) or len(items) != wanted
                or not all(isinstance(item, dict) and isinstance(item.get("embedding"), list) and item["embedding"]
                           for item in items)):
            return 502, "invalid upstream answer: %s vectors of %d" % (
                len(items) if isinstance(items, list) else "-", wanted), attempts
        indexes = [item.get("index") for item in items]
        if (all(isinstance(x, int) and not isinstance(x, bool) for x in indexes)
                and sorted(indexes) == list(range(wanted))):
            items.sort(key=lambda item: item["index"])    # the place of every vector is its index, as the contract says
        if parsed.get("model") != model:
            self._bump("rewritten")
        parsed["model"] = model                   # the one field qmd checks (dist/remote-embed.js)
        return 200, parsed, attempts

    def _call(self, data: bytes, key: str) -> "tuple[int, bytes]":
        """One attempt against the upstream: (status, body) for any HTTP status; ``_Network`` when there is no status.
        Opened without the redirect handler of urllib: a 3xx would carry the Authorization header to the address of
        ``Location`` — here it is an HTTPError like any other status, answered with a 502 and not repeated."""
        request = urllib.request.Request(self.upstream, data=data, method="POST", headers={
            "Authorization": "Bearer " + key,
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "lim-graph-embed-proxy/" + VERSION,
        })
        opener = urllib.request.build_opener(relevance._NoRedirect)
        try:
            with opener.open(request, timeout=self.timeout) as response:
                body = response.read(MAX_UPSTREAM_BODY + 1)
            if len(body) > MAX_UPSTREAM_BODY:
                raise _Network("upstream answer exceeds %d MB" % (MAX_UPSTREAM_BODY // (1024 * 1024)))
            return response.status, body
        except urllib.error.HTTPError as e:
            body = e.read(MAX_ERROR_BODY)
            e.close()                            # the error holds an open socket file
            return e.code, body
        except urllib.error.URLError as e:
            if isinstance(e.reason, (socket.timeout, TimeoutError)):
                raise _Network("upstream timeout after %d s" % self.timeout) from None
            raise _Network("upstream unreachable: %s" % _scrub(str(e.reason) or type(e).__name__, key)) from None
        except (socket.timeout, TimeoutError):
            raise _Network("upstream timeout after %d s" % self.timeout) from None
        except (http.client.HTTPException, OSError, ValueError) as e:
            raise _Network("upstream failed: %s" % type(e).__name__) from None

    @staticmethod
    def _upstream_error(status: int, raw: bytes, key: str) -> str:
        """``upstream status <code>`` plus a short excerpt of the message of the upstream (without the key)."""
        text = "upstream status %d" % status
        if 300 <= status < 400:
            text += " (a redirect is not followed: the key stays on its address)"
        try:
            error = json.loads(raw).get("error")
            message = error.get("message") if isinstance(error, dict) else error
            if isinstance(message, str) and message.strip():
                text += ": " + _scrub(message.strip(), key)[:MAX_MESSAGE]
        except (ValueError, AttributeError):
            pass
        return text


_PROXY: "EmbedProxy | None" = None
_PROXY_LOCK = threading.Lock()


def start(port=None, *, key_name: str = KEY_NAME, max_inflight=MAX_INFLIGHT, provider_order=PROVIDER_ORDER, cloud=None) -> bool:
    """Start the one adapter of the process on 127.0.0.1:<port> (the setting ``embed_proxy_port``, 8199 by default) with
    ``max_inflight`` upstream calls at once (the setting ``embed_proxy_concurrency``, 24 by default); ``True`` when it
    listens, ``False`` after one note in the log. A running adapter is left as it is. ``cloud`` — the consent of the caller
    (None — LIM_GRAPH_CLOUD): without it nothing is started."""
    global _PROXY
    if not secrets.cloud_allowed(cloud):
        return False
    with _PROXY_LOCK:
        if _PROXY is not None and _PROXY.running:
            return True
        proxy = EmbedProxy(port, key_name=key_name, max_inflight=max_inflight, provider_order=provider_order, cloud=cloud)
        _PROXY = proxy
    return proxy.start()


def stop() -> None:
    """Stop the adapter of the process (the unload of the plugin); nothing when it is not running."""
    global _PROXY
    with _PROXY_LOCK:
        proxy, _PROXY = _PROXY, None
    if proxy is not None:
        proxy.stop()


def running() -> bool:
    """Whether the adapter of the process listens now."""
    return _PROXY is not None and _PROXY.running


cut = _cut

__all__ = ["EmbedProxy", "start", "stop", "running", "cut", "DEFAULT_PORT", "PATH_EMBEDDINGS", "PATH_HEALTH", "MAX_BODY",
           "UPSTREAM_URL", "KEY_NAME", "UPSTREAM_TIMEOUT", "RETRY_DELAYS", "RETRY_FAST", "MAX_INFLIGHT", "QUEUE_WAIT",
           "CLIENT_WINDOW", "SUB_MAX_INPUTS", "SUB_MAX_CHARS", "INPUT_MAX_CHARS"]
