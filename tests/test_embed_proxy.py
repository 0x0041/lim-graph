"""Tests of limgraph/embed_proxy.py — the adapter that puts the embeddings of OpenRouter behind 127.0.0.1 for qmd — against a
stub upstream (an HTTP server in a thread that plays OpenRouter). Standard library only: the real OpenRouter is never called,
no key of the environment is read (the key is a stub function); the plugin is registered with a stub Service, the real graph
database is not touched.

Run: cd tests && python3 -m unittest test_embed_proxy
"""
from __future__ import annotations

import http.client
import http.server
import importlib.util
import io
import json
import logging
import socket
import os
import socket
import sys
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from limgraph import embed_proxy, relevance  # noqa: E402

KEY = "STUB-BEARER-TOKEN-7f3a0000"   # the stand-in of the key of the environment: any string would do
MODEL = "qwen/qwen3-embedding-8b"
MARK = "INPUT-MARKER-7f3a"           # the text of an input: it must not appear in the log either
LOG = logging.getLogger("limgraph.embed_proxy")


class _Upstream(http.server.BaseHTTPRequestHandler):
    """The stub of OpenRouter: one vector per input (a function of the text, so the order of the answer is checkable), the
    items of a batch listed in the reverse order (the adapter orders them by index). ``scene`` selects the behaviour, an
    input starting with ``BAD`` gets 503, with ``SLOW`` — a long pause; ``calls`` records every call (path, authorization,
    body); ``inflight`` / ``max_inflight`` count the calls served at once, ``entered`` is set by the first call."""

    scene = "ok"          # ok | flaky | down | bad_request | garbage | redirect
    fail_left = 1         # flaky: how many calls still answer 503
    delay = 0.0           # seconds before the answer
    barrier = None        # the calls wait for each other here (a serial proxy would break it)
    location = None       # redirect: the value of Location
    entered = None        # an Event set by the first call
    calls = []
    inflight = 0
    max_inflight = 0
    lock = threading.Lock()

    def log_message(self, format, *args):  # noqa: A002
        pass

    @staticmethod
    def vector(text: str) -> list:
        return [float(len(text)), float(sum(ord(c) for c in text) % 97)]

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        with _Upstream.lock:
            _Upstream.calls.append((self.path, self.headers.get("Authorization"), raw))
            n = len(_Upstream.calls)
            _Upstream.inflight += 1
            _Upstream.max_inflight = max(_Upstream.max_inflight, _Upstream.inflight)
        if _Upstream.entered is not None:
            _Upstream.entered.set()
        try:
            self._play(n, json.loads(raw))
        finally:
            with _Upstream.lock:
                _Upstream.inflight -= 1

    def _play(self, n, body):
        texts = body.get("input") if isinstance(body, dict) else None
        texts = [texts] if isinstance(texts, str) else list(texts or [])
        if _Upstream.barrier is not None:
            try:
                _Upstream.barrier.wait(timeout=5)
            except threading.BrokenBarrierError:
                self._answer(500, {"error": {"message": "barrier broken: the proxy is serial"}})
                return
        if any(t.startswith("SLOW") for t in texts):
            time.sleep(1.5)
        elif _Upstream.delay:
            time.sleep(_Upstream.delay)
        scene = _Upstream.scene
        if scene == "redirect":
            self._answer(302, None, raw=b"", extra={"Location": _Upstream.location or "/"})
        elif any(t.startswith("BAD") for t in texts):
            self._answer(503, {"error": {"message": "overloaded"}}, extra={"x-request-id": "req-upstream-1"})
        elif scene == "down" or (scene == "flaky" and n <= _Upstream.fail_left):
            self._answer(503, {"error": {"message": "overloaded"}}, extra={"x-request-id": "req-upstream-1"})
        elif scene == "bad_request":
            self._answer(400, {"error": {"message": "dimensions not supported by the model"}})
        elif scene == "garbage":
            self._answer(200, None, raw=b"<html>not json</html>")
        else:
            items = [{"object": "embedding", "index": i, "embedding": self.vector(t)} for i, t in enumerate(texts)]
            self._answer(200, {"object": "list", "model": "Qwen/Qwen3-Embedding-8B", "data": items[::-1],
                               "usage": {"prompt_tokens": 3, "total_tokens": 3}})

    def _answer(self, status, payload, raw=None, extra=None):
        body = raw if raw is not None else json.dumps(payload).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            for name, value in (extra or {}).items():
                self.send_header(name, value)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except OSError:
            pass                                  # the proxy gave up (a timeout): nobody is reading


class _Other(http.server.BaseHTTPRequestHandler):
    """The address a redirect would carry the key to: counts what reaches it."""

    requests = []

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        _Other.requests.append((self.path, self.headers.get("Authorization")))
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"{}")

    def log_message(self, *args):
        pass


class _Capture(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.DEBUG)
        self.records = []

    def emit(self, record):
        self.records.append(record)


class _Ctx:
    """What ``register(ctx)`` needs: config reads, tool registrations and the unload hook of Hermes."""

    def __init__(self, settings=None):
        self.settings, self.read, self.tools, self.unloads = settings or {}, [], {}, []

    def get_config(self, key, default=None):
        self.read.append(key)
        return self.settings.get(key, default)

    def register_tool(self, name, toolset, schema, handler, description):
        self.tools[name] = (toolset, schema, handler, description)

    def on_unload(self, fn):
        self.unloads.append(fn)


def _get(port, path):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
    conn.request("GET", path)
    response = conn.getresponse()
    status, headers, body = response.status, dict(response.getheaders()), response.read()
    conn.close()
    return status, headers, body


def _post(port, payload, path="/v1/embeddings"):
    body = payload if isinstance(payload, bytes) else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    conn.request("POST", path, body=body, headers={"Content-Type": "application/json"})
    response = conn.getresponse()
    status, headers, data = response.status, dict(response.getheaders()), response.read()
    conn.close()
    return status, headers, data


def _announce_length(port, length):
    """Send the head of a POST with ``Content-Length: <length>`` and no body at all; read the answer."""
    sock = socket.create_connection(("127.0.0.1", port), timeout=15)
    sock.sendall(("POST /v1/embeddings HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                  "Content-Length: %d\r\n\r\n" % length).encode("ascii"))
    response = http.client.HTTPResponse(sock)
    response.begin()
    body = response.read()
    sock.close()
    return response.status, body


def _free_port() -> int:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


def _serve(handler):
    """A threaded server on a free port with a stub handler; it is closed with the test."""
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True).start()
    return server


def _sent_inputs():
    """The inputs of every upstream call, in the order of the calls."""
    return [json.loads(raw)["input"] for _, _, raw in _Upstream.calls]


def _fake_service(settings=None, **kwargs):
    """A stand-in of ``Service``: only the dict of settings, no graph database. The key of the adapter is a stub variable."""
    return types.SimpleNamespace(s={"api_key_env": "LIM_GRAPH_TEST_KEY", "cloud": True, **{k: v for k, v in (settings or {}).items() if v is not None}})


def _load_plugin():
    """The package of the plugin under its own name (the directory has a hyphen): ``register`` runs as in the gateway."""
    location = HERE.parent
    spec = importlib.util.spec_from_file_location("lim_graph_plugin_under_test", location / "__init__.py",
                                                  submodule_search_locations=[str(location)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module              # the relative imports of the package need the parent in sys.modules
    spec.loader.exec_module(module)
    return module


def _forget_plugin() -> None:
    for name in [n for n in sys.modules if n == "lim_graph_plugin_under_test" or n.startswith("lim_graph_plugin_under_test.")]:
        del sys.modules[name]


class _Base(unittest.TestCase):
    def setUp(self):
        self.capture = _Capture()
        LOG.addHandler(self.capture)
        self.old_level = LOG.level
        LOG.setLevel(logging.DEBUG)

    def tearDown(self):
        LOG.removeHandler(self.capture)
        LOG.setLevel(self.old_level)
        text = "\n".join(record.getMessage() for record in self.capture.records)
        self.assertNotIn(KEY, text)              # the key never reaches the log
        self.assertNotIn(MARK, text)             # the body of a request never reaches the log


class EmbedProxyTests(_Base):
    def setUp(self):
        super().setUp()
        _Upstream.scene, _Upstream.fail_left, _Upstream.delay = "ok", 1, 0.0
        _Upstream.barrier, _Upstream.location, _Upstream.entered = None, None, None
        _Upstream.calls, _Upstream.inflight, _Upstream.max_inflight = [], 0, 0
        self.upstream = _serve(_Upstream)
        self.addCleanup(self.upstream.server_close)
        self.addCleanup(self.upstream.shutdown)
        self.sleeps = []
        self.proxy = self.make()

    def make(self, **seams) -> embed_proxy.EmbedProxy:
        """A started adapter on a free port against the stub upstream; ``seams`` go to the constructor."""
        proxy = embed_proxy.EmbedProxy(
            0, upstream="http://127.0.0.1:%d/api/v1/embeddings" % self.upstream.server_address[1],
            key_fn=lambda: KEY, sleep_fn=self.sleeps.append, timeout=10, **seams)
        self.assertTrue(proxy.start())
        self.assertTrue(proxy.running)
        return proxy

    def test_one_provider_is_named(self):
        """The router may take a slow provider by itself, past the window of qmd, and the answers of different providers are
        not one vector: a named provider is sent alone, without a fallback; by default the choice is the router's."""
        status, _, _ = _post(self.proxy.port, {"model": "qwen/qwen3-embedding-8b", "input": "text", "dimensions": 4096})
        self.assertEqual(status, 200)
        sent = json.loads(_Upstream.calls[0][2])
        self.assertNotIn("provider", sent)
        self.assertEqual(sent["dimensions"], 4096)        # the rest of the fields travel as before
        self.proxy.stop()
        other = self.make(provider_order=("vendor-a", "vendor-b"))
        status, _, _ = _post(other.port, {"model": "qwen/qwen3-embedding-8b", "input": "text"})
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(_Upstream.calls[-1][2])["provider"], {"order": ["vendor-a"], "allow_fallbacks": False})

    def tearDown(self):
        self.proxy.stop()
        super().tearDown()

    def ok(self):
        return {"model": MODEL, "input": ["text " + MARK], "encoding_format": "float", "dimensions": 4096}

    def post(self, payload, path="/v1/embeddings", proxy=None):
        return _post((proxy or self.proxy).port, payload, path)

    def test_health(self):
        status, headers, body = _get(self.proxy.port, "/health")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body), {"ok": True})
        self.assertEqual(headers["Content-Type"], "application/json")
        self.assertEqual(_Upstream.calls, [])

    def test_model_is_rewritten_to_the_requested_id(self):
        payload = self.ok()
        payload["user"] = "someone"               # not a field of the contract: it does not travel
        payload["provider"] = {"order": ["vendor-c"]}
        status, headers, body = self.post(payload)
        self.assertEqual(status, 200)
        self.assertEqual(headers["Content-Type"], "application/json")
        answer = json.loads(body)
        self.assertEqual(answer["model"], MODEL)
        self.assertEqual(answer["data"], [{"object": "embedding", "index": 0, "embedding": _Upstream.vector("text " + MARK)}])
        self.assertEqual(answer["usage"]["total_tokens"], 3)              # the rest passes as is
        path, authorization, raw = _Upstream.calls[0]
        self.assertEqual(path, "/api/v1/embeddings")
        self.assertEqual(authorization, "Bearer " + KEY)
        self.assertEqual(json.loads(raw), {"model": MODEL, "input": ["text " + MARK],
                                           "encoding_format": "float", "dimensions": 4096})
        self.assertEqual(self.proxy.counters["rewritten"], 1)

    def test_key_is_only_in_the_outbound_call(self):
        status, headers, body = self.post(self.ok())
        self.assertEqual(status, 200)
        self.assertNotIn(KEY.encode("utf-8"), body)
        self.assertNotIn("Authorization", headers)
        self.assertNotIn(MARK.encode("utf-8"), body)
        self.assertEqual(_Upstream.calls[0][1], "Bearer " + KEY)

    def test_a_fast_503_is_repeated_once_then_ok(self):
        _Upstream.scene, _Upstream.fail_left = "flaky", 1
        status, _, body = self.post(self.ok())
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["model"], MODEL)
        self.assertEqual((len(_Upstream.calls), self.sleeps), (2, [2.0]))
        self.assertEqual((self.proxy.counters["retries"], self.proxy.counters["ok"]), (1, 1))

    def test_a_second_503_is_502_without_key_and_headers(self):
        _Upstream.scene = "down"
        status, headers, body = self.post(self.ok())
        self.assertEqual(status, 502)
        self.assertEqual((len(_Upstream.calls), self.sleeps), (2, [2.0]))
        self.assertIn(b"upstream status 503", body)
        self.assertNotIn(KEY.encode("utf-8"), body)
        self.assertNotIn(MARK.encode("utf-8"), body)
        self.assertNotIn("x-request-id", headers)   # the headers of the upstream stay there
        self.assertLess(len(body), 1000)            # a short text
        self.assertEqual(self.proxy.counters["errors"], 1)

    def test_a_slow_503_is_not_repeated(self):
        _Upstream.scene, _Upstream.delay, self.proxy.retry_fast = "down", 0.5, 0.2
        status, _, body = self.post(self.ok())
        self.assertEqual(status, 502)
        self.assertIn(b"upstream status 503", body)
        self.assertEqual((len(_Upstream.calls), self.sleeps), (1, []))   # the window of qmd is spent: nobody is waiting

    def test_a_timeout_is_502_without_a_repeat(self):
        """The timeout of an attempt is 23 s by default — a repeat after it would end past the window of qmd; a timed-out
        attempt is never repeated (here 0.3 s against ``retry_fast`` 0.2 s)."""
        self.assertEqual(embed_proxy.UPSTREAM_TIMEOUT, 23)
        self.assertGreater(embed_proxy.UPSTREAM_TIMEOUT, embed_proxy.RETRY_FAST)
        _Upstream.delay = 1.5
        self.proxy.timeout, self.proxy.retry_fast = 0.3, 0.2
        started = time.monotonic()
        status, _, body = self.post(self.ok())
        self.assertEqual(status, 502)
        self.assertIn(b"timeout", body)
        self.assertEqual((len(_Upstream.calls), self.sleeps), (1, []))
        self.assertLess(time.monotonic() - started, 5)

    def test_an_answer_within_the_default_timeout_passes(self):
        _Upstream.delay = 0.3
        self.proxy.timeout = embed_proxy.UPSTREAM_TIMEOUT          # 23 s: under the window of qmd (30 s)
        status, _, body = self.post(self.ok())
        self.assertEqual((status, json.loads(body)["model"]), (200, MODEL))
        self.assertEqual(len(_Upstream.calls), 1)

    def test_unreachable_upstream_is_502_after_one_repeat(self):
        self.proxy.upstream = "http://127.0.0.1:%d/api/v1/embeddings" % _free_port()   # nothing listens there
        status, _, body = self.post(self.ok())
        self.assertEqual(status, 502)
        self.assertIn(b"unreachable", body)
        self.assertEqual(self.sleeps, [2.0])                       # a refused connection is fast: one repeat

    def test_client_error_of_upstream_is_not_retried(self):
        _Upstream.scene = "bad_request"
        status, _, body = self.post(self.ok())
        self.assertEqual(status, 502)
        self.assertEqual((len(_Upstream.calls), self.sleeps), (1, []))
        self.assertIn(b"upstream status 400", body)
        self.assertIn(b"dimensions not supported by the model", body)

    def test_invalid_upstream_answer_is_502(self):
        _Upstream.scene = "garbage"
        status, _, body = self.post(self.ok())
        self.assertEqual(status, 502)
        self.assertIn(b"not JSON", body)
        self.assertEqual(len(_Upstream.calls), 1)

    def test_a_redirect_is_not_followed_the_key_stays_on_its_address(self):
        """The standard opener would carry the Authorization header to the address of ``Location``; here the 3xx is a
        failure — the client gets 502, that address is never asked, there is no repeat."""
        other = _serve(_Other)
        self.addCleanup(other.server_close)
        self.addCleanup(other.shutdown)
        _Other.requests = []
        _Upstream.scene = "redirect"
        _Upstream.location = "http://127.0.0.1:%d/v1/embeddings" % other.server_address[1]
        status, _, body = self.post(self.ok())
        self.assertEqual(status, 502)
        self.assertIn(b"upstream status 302", body)
        self.assertIn(b"not followed", body)
        self.assertEqual((_Other.requests, len(_Upstream.calls), self.sleeps), ([], 1, []))
        self.assertNotIn(KEY.encode("utf-8"), body)

    def test_the_key_goes_to_https_or_a_local_server_alone(self):
        """The address of the upstream is checked before any request — a public host over plain http does not get the key: no
        request is made, the client gets 502 (the check is the one of the plugin's embeddings)."""
        ok = relevance._key_address_ok
        self.assertEqual([ok(u) for u in ("https://openrouter.ai/api/v1/embeddings", "http://127.0.0.1:9/x",
                                          "http://localhost:9/x", "http://10.0.0.5/x", "http://[::1]:9/x")], [True] * 5)
        self.assertEqual([ok(u) for u in ("http://example.com/v1/embeddings", "http://8.8.8.8/x", "ftp://127.0.0.1/x",
                                          "http:///x", "not a url")], [False] * 5)
        for bad in ("http://example.com/v1/embeddings", "http://8.8.8.8/v1/embeddings"):
            self.proxy.upstream = bad
            status, _, body = self.post(self.ok())
            self.assertEqual(status, 502)
            self.assertIn(b"https or a local server only", body)
            self.assertNotIn(bad.encode("utf-8"), body)           # the address is not echoed
            self.assertEqual(_Upstream.calls, [])                 # nothing was sent anywhere

    def test_no_key_is_502_and_no_call(self):
        self.proxy.key_fn = lambda: ""
        status, _, body = self.post(self.ok())
        self.assertEqual(status, 502)
        self.assertIn(b"no api key", body)
        self.assertEqual(_Upstream.calls, [])

    def test_foreign_path_is_404_and_wrong_method_405(self):
        self.assertEqual(self.post(self.ok(), path="/v1/other")[0], 404)
        self.assertEqual(self.post(self.ok(), path="/embeddings")[0], 404)
        self.assertEqual(self.post(self.ok(), path="/health")[0], 405)
        self.assertEqual(_get(self.proxy.port, "/v1/embeddings")[0], 405)
        self.assertEqual(_get(self.proxy.port, "/nope")[0], 404)
        self.assertEqual(_Upstream.calls, [])

    def test_bad_request_of_the_client_is_400(self):
        self.assertEqual(self.post(b"not json")[0], 400)
        self.assertEqual(self.post([1, 2])[0], 400)
        self.assertEqual(self.post({"input": ["x"]})[0], 400)              # no model
        self.assertEqual(self.post({"model": MODEL})[0], 400)              # no input
        self.assertEqual(self.post({"model": MODEL, "input": []})[0], 400) # an empty list
        self.assertEqual(self.post({"model": MODEL, "input": [1]})[0], 400)  # not strings
        self.assertEqual(self.post({"model": " ", "input": ["x"]})[0], 400)
        self.assertEqual(_Upstream.calls, [])

    def test_a_string_input_is_one_input(self):
        status, _, body = self.post({"model": MODEL, "input": "a plain string"})
        self.assertEqual(status, 200)
        self.assertEqual([item["index"] for item in json.loads(body)["data"]], [0])
        self.assertEqual(_sent_inputs(), [["a plain string"]])

    def test_body_limit(self):
        base = json.dumps({"model": MODEL, "input": ["x" * 1000]}).encode("utf-8")
        exact = base + b" " * (embed_proxy.MAX_BODY - len(base))          # JSON allows the trailing spaces
        self.assertEqual(len(exact), embed_proxy.MAX_BODY)
        status, _, _ = self.post(exact)
        self.assertEqual(status, 200)                                     # exactly the limit passes
        status, body = _announce_length(self.proxy.port, embed_proxy.MAX_BODY + 1)
        self.assertEqual(status, 413)                                     # one byte more: refused unread
        self.assertNotIn(KEY.encode("utf-8"), body)
        self.assertEqual(len(_Upstream.calls), 1)

    def test_missing_content_length_is_411(self):
        sock = socket.create_connection(("127.0.0.1", self.proxy.port), timeout=15)
        sock.sendall(b"POST /v1/embeddings HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n\r\n")
        response = http.client.HTTPResponse(sock)
        response.begin()
        response.read()
        sock.close()
        self.assertEqual(response.status, 411)

    def test_an_incomplete_body_closes_the_connection(self):
        """Fewer bytes than announced — nothing to answer, and the connection is not kept alive for a line made of the
        leftovers: ``close_connection`` is set right there, the upstream is not asked."""
        sent = []
        stub = types.SimpleNamespace(proxy=types.SimpleNamespace(embed=lambda raw: sent.append(raw) or (200, b"{}", 1),
                                                                 note=lambda status, started=None: None))
        handler = object.__new__(embed_proxy._Handler)                    # no socket: the reading of the body alone
        handler.path, handler.headers = "/v1/embeddings", {"Content-Length": "100"}
        handler.rfile, handler.server = io.BytesIO(b"0123456789"), stub
        handler.do_POST()
        self.assertTrue(handler.close_connection)
        self.assertEqual(sent, [])
        sock = socket.create_connection(("127.0.0.1", self.proxy.port), timeout=15)   # and on the wire: EOF in the body
        sock.sendall(b"POST /v1/embeddings HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                     b"Content-Length: 100\r\n\r\n0123456789")
        sock.shutdown(socket.SHUT_WR)
        self.assertEqual(sock.recv(1024), b"")                           # no answer, the server closes
        sock.close()
        self.assertEqual(_Upstream.calls, [])

    def test_concurrent_requests_are_served_together(self):
        _Upstream.barrier = threading.Barrier(3)                         # each upstream call waits for the other two
        results = []

        def worker():
            try:
                results.append(self.post(self.ok())[0])
            except OSError as e:                                          # pragma: no cover — a failure of the test
                results.append(e)

        threads = [threading.Thread(target=worker) for _ in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=20)
        self.assertEqual(sorted(results, key=str), [200, 200, 200])
        self.assertEqual(len(_Upstream.calls), 3)

    def test_inflight_is_limited(self):
        """No more than ``max_inflight`` upstream calls at once — the stub never saw two together."""
        limited = self.make(max_inflight=1)
        self.addCleanup(limited.stop)
        _Upstream.delay = 0.3
        results = []
        threads = [threading.Thread(target=lambda: results.append(self.post(self.ok(), proxy=limited)[0]))
                   for _ in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=20)
        self.assertEqual(sorted(results), [200, 200, 200])
        self.assertEqual((len(_Upstream.calls), _Upstream.max_inflight), (3, 1))

    def test_twelve_at_once_all_run_together(self):
        """The default of ``embed_proxy_concurrency`` (24): twelve callers at once — every call goes upstream immediately
        (with fewer places a call would wait and could fail inside the window of qmd); one request of 64 inputs — four
        sub-batches — runs them together too."""
        self.assertEqual(self.proxy.max_inflight, 24)
        _Upstream.delay = 0.5                     # a slow provider: the places are held long enough to be counted
        results, begun = [], [time.monotonic()]

        def worker(i):
            status, headers, body = self.post({"model": MODEL, "input": ["text %d" % i] * 16, "encoding_format": "float"})
            results.append((status, time.monotonic() - begun[0]))

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(12)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=40)
        self.assertEqual(sorted(status for status, _ in results), [200] * 12)
        self.assertEqual(_Upstream.max_inflight, 12)                                  # nobody waited for a place
        self.assertLess(max(took for _, took in results), 2)                          # one slow answer, no queue
        _Upstream.max_inflight, begun[0] = 0, time.monotonic()
        status, _, body = self.post({"model": MODEL, "input": ["text %d" % i for i in range(64)], "encoding_format": "float"})
        self.assertEqual((status, len(json.loads(body)["data"])), (200, 64))
        self.assertEqual((_Upstream.max_inflight, len(_Upstream.calls)), (4, 16))    # four sub-batches, all at once

    def test_a_request_that_waits_too_long_for_a_place_is_502(self):
        """Every place is taken and the wait is over — 502, no upstream call for that client (the failed wait is fast, so it
        is repeated once by the common rules, then reported)."""
        limited = self.make(max_inflight=1, queue_wait=0.3)
        self.addCleanup(limited.stop)
        _Upstream.delay, _Upstream.entered = 1.2, threading.Event()
        results = []
        holder = threading.Thread(target=lambda: results.append(self.post(self.ok(), proxy=limited)[0]))
        holder.start()
        self.assertTrue(_Upstream.entered.wait(timeout=5))               # the one place is taken
        started = time.monotonic()
        status, _, body = self.post(self.ok(), proxy=limited)
        self.assertEqual(status, 502)
        self.assertIn(b"busy: 1 upstream calls in flight", body)
        self.assertLess(time.monotonic() - started, 1)                   # it did not wait for the holder
        holder.join(timeout=10)
        self.assertEqual((results, len(_Upstream.calls), self.sleeps), ([200], 1, [2.0]))

    def test_a_call_never_waits_for_a_place_past_the_window_of_its_request(self):
        """The wait for a place is bounded by the deadline of the request — the window of qmd — and not by ``queue_wait``
        alone: with the window nearly over the call fails at once instead of adding seconds to the worst case."""
        limited = self.make(max_inflight=1, queue_wait=5)
        self.addCleanup(limited.stop)
        self.assertTrue(limited._gate.acquire())               # the only place is taken
        started = time.monotonic()
        with self.assertRaises(embed_proxy._Network) as caught:
            limited._attempt(b"{}", KEY, time.monotonic() + 0.3)
        self.assertIn("busy", str(caught.exception))
        self.assertLess(time.monotonic() - started, 1.5)
        limited._gate.release()

    def test_a_large_request_is_split_into_whole_inputs_and_joined_in_order(self):
        """The batch of qmd is cut into sub-batches of whole inputs (at most 16, at most N characters), the answer is
        joined back by index in the order of the input, every vector is the one of its own text."""
        texts = ["Piece number %02d. " % i + MARK for i in range(40)]
        status, _, body = self.post({"model": MODEL, "input": texts, "encoding_format": "float", "dimensions": 4096})
        self.assertEqual(status, 200)
        answer = json.loads(body)
        self.assertEqual((answer["model"], answer["object"]), (MODEL, "list"))
        self.assertEqual([item["index"] for item in answer["data"]], list(range(40)))
        self.assertEqual([item["embedding"] for item in answer["data"]], [_Upstream.vector(t) for t in texts])
        self.assertEqual(answer["usage"], {"prompt_tokens": 9, "total_tokens": 9})     # the usage of the three calls, summed
        sent = _sent_inputs()
        self.assertEqual(sorted(len(s) for s in sent), [8, 16, 16])                    # at most 16 inputs a sub-batch
        self.assertEqual([t for s in sorted(sent, key=lambda s: texts.index(s[0])) for t in s], texts)   # whole, in order, all
        self.assertEqual(self.proxy.counters["sub_batches"], 2)
        _Upstream.calls = []
        self.proxy.sub_max_chars = 1600                                             # the limit of characters cuts too
        long_texts = [("Long piece no %d. " % i) * 25 for i in range(10)]            # ~375-400 chars each
        status, _, body = self.post({"model": MODEL, "input": long_texts})
        self.assertEqual(status, 200)
        self.assertEqual([item["index"] for item in json.loads(body)["data"]], list(range(10)))
        self.assertEqual([item["embedding"] for item in json.loads(body)["data"]], [_Upstream.vector(t) for t in long_texts])
        sent = _sent_inputs()
        self.assertEqual(sorted(len(s) for s in sent), [1, 3, 3, 3])
        self.assertTrue(all(sum(len(t) for t in s) <= 1600 for s in sent))
        self.assertEqual([t for s in sorted(sent, key=lambda s: long_texts.index(s[0])) for t in s], long_texts)

    def test_sub_batches_run_in_parallel_under_the_semaphore(self):
        """The sub-batches of one request go upstream together, but never more than ``max_inflight`` at once: two meet at
        the barrier (a serial adapter would break it and fail), the stub never saw three together."""
        limited = self.make(max_inflight=2)
        self.addCleanup(limited.stop)
        limited.sub_max_chars = 20
        _Upstream.barrier = threading.Barrier(2)
        texts = ["Piece %d. " % i for i in range(8)]                    # 9 chars each: two inputs a sub-batch, four sub-batches
        status, _, body = self.post({"model": MODEL, "input": texts}, proxy=limited)
        self.assertEqual(status, 200)
        self.assertEqual([item["index"] for item in json.loads(body)["data"]], list(range(8)))
        self.assertEqual((len(_Upstream.calls), _Upstream.max_inflight), (4, 2))

    def test_one_failing_sub_batch_fails_the_whole_request_with_its_size(self):
        """A sub-batch is repeated by the common rules (a fast 503 — once), and its failure is the failure of the request:
        502 naming the sub-batch and its size, without the key; the good sub-batches are not sent again."""
        texts = ["Piece %d. " % i for i in range(6)] * 2 + ["BAD piece. "]       # the bad piece is the last one, alone
        self.proxy.sub_max_chars = 60                                      # 6 inputs a sub-batch: the bad one is the third
        status, _, body = self.post({"model": MODEL, "input": texts})
        self.assertEqual(status, 502)
        self.assertIn(b"sub-batch 3 of 3 (1 inputs, 11 chars): upstream status 503", body)
        self.assertNotIn(KEY.encode("utf-8"), body)
        bad = [s for s in _sent_inputs() if s[0].startswith("BAD")]
        self.assertEqual((len(_Upstream.calls), len(bad), self.sleeps), (4, 2, [2.0]))
        self.assertEqual(self.proxy.counters["retries"], 1)

    def test_a_timed_out_sub_batch_is_502_with_its_size(self):
        """The timeout of a sub-batch is not repeated; the client gets 502 with the size of that sub-batch, without the key."""
        texts = ["Piece %d. " % i for i in range(6)] + ["SLOW piece. "]
        self.proxy.sub_max_chars = 60
        self.proxy.timeout, self.proxy.retry_fast = 0.3, 0.2
        status, _, body = self.post({"model": MODEL, "input": texts})
        self.assertEqual(status, 502)
        self.assertIn(b"sub-batch 2 of 2 (1 inputs, 12 chars): upstream timeout", body)
        self.assertNotIn(KEY.encode("utf-8"), body)
        self.assertEqual((len(_Upstream.calls), self.sleeps), (2, []))

    def test_a_huge_single_input_is_cut_at_a_sentence_end(self):
        """One piece longer than the guide is vectorised from its beginning: the cut is the end of a sentence or a
        paragraph nearest before the guide — never a bare number of characters; a sub-batch never cuts an input."""
        self.proxy.input_max_chars = 1000
        text = "".join("Sentence number %d with text. " % i for i in range(60))
        status, _, body = self.post({"model": MODEL, "input": [text]})
        self.assertEqual(status, 200)
        sent = _sent_inputs()[0][0]
        self.assertGreater(len(sent), 900)
        self.assertLessEqual(len(sent), 1000)
        self.assertTrue(text.startswith(sent) and sent.endswith("."))   # a whole number of sentences from the start
        self.assertEqual(json.loads(body)["data"][0]["embedding"], _Upstream.vector(sent))
        self.assertEqual(self.proxy.counters["truncated"], 1)
        _Upstream.calls = []
        text = "".join("Paragraph line %d without a stop\n\n" % i for i in range(200))
        status, _, _ = self.post({"model": MODEL, "input": [text]})
        self.assertEqual(status, 200)
        sent = _sent_inputs()[0][0]
        self.assertLessEqual(len(sent), 1000)
        self.assertTrue(text.startswith(sent) and sent.endswith("without a stop"))   # the line break before the limit
        self.assertEqual(self.proxy.counters["truncated"], 2)

    def test_port_busy_is_one_note_not_a_failure(self):
        blocker = socket.socket()
        blocker.bind(("127.0.0.1", 0))
        blocker.listen(1)
        port = blocker.getsockname()[1]
        try:
            other = embed_proxy.EmbedProxy(port, key_fn=lambda: KEY)
            self.assertFalse(other.start())
            self.assertFalse(other.running)
            other.stop()                                                   # nothing to stop: no exception
        finally:
            blocker.close()
        notes = [r.getMessage() for r in self.capture.records
                 if r.levelno >= logging.WARNING and "busy" in r.getMessage()]
        self.assertEqual(len(notes), 1)
        self.assertIn("port %d" % port, notes[0])

    def test_start_stop_are_idempotent_and_the_port_is_freed(self):
        other = embed_proxy.EmbedProxy(0, key_fn=lambda: KEY)
        self.assertTrue(other.start())
        port = other.port
        self.assertGreater(port, 0)
        self.assertTrue(other.start())
        self.assertEqual(other.port, port)                                 # the second start is the same server
        self.assertEqual(other.url(), "http://127.0.0.1:%d/v1" % port)
        self.assertEqual(_get(port, "/health")[0], 200)
        other.stop()
        other.stop()
        self.assertFalse(other.running)
        with self.assertRaises(OSError):
            socket.create_connection(("127.0.0.1", port), timeout=2)


class CutTests(_Base):
    """``embed_proxy.cut``: a cut by a bare number of characters is a bad cut — the rules of ``textcut`` on tricky inputs."""

    def test_the_cut_is_the_end_of_a_sentence_or_a_paragraph(self):
        cut = embed_proxy.cut
        self.assertEqual(cut("One. Two. Three.", 11), "One. Two.")
        self.assertEqual(cut("Question? Answer! More… and a tail", 26), "Question? Answer! More…")
        self.assertEqual(cut("Topic: text of the note and more", 13), "Topic: text")   # the boundary at 6 is nearer than half
        self.assertEqual(cut("Paragraph one.\n\nParagraph two. Continued", 27), "Paragraph one.")
        self.assertEqual(cut("Short.", 100), "Short.")             # within the guide: nothing is cut

    def test_the_cut_never_breaks_a_word_a_number_a_date_a_path_a_link_a_heading(self):
        cut = embed_proxy.cut
        self.assertEqual(cut("Total 01.02.2030 of it. Next", 23), "Total 01.02.2030 of it.")   # the date is whole
        self.assertEqual(cut("Total 01.02.2030 of it. Next", 14), "Total")                     # not «01.»
        self.assertEqual(cut("See pkg/docs/x.md and further text", 22), "See pkg/docs/x.md and")   # the path whole, then the cut
        self.assertEqual(cut("Documentation https://example.com/page?q=1 is read", 36), "Documentation")   # not inside the link
        self.assertEqual(cut("## Heading. Text goes on", 18), "## Heading. Text")   # the heading is the only line
        self.assertEqual(cut("abcdefghij klmnopqrst", 12), "abcdefghij")            # no boundary: the end of a word
        self.assertEqual(cut("abcdefghij", 5), "abcde")                              # one token: nothing else to keep

    def test_the_cut_stays_out_of_brackets_quotes_and_code(self):
        cut = embed_proxy.cut
        self.assertEqual(cut("He said this: «We go home. Now» and left", 30), "He said this:")  # a boundary before the quote
        self.assertEqual(cut('He said "We go home. Now" and left', 28), 'He said "We go home. Now"')
        self.assertEqual(cut("List (first. second) and a tail", 17), "List")             # before the open bracket
        self.assertEqual(cut("Code `x = f(a. b)` and a tail", 16), "Code")               # before the code span

    def test_an_unclosed_mark_does_not_throw_the_text_after_it_away(self):
        """A bracket, a quote or a backtick left open for good is the ordinary mark of a long text — the end is still
        looked for after it, not before it; a pair that really closes (later in the same paragraph) is respected as before,
        and the pairing restarts at every paragraph break."""
        cut = embed_proxy.cut
        lead = "The first sentence. A second. " * 2                 # both sentence ends are nearer than half
        for mark in ("(", '"', "«", "`", '5"'):
            with self.subTest(mark=mark):
                text = lead + mark + "not closed. The third sentence. The fourth sentence. The fifth."
                self.assertEqual(cut(text, 100), lead + mark + "not closed. The third sentence.")   # after the unclosed mark
        text = "A bracket (opened.\n\nA new paragraph. The second sentence of it. The third sentence as well.\n\n) closed later."
        kept = cut(text, 65)
        self.assertTrue(kept.startswith("A bracket (opened.") and kept.endswith("The second sentence of it."))   # the pairing restarted

    def test_the_look_ahead_goes_into_the_text(self):
        """A period right at the limit is a boundary only when a space follows it in the text — «3.14», «01.02.2030»,
        «7.3.12» and «plan.md» are not torn by the limit falling right after their dot."""
        cut = embed_proxy.cut
        self.assertEqual(cut("The value of pi is 3.14 and on", 21), "The value of pi is")
        self.assertEqual(cut("Date on 01.02.2030 or so. Next", 11), "Date on")
        self.assertEqual(cut("Version 7.3.12 is built. Next", 10), "Version")
        self.assertEqual(cut("File plan.md and other files", 10), "File")
        self.assertEqual(cut("File plan.md and other files", 17), "File plan.md and")          # the name whole, then the cut

    def test_the_end_is_never_nearer_than_half_the_limit(self):
        """A single boundary near the start of the text does not throw away its second half — the end of the last word
        before the limit is taken instead; the lone period at the position 0 is not an end at all."""
        cut = embed_proxy.cut
        text = "Short. Then comes a long text without punctuation or any other boundary at all"
        self.assertEqual(cut(text, 60), "Short. Then comes a long text without punctuation or any")   # not «Short.» (6 of 60)
        text = ". Then a text without boundaries and punctuation of any kind at all"
        kept = cut(text, 40)
        self.assertGreaterEqual(len(kept), 20)
        self.assertTrue(text.startswith(kept) and not kept.endswith(" "))

    def test_a_period_of_an_abbreviation_is_not_the_end_of_a_sentence(self):
        """«e.g.», «Dr.», «etc.» and any single letter or digit before the period — not a boundary, in the main search and
        in the search for the end of a word alike."""
        cut = embed_proxy.cut
        self.assertEqual(cut("Tools, e.g. Docker or git", 12), "Tools,")               # after «e.g.»
        self.assertEqual(cut("Tools, i.e. Docker or git", 12), "Tools,")
        self.assertEqual(cut("Asked Dr. Smith yesterday", 10), "Asked")
        self.assertEqual(cut("Written by J. Smith again", 14), "Written by")            # a single letter
        self.assertEqual(cut("Various, etc. And more. Next", 18), "Various, etc. And")  # not after «etc.»: the word at the limit
        self.assertEqual(cut("Point 5. Do the first", 9), "Point")                      # a single digit is an abbreviation too
        self.assertEqual(cut("Word items. Second word. Next", 13), "Word items.")       # «ms.» inside a word is no abbreviation

    def test_a_sentence_may_end_with_a_number_a_date_or_a_version(self):
        """The period after a whole number, date or version — when a space follows it — is the end of a sentence; in the
        middle of the number it is not."""
        cut = embed_proxy.cut
        self.assertEqual(cut("Date 01.02.2030. Next text", 16), "Date 01.02.2030.")
        self.assertEqual(cut("Date 01.02.2030. Next", 11), "Date")
        self.assertEqual(cut("Version 7.3.12. Next", 16), "Version 7.3.12.")

    def test_a_word_inside_a_heading_moves_the_end_to_the_line_before(self):
        """When the limit falls inside a heading of markdown, the end of a word is not looked for inside it — the line
        before the heading ends the kept text."""
        cut = embed_proxy.cut
        self.assertEqual(cut("Intro.\n\n## 1. A section with text", 18), "Intro.")
        self.assertEqual(cut("Intro.\n\n## Heading of a section with text", 24), "Intro.")


class ModuleTests(_Base):
    def tearDown(self):
        embed_proxy.stop()
        super().tearDown()

    def test_settings(self):
        self.assertEqual(embed_proxy.DEFAULT_PORT, 8199)
        self.assertEqual(embed_proxy._port(None), 8199)
        self.assertEqual(embed_proxy._port(""), 8199)
        self.assertEqual(embed_proxy._port("  "), 8199)
        self.assertEqual(embed_proxy._port("abc"), 8199)
        self.assertEqual(embed_proxy._port(70000), 8199)
        self.assertEqual(embed_proxy._port(-1), 8199)
        self.assertEqual(embed_proxy._port(" 8200 "), 8200)
        self.assertEqual(embed_proxy._port(8201), 8201)
        self.assertEqual(embed_proxy._port(0), 0)
        self.assertEqual(embed_proxy._inflight(None), 24)                # the default, not 0 places
        self.assertEqual(embed_proxy._inflight(0), 24)
        self.assertEqual(embed_proxy._inflight(-3), 24)
        self.assertEqual(embed_proxy._inflight("x"), 24)
        self.assertEqual(embed_proxy._inflight(" 2 "), 2)
        self.assertEqual(embed_proxy._inflight(8), 8)

    def test_defaults_of_the_contract(self):
        self.assertEqual(embed_proxy.UPSTREAM_URL, "https://openrouter.ai/api/v1/embeddings")
        self.assertEqual(embed_proxy.KEY_NAME, "OPENROUTER_API_KEY")
        self.assertEqual(embed_proxy.UPSTREAM_TIMEOUT, 23)
        self.assertEqual(embed_proxy.RETRY_DELAYS, (2.0,))
        self.assertEqual(embed_proxy.RETRY_FAST, 3.0)
        self.assertEqual(embed_proxy.MAX_INFLIGHT, 24)
        self.assertEqual(embed_proxy.QUEUE_WAIT, 10.0)
        self.assertEqual(embed_proxy.MAX_BODY, 8 * 1024 * 1024)
        self.assertEqual(embed_proxy.PATH_EMBEDDINGS, "/v1/embeddings")
        self.assertEqual(embed_proxy.PATH_HEALTH, "/health")
        self.assertEqual((embed_proxy.SUB_MAX_INPUTS, embed_proxy.SUB_MAX_CHARS, embed_proxy.INPUT_MAX_CHARS), (16, 64_000, 16_000))
        self.assertLessEqual(embed_proxy.INPUT_MAX_CHARS, embed_proxy.SUB_MAX_CHARS)   # one piece always fits a sub-batch
        proxy = embed_proxy.EmbedProxy()
        self.assertEqual((proxy.host, proxy.port, proxy.max_inflight), ("127.0.0.1", 8199, 24))
        self.assertEqual(embed_proxy.EmbedProxy(0, max_inflight="abc").max_inflight, 24)
        self.assertEqual(embed_proxy.EmbedProxy(0, max_inflight="2").max_inflight, 2)


    def test_the_worst_case_fits_the_window_of_qmd(self):
        """A fast failure (``RETRY_FAST``) + the pause + the last attempt = 3 + 2 + 23 = 28 s — two seconds short of the
        30 s window of qmd, whose timer starts earlier, at the connection; the wait for a place under the semaphore is
        bounded by that window, not added to it."""
        worst = embed_proxy.RETRY_FAST + sum(embed_proxy.RETRY_DELAYS) + embed_proxy.UPSTREAM_TIMEOUT
        self.assertEqual(worst, 28.0)
        self.assertLess(worst, embed_proxy.CLIENT_WINDOW)
        self.assertEqual((embed_proxy.CLIENT_WINDOW, len(embed_proxy.RETRY_DELAYS)), (30.0, 1))

    def test_one_adapter_per_process(self):
        self.assertFalse(embed_proxy.running())
        self.assertFalse(embed_proxy.start(0, key_name="LIM_GRAPH_TEST_KEY_NEVER_SET", cloud=False))      # no consent, no port
        self.assertTrue(embed_proxy.start(0, key_name="LIM_GRAPH_TEST_KEY_NEVER_SET", max_inflight=2, cloud=True))
        proxy = embed_proxy._PROXY
        self.assertTrue(embed_proxy.running())
        self.assertEqual(proxy.max_inflight, 2)
        self.assertEqual(_get(proxy.port, "/health")[0], 200)
        self.assertTrue(embed_proxy.start(0, cloud=True))                  # the running one is left as it is
        self.assertIs(embed_proxy._PROXY, proxy)
        embed_proxy.stop()
        embed_proxy.stop()
        self.assertFalse(embed_proxy.running())
        with self.assertRaises(OSError):
            socket.create_connection(("127.0.0.1", proxy.port), timeout=2)


class PluginRegistrationTests(_Base):
    def setUp(self):
        super().setUp()
        self.plugin = _load_plugin()
        key = mock.patch.dict(os.environ, {"LIM_GRAPH_TEST_KEY": KEY})
        key.start()
        self.addCleanup(key.stop)

    def tearDown(self):
        self.plugin.embed_proxy.stop()
        _forget_plugin()
        super().tearDown()

    def test_register_starts_the_adapter_and_unload_stops_it(self):
        ctx = _Ctx({"embed_proxy_port": 0, "embed_proxy_concurrency": 2})
        with mock.patch.object(self.plugin, "Service", _fake_service):
            svc = self.plugin.register(ctx)
        self.assertEqual(set(ctx.tools), {"assoc_recall", "assoc_neighbors", "assoc_link", "assoc_unlink",
                                          "assoc_rebuild", "assoc_stats"})
        self.assertIn("embed_proxy_port", ctx.read)                       # the settings are read where the others are
        self.assertIn("embed_proxy_concurrency", ctx.read)
        self.assertEqual((svc.s["embed_proxy_port"], svc.s["embed_proxy_concurrency"]), (0, 2))
        self.assertTrue(self.plugin.embed_proxy.running())
        proxy = self.plugin.embed_proxy._PROXY
        self.assertEqual(proxy.max_inflight, 2)
        self.assertEqual(_get(proxy.port, "/health")[0], 200)
        self.assertEqual(ctx.unloads, [self.plugin.embed_proxy.stop])
        for fn in ctx.unloads:                                            # the unload of the plugin
            fn()
        self.assertFalse(self.plugin.embed_proxy.running())
        with self.assertRaises(OSError):
            socket.create_connection(("127.0.0.1", proxy.port), timeout=2)

    def test_register_without_the_unload_hook(self):
        hook, _Ctx.on_unload = _Ctx.on_unload, None              # an older Hermes: no unload hook on the context
        try:
            ctx = _Ctx({"embed_proxy_port": 0})
            with mock.patch.object(self.plugin, "Service", _fake_service):
                self.plugin.register(ctx)
        finally:
            _Ctx.on_unload = hook
        self.assertTrue(self.plugin.embed_proxy.running())       # the thread ends with the process
        self.assertEqual(self.plugin.embed_proxy._PROXY.max_inflight, 24)   # the setting is absent: the default
    def test_without_the_consent_or_the_key_or_with_the_setting_off_no_port_is_taken(self):
        for settings, env in (({"embed_proxy_port": 0}, {"LIM_GRAPH_TEST_KEY": ""}),
                              ({"embed_proxy_port": 0, "cloud": False}, {}), ({"embed_proxy_port": 0, "embed_proxy": False}, {}), ({"embed_proxy_port": 0, "embed_proxy": "false"}, {}),
                              ({"embed_proxy_port": 0, "api_key_env": ""}, {})):
            with self.subTest(settings=settings, env=list(env)), mock.patch.dict(os.environ, env), \
                    mock.patch.object(self.plugin.embed_proxy.secrets, "_ENV", {}), \
                    mock.patch.object(self.plugin, "Service", _fake_service):
                self.plugin._svc = None                                    # the plugin keeps one service per process
                ctx = _Ctx(settings)
                self.plugin.register(ctx)
                self.assertEqual(len(ctx.tools), 6)                        # the tools are there all the same
                self.assertFalse(self.plugin.embed_proxy.running())
                self.assertEqual(ctx.unloads, [])

    def test_register_survives_a_busy_port(self):
        blocker = socket.socket()
        blocker.bind(("127.0.0.1", 0))
        blocker.listen(1)
        try:
            ctx = _Ctx({"embed_proxy_port": blocker.getsockname()[1]})
            with mock.patch.object(self.plugin, "Service", _fake_service):
                self.plugin.register(ctx)                                  # no exception: the tools are registered
            self.assertEqual(len(ctx.tools), 6)
            self.assertFalse(self.plugin.embed_proxy.running())
            self.assertEqual(len(ctx.unloads), 1)
        finally:
            blocker.close()


if __name__ == "__main__":
    unittest.main()
