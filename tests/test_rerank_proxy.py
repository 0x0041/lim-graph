"""Tests of scripts/rerank-proxy.py: a stub provider on the loopback, a made-up value instead of a key, no network.

Run: cd tests && python3 -m unittest test_rerank_proxy
"""
from __future__ import annotations

import contextlib
import http.client
import http.server
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "rerank-proxy.py"
_spec = importlib.util.spec_from_file_location("rerank_proxy", SCRIPT)
proxy = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(proxy)

NAME = "RERANK_PROXY_TEST_VALUE"
MARK = "made-up-value-of-the-test"           # stands for the key: it must be met in one place only, the header the stub gets
ASKED = {"query": "QUERY-MARKER", "documents": ["DOCUMENT-MARKER", "another"]}


class Provider(http.server.ThreadingHTTPServer):
    """A stand-in for the cloud: keeps what it was sent, answers with ``status``, ``headers`` and ``body``."""
    daemon_threads = True

    def __init__(self):
        self.seen, self.status, self.headers, self.length = [], 200, {}, None
        self.body = {"id": "x", "results": [{"index": 1, "relevance_score": 0.9, "document": {"text": "another"}}, {"index": 0, "relevance_score": 0.2}]}
        super().__init__(("127.0.0.1", 0), ProviderHandler)
        self.url = "http://127.0.0.1:%d/v1/rerank" % self.server_address[1]


class ProviderHandler(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        srv = self.server
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        srv.seen.append({"path": self.path, "auth": self.headers.get("Authorization"), "body": json.loads(raw) if raw else None})
        out = srv.body if isinstance(srv.body, bytes) else json.dumps(srv.body).encode()
        self.send_response(srv.status)
        for k, v in srv.headers.items():
            self.send_header(k, v)
        self.send_header("Content-Length", str(srv.length or len(out)))
        self.end_headers()
        self.wfile.write(out)

    do_GET = do_POST

    def log_message(self, *args):
        pass


def run(test, srv):
    threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    test.addCleanup(srv.server_close)
    test.addCleanup(srv.shutdown)
    return srv


class Proxy(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="rerank-proxy-")
        self.addCleanup(tmp.cleanup)
        self.env_file = Path(tmp.name) / "variables"
        self.up = run(self, Provider())
        self.srv = run(self, proxy.Server(0, self.up.url, "vendor/model", NAME, self.env_file))
        self.port = self.srv.server_address[1]
        patcher = mock.patch.dict(os.environ, {NAME: MARK})
        patcher.start()
        self.addCleanup(patcher.stop)

    def ask(self, body=None, path="/v1/rerank", method="POST", headers=None):
        """(status, the body of the answer, everything a reader could see: the headers, the body and what the process printed)."""
        out = io.StringIO()
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            c.request(method, path, body if isinstance(body, bytes) else json.dumps(ASKED if body is None else body), headers or {})
            r = c.getresponse()
            text = r.read().decode()
        c.close()
        return r.status, text, "\n".join((str(r.getheaders()), text, out.getvalue()))

    def clean(self, seen):
        for marker in (MARK, "QUERY-MARKER", "DOCUMENT-MARKER", "Bearer"):
            self.assertNotIn(marker, seen)

    def test_the_key_and_the_model_are_added_and_the_answer_is_reduced(self):
        status, text, seen = self.ask({**ASKED, "model": "of/the-client", "top_n": 2, "extra": 1})
        self.assertEqual(status, 200)
        self.assertEqual(self.up.seen, [{"path": "/v1/rerank", "auth": "Bearer " + MARK, "body": {**ASKED, "model": "vendor/model", "top_n": 2}}])
        self.assertEqual(json.loads(text), {"model": "vendor/model", "results": [{"index": 1, "relevance_score": 0.9}, {"index": 0, "relevance_score": 0.2}]})
        self.clean(seen)

    def test_health_does_not_call_the_provider(self):
        self.assertEqual(self.ask(b"", "/health", "GET")[0], 200)
        self.assertEqual(self.ask(b"", "/other", "GET")[0], 404)
        self.assertEqual(self.ask(path="/v1/other")[0], 404)
        self.assertEqual(self.up.seen, [])

    def test_a_web_page_cannot_spend_the_key(self):
        for headers in ({"Origin": "https://example.com"}, {"Origin": "null"}, {"Host": "example.com"}, {"Host": "localhost:%d" % self.port},
                        {"Host": "127.0.0.1"}, {"Host": "127.0.0.1:1"}):
            status, text, _ = self.ask(headers=headers)
            self.assertEqual((status, "local clients only" in text), (403, True), headers)
        self.assertEqual(self.up.seen, [])

    def test_the_limit_of_the_body_and_bad_requests(self):
        for body, headers in ((b"{}", {"Content-Length": str(proxy.MAX_BODY + 1)}), (b"{}", {"Content-Length": "-1"}), (b"{}", {"Content-Length": "x"}),
                              (b"", {}), (b"not json", {}), (b"[]", {}), (b'{"query": "q"}', {}), (b"\xff\xfe", {})):
            self.assertEqual(self.ask(body, headers=headers)[0], 400, (body, headers))
        self.assertEqual(self.up.seen, [])

    def test_a_failure_of_the_provider_shows_neither_the_key_nor_the_texts(self):
        echo = {"error": "%s QUERY-MARKER" % MARK}                                 # a provider that quotes what it was sent
        for status, body, why in ((401, echo, "upstream HTTP 401"), (429, echo, "upstream HTTP 429"), (500, echo, "upstream HTTP 500"),
                                  (200, echo, "upstream KeyError"), (200, {"results": None}, "upstream TypeError"),
                                  (200, {"results": [{"index": 0, "relevance_score": MARK}]}, "upstream ValueError"),
                                  (200, MARK.encode(), "upstream JSONDecodeError")):
            self.up.status, self.up.body = status, body
            code, text, seen = self.ask()
            self.assertEqual((code, why in text, seen.count(why)), (502, True, 2), (why, text))   # in the answer and in the log
            self.clean(seen)
        self.up.status, self.up.body, self.up.length = 200, b"{", 100              # the answer breaks off
        code, _, seen = self.ask()
        self.assertEqual(code, 502)
        self.clean(seen)

    def test_a_redirect_does_not_carry_the_key_away(self):
        other = run(self, Provider())
        self.up.headers = {"Location": other.url}
        for status in (301, 302, 303, 307, 308):
            self.up.status = status
            code, text, seen = self.ask()
            self.assertEqual((code, "upstream HTTP %d" % status in text), (502, True))
            self.clean(seen)
        self.assertEqual(other.seen, [])

    def test_a_value_that_cannot_be_a_header_is_not_quoted(self):
        with mock.patch.dict(os.environ, {NAME: MARK + "\nX: y"}):                  # http.client puts such a value into the text of its error
            code, _, seen = self.ask()
        self.assertEqual(code, 502)
        self.clean(seen)
        self.assertEqual(self.up.seen, [])

    def test_without_a_key_the_provider_is_not_called(self):
        with mock.patch.dict(os.environ, {NAME: ""}):
            code, text, _ = self.ask()
            self.assertEqual((code, NAME in text, self.up.seen), (503, True, []))
            # the env file is read on every call: a value written there works without a restart; the last filled line wins
            self.env_file.write_text("OTHER_%s=no\n%s=old\nexport %s='%s'\n%s=\n" % (NAME, NAME, NAME, MARK, NAME), encoding="utf-8")
            code, _, seen = self.ask()
            self.assertEqual((code, self.up.seen[0]["auth"]), (200, "Bearer " + MARK))
            self.clean(seen)

    def test_the_provider_is_down(self):
        self.srv.upstream = "http://127.0.0.1:9/v1/rerank"
        code, text, seen = self.ask()
        self.assertEqual((code, "upstream URLError" in text), (502, True))
        self.clean(seen)


class Options(unittest.TestCase):
    def parse(self, *argv, **env):
        clear = {k: "" for k in ("RERANK_PROXY_" + x for x in ("PORT", "UPSTREAM", "MODEL", "KEY_ENV", "ENV_FILE"))}
        with mock.patch.dict(os.environ, {**clear, "HERMES_HOME": "/home-of-the-test", **env}):
            return proxy.parse(list(argv))

    def refused(self, *argv, **env) -> str:
        err = io.StringIO()
        with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as e:
            self.parse(*argv, **env)
        self.assertEqual(e.exception.code, 2)
        return err.getvalue()

    def test_the_defaults_the_environment_and_the_options(self):
        a = self.parse()
        self.assertEqual((a.port, a.upstream, a.model, a.key_env, a.env_file),
                         (8189, "https://openrouter.ai/api/v1/rerank", "mongodb/rerank-3", "OPENROUTER_API_KEY", Path("/home-of-the-test") / ".env"))
        env = {"RERANK_PROXY_PORT": "9001", "RERANK_PROXY_UPSTREAM": "https://example.com/rerank", "RERANK_PROXY_MODEL": "a/b",
               "RERANK_PROXY_KEY_ENV": "OTHER_NAME", "RERANK_PROXY_ENV_FILE": "/variables"}
        a = self.parse(**env)
        self.assertEqual((a.port, a.upstream, a.model, a.key_env, a.env_file), (9001, "https://example.com/rerank", "a/b", "OTHER_NAME", Path("/variables")))
        self.assertEqual(self.parse("--port", "9002", **env).port, 9002)                # the option wins

    def test_what_is_refused(self):
        for url in ("http://example.com/rerank", "ftp://example.com", "example.com", "", "https://someone@example.com/"):
            self.refused("--upstream", url)
        self.assertNotIn("a-value", self.refused("--key-env", "a-value"))                # a value pasted instead of its name is not repeated
        self.assertNotIn("a-value", self.refused(RERANK_PROXY_KEY_ENV="a-value"))
        for port in ("x", "-1", "70000"):
            self.refused("--port=" + port)
        self.refused("--host", "0.0.0.0")                                                 # the address is not a parameter

    def test_the_process_listens_on_the_loopback_and_does_not_print_the_key(self):
        srv = proxy.Server(0, proxy.UPSTREAM, proxy.MODEL, NAME, Path("/none"))
        self.assertEqual(srv.server_address[0], "127.0.0.1")
        try:                                                                             # a taken port: one line and code 1
            p = subprocess.run([sys.executable, str(SCRIPT), "--port", str(srv.server_address[1]), "--key-env", NAME],
                               env={**os.environ, NAME: MARK}, capture_output=True, text=True, timeout=60)
        finally:
            srv.server_close()
        self.assertEqual((p.returncode, "is not available" in p.stderr, MARK in p.stdout + p.stderr), (1, True, False))


if __name__ == "__main__":
    unittest.main(verbosity=1)
