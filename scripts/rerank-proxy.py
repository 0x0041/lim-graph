#!/usr/bin/env python3
"""Loopback adapter: keyless rerank calls of a local client -> a cloud reranker, with the key added.

Some clients of a reranker (a memory plugin that speaks the Cohere format, for one) send no Authorization header, so they
cannot call a cloud provider themselves. They call ``http://127.0.0.1:<port>/v1/rerank``; this process adds the key and the
model and passes the query and the documents on. THE TEXTS LEAVE THE MACHINE: they go to the provider behind ``--upstream``.

Every parameter is an option or a variable of the environment (the option wins):

    --port      RERANK_PROXY_PORT      8189
    --upstream  RERANK_PROXY_UPSTREAM  https://openrouter.ai/api/v1/rerank
    --model     RERANK_PROXY_MODEL     mongodb/rerank-3
    --key-env   RERANK_PROXY_KEY_ENV   OPENROUTER_API_KEY    the NAME of the variable that holds the key
    --env-file  RERANK_PROXY_ENV_FILE  $HERMES_HOME/.env     read when the environment does not hold that variable

The key itself is never an option (a command line is visible to every process). It is read on every call, so a rotated key
needs no restart, and it is never printed, logged or answered; nor are the queries and the documents. The process listens on
127.0.0.1 only. ``GET /health`` answers ``{"status":"ok"}`` without calling the provider.

Standard library only. Run: python3 scripts/rerank-proxy.py
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HOST = "127.0.0.1"                    # not a parameter: whoever reaches the port spends the key
PORT = 8189
UPSTREAM = "https://openrouter.ai/api/v1/rerank"
MODEL = "mongodb/rerank-3"
KEY_ENV = "OPENROUTER_API_KEY"
MAX_BODY = 1024 * 1024                # of a request
MAX_ANSWER = 8 * 1024 * 1024          # of the provider
UPSTREAM_TIMEOUT = 10


def default_env_file() -> Path:
    return Path(os.environ.get("HERMES_HOME") or Path.home() / ".hermes") / ".env"


def api_key(name: str, env_file: Path) -> str:
    """The value of the variable ``name``: the environment first, then the env file; ``""`` when neither holds it."""
    value = os.environ.get(name, "").strip()
    if value:
        return value
    try:
        text = Path(env_file).read_text(encoding="utf-8")
    except (OSError, ValueError):
        return ""
    found = re.findall(r"^[ \t]*(?:export[ \t]+)?" + re.escape(name) + r"[ \t]*=(.*)$", text, re.M)
    values = [v.strip().strip("'\"") for v in found]
    return next((v for v in reversed(values) if v), "")      # the last one wins, as in dotenv


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """urllib repeats the Authorization header at the address of a redirect: a redirect is an error here."""

    def redirect_request(self, *args, **kwargs):
        return None


_open = urllib.request.build_opener(_NoRedirect).open


class Handler(BaseHTTPRequestHandler):
    timeout = 15

    def log_message(self, *args):
        pass

    def answer(self, status: int, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def fail(self, status: int, why: str) -> None:
        """``why`` is a fixed text, a status code or the name of an exception — never its message: the message may quote a header."""
        print(f"rerank-proxy: {status} {why}", flush=True)
        self.answer(status, json.dumps({"error": {"message": why}}).encode())

    def do_GET(self):
        if self.path == "/health":
            self.answer(200, b'{"status":"ok"}')
        else:
            self.fail(404, "not found")

    def do_POST(self):
        srv = self.server
        # A web page must not be able to spend the key through this port: a browser sends Origin, and a name rebound to
        # 127.0.0.1 arrives with another Host.
        if self.headers.get("Origin") or self.headers.get("Host") != f"{HOST}:{srv.server_address[1]}":
            return self.fail(403, "local clients only")
        if self.path != "/v1/rerank":
            return self.fail(404, "not found")
        try:
            size = int(self.headers.get("Content-Length", ""))
            if not 0 < size <= MAX_BODY:
                raise ValueError
            asked = json.loads(self.rfile.read(size))
            body = {"model": srv.model, "query": asked["query"], "documents": asked["documents"]}
            if "top_n" in asked:
                body["top_n"] = asked["top_n"]
        except (OSError, ValueError, KeyError, TypeError):
            return self.fail(400, "bad request")
        key = api_key(srv.key_env, srv.env_file)
        if not key:
            return self.fail(503, f"no key: {srv.key_env} is set neither in the environment nor in the env file")
        try:
            request = urllib.request.Request(srv.upstream, json.dumps(body).encode(),
                                             {"Authorization": "Bearer " + key, "Content-Type": "application/json"})
            with _open(request, timeout=UPSTREAM_TIMEOUT) as response:
                results = json.loads(response.read(MAX_ANSWER))["results"]
            out = [{"index": int(r["index"]), "relevance_score": float(r["relevance_score"])} for r in results]
        except urllib.error.HTTPError as error:
            error.close()
            return self.fail(502, f"upstream HTTP {error.code}")
        except (OSError, ValueError, KeyError, TypeError, http.client.HTTPException) as error:
            return self.fail(502, f"upstream {type(error).__name__}")
        self.answer(200, json.dumps({"model": srv.model, "results": out}).encode())


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, port: int, upstream: str, model: str, key_env: str, env_file: Path):
        self.upstream, self.model, self.key_env, self.env_file = upstream, model, key_env, Path(env_file)
        super().__init__((HOST, port), Handler)

    def handle_error(self, request, client_address):
        """A client that went away is one line, not a traceback."""
        print(f"rerank-proxy: connection dropped ({type(sys.exc_info()[1]).__name__})", flush=True)


def _upstream(value: str) -> str:
    """An address the key may be sent to: https, or plain http on the loopback (another adapter, a test)."""
    parts = urllib.parse.urlsplit(value)
    if not parts.hostname or parts.username or parts.password \
            or not (parts.scheme == "https" or (parts.scheme == "http" and parts.hostname in ("127.0.0.1", "localhost", "::1"))):
        raise argparse.ArgumentTypeError("an https address is needed (http only on the loopback, no user or password in it)")
    return value


def _name(value: str) -> str:
    """The name of a variable. The refusal does not repeat the value: a key pasted here by mistake must not reach the terminal."""
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}", value):
        raise argparse.ArgumentTypeError("the name of an environment variable is needed, not its value")
    return value


def _port(value: str) -> int:
    if not value.isdigit() or int(value) > 65535:
        raise argparse.ArgumentTypeError("a port 0-65535 is needed")
    return int(value)


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    env = os.environ.get
    ap = argparse.ArgumentParser(description="Loopback adapter that adds the key to rerank calls. The texts go to the provider behind --upstream.")
    ap.add_argument("--port", type=_port, default=env("RERANK_PROXY_PORT") or str(PORT))
    ap.add_argument("--upstream", type=_upstream, default=env("RERANK_PROXY_UPSTREAM") or UPSTREAM)
    ap.add_argument("--model", default=env("RERANK_PROXY_MODEL") or MODEL)
    ap.add_argument("--key-env", type=_name, default=env("RERANK_PROXY_KEY_ENV") or KEY_ENV, help="the NAME of the variable that holds the key")
    ap.add_argument("--env-file", type=Path, default=env("RERANK_PROXY_ENV_FILE") or str(default_env_file()))
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    a = parse(argv)
    try:
        srv = Server(a.port, a.upstream, a.model, a.key_env, a.env_file)
    except OSError as error:
        print(f"rerank-proxy: port {a.port} is not available ({type(error).__name__})", file=sys.stderr)
        return 1
    print(f"rerank-proxy: listening on {HOST}:{srv.server_address[1]}, model {a.model}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
