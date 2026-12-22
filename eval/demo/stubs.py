"""Stand-ins of the embeddings and of the reranker for the demonstration only (standard library, loopback, no models).

embeddings   a bag of words hashed into 256 numbers (stub_qmd.embed);
reranker     the share of the question's words found in the document, in the Cohere format (stub_qmd.overlap).

They make the pipeline run on any machine and give the same numbers every time. They say nothing about how well real models
would find anything.
"""
from __future__ import annotations

import http.server
import json
import threading

from stub_qmd import embed, overlap


class _Handler(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        if self.path.endswith("/rerank"):
            out = {"results": [{"index": i, "relevance_score": overlap(str(body.get("query")), str(d))}
                               for i, d in enumerate(body.get("documents") or [])]}
        else:
            texts = body.get("input")
            texts = [texts] if isinstance(texts, str) else texts or []
            out = {"data": [{"index": i, "embedding": embed(str(t))} for i, t in enumerate(texts)]}
        raw = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *args):
        pass


def serve() -> tuple:
    """(the server, its address): the embeddings at /v1/embeddings, the reranker at /v1/rerank, on a free port of 127.0.0.1."""
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, "http://127.0.0.1:%d/v1" % server.server_address[1]
