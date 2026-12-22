"""Hermes plugin: associative memory tools over the memory stores of the assistant (see README.md)."""
from __future__ import annotations

import json

from .limgraph import VERSION, embed_proxy
from .limgraph.core import DEFAULTS, RELATIONS, Service, render_recall, _is_off
from .limgraph.secrets import api_key, cloud_allowed

_TOOLSET = "lim-graph"
_svc: Service | None = None
# Every setting of limgraph.core.DEFAULTS is read from the plugin settings (plugins.entries.lim-graph.settings.<key>).
_SETTINGS = tuple(DEFAULTS)


def _service(ctx) -> Service:
    global _svc
    if _svc is None:
        _svc = Service(settings={k: ctx.get_config(k) for k in _SETTINGS})
    return _svc


def _obj(props: dict, required: list[str], description: str) -> dict:
    return {"name": "", "description": description,
            "parameters": {"type": "object", "properties": props, "required": required, "additionalProperties": False}}


_NODE = {"type": "string", "description": "Node reference: fact#12, entity:Name, doc:<collection>/<path>, session:<id>."}

_RECALL = _obj({
    "query": {"type": "string", "description": "Question or topic in any wording."},
    "limit": {"type": "integer", "description": "Max associated items beyond the direct hits (default 8)."},
    "depth": {"type": "integer", "description": "Hops to walk from the hits, 1-4 (default 3)."},
    "kinds": {"type": "array", "items": {"type": "string", "enum": ["fact", "entity", "doc", "session"]},
              "description": "Which kinds to return (default all)."},
}, ["query"], "Associative recall over the memory: starts from facts, documents and sessions that match the query and spreads "
   "through shared entities, meaning-neighbours and explicit links. Use for 'what is connected with X', 'how was X done', "
   "when plain recall is sparse, or to see why things are related. Returns each item with the path that led to it.")

_NEIGHBORS = _obj({"node": _NODE, "limit": {"type": "integer", "description": "Default 20."},
                   "relation": {"type": "string", "description": "Only this relation: ent, knn, mention or an explicit one."}},
                  ["node"], "List what a memory node is connected to: facts about an entity, documents and sessions mentioning it, "
                  "similar facts, explicit links.")

_LINK = _obj({"src": _NODE, "dst": _NODE,
              "relation": {"type": "string", "enum": list(RELATIONS), "description": "used_for, depends_on, part_of, alternative_to, caused_by, learned_from, same_as, related_to."},
              "note": {"type": "string", "description": "Optional one-line reason or condition."},
              "origin": {"type": "string", "enum": ["said", "confirmed", "inferred"], "description": "Default inferred."}},
             ["src", "dst", "relation"], "Write an explicit typed link between two memory nodes (fact, entity, document, session). "
             "Use when the user states a relation or the assistant has verified one; this is the only part of the graph that is not rebuilt automatically.")

_UNLINK = _obj({"link_id": {"type": "integer", "description": "Id from assoc_link or assoc_stats."},
                "src": _NODE, "dst": _NODE, "relation": {"type": "string"}},
               [], "Remove an explicit link by id, or by src, dst and relation.")

_REBUILD = _obj({}, [], "Rebuild the associative graph from the source stores now (facts, qmd documents, session transcripts, explicit links).")

_STATS = _obj({}, [], "Graph state: node and edge counts, build time, staleness, explicit links, hub entities.")


def _recall(args, **kwargs):
    svc = _svc
    kinds = args.get("kinds") or None
    return render_recall(svc.recall(args.get("query", ""), limit=int(args.get("limit") or 8),
                                    depth=int(args.get("depth") or 3), kinds=kinds), svc)


def _neighbors(args, **kwargs):
    svc = _svc
    return json.dumps(svc.neighbors(args.get("node", ""), limit=int(args.get("limit") or 20), relation=args.get("relation")),
                      ensure_ascii=False)


def _link(args, **kwargs):
    return json.dumps(_svc.link(args.get("src", ""), args.get("dst", ""), args.get("relation", ""),
                                note=args.get("note", ""), origin=args.get("origin", "inferred")), ensure_ascii=False)


def _unlink(args, **kwargs):
    lid = args.get("link_id")
    return json.dumps(_svc.unlink(link_id=int(lid) if lid is not None else None, src=args.get("src", ""),
                                  dst=args.get("dst", ""), relation=args.get("relation", "")), ensure_ascii=False)


def _rebuild(args, **kwargs):
    return json.dumps(_svc.rebuild(), ensure_ascii=False)


def _stats(args, **kwargs):
    return json.dumps(_svc.stats(), ensure_ascii=False)


def register(ctx) -> None:
    svc = _service(ctx)
    for name, schema, handler, desc in (
        ("assoc_recall", _RECALL, _recall, "Associative recall over memory"),
        ("assoc_neighbors", _NEIGHBORS, _neighbors, "Neighbours of a memory node"),
        ("assoc_link", _LINK, _link, "Write an explicit typed link"),
        ("assoc_unlink", _UNLINK, _unlink, "Remove an explicit link"),
        ("assoc_rebuild", _REBUILD, _rebuild, "Rebuild the associative graph"),
        ("assoc_stats", _STATS, _stats, "Graph state"),
    ):
        s = dict(schema, name=name)
        ctx.register_tool(name=name, toolset=_TOOLSET, schema=s, handler=handler, description=desc)
    _start_embed_proxy(ctx, svc)
    return svc


def _start_embed_proxy(ctx, svc) -> bool:
    """The adapter of the embeddings for qmd (``limgraph/embed_proxy.py``): 127.0.0.1:<``embed_proxy_port``> (8199 by
    default), a daemon thread from here, stopped on unload. It is started only when the cloud is allowed (the
    setting ``cloud``), the key of ``api_key_env`` is known and the setting ``embed_proxy`` does not say «no»: without the key it could answer nothing but an error, so no port is taken.
    ``embed_proxy_concurrency`` — the upstream calls at once, ``embed_provider_order`` — the provider behind the router. A
    busy port is one note in the log — the plugin keeps working."""
    key_name, cloud = str(svc.s.get("api_key_env") or ""), svc.s.get("cloud")
    if not cloud_allowed(cloud) or _is_off(svc.s.get("embed_proxy")) or not api_key(key_name, cloud).strip():
        return False
    started = embed_proxy.start(svc.s.get("embed_proxy_port"), key_name=key_name, max_inflight=svc.s.get("embed_proxy_concurrency"),
                                provider_order=svc.s.get("embed_provider_order"), cloud=cloud)
    on_unload = getattr(ctx, "on_unload", None)      # the unload hook of Hermes; without it the thread ends with the process
    if callable(on_unload):
        on_unload(embed_proxy.stop)
    return started


__all__ = ["register", "VERSION"]
