"""Maintenance CLI: python3 limgraph/__main__.py <recall|neighbors|link|unlink|rebuild|reembed|refresh|stats> ..."""
from __future__ import annotations

import json
import sys
from pathlib import Path

try:
    from limgraph import core
except ImportError:  # executed by path: python3 .../lim-graph/limgraph/__main__.py
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from limgraph import core  # noqa: E402

USAGE = """lim-graph — the associative layer over the memory

  python3 limgraph/__main__.py recall  "<question>" [--limit N] [--depth N] [--kinds fact,doc]
  python3 limgraph/__main__.py neighbors <node> [--relation rel] [--limit N]
  python3 limgraph/__main__.py link    <src> <dst> <relation> [--note "..."] [--origin said|confirmed|inferred]
  python3 limgraph/__main__.py unlink  --id N | <src> <dst> <relation>
  python3 limgraph/__main__.py rebuild
  python3 limgraph/__main__.py reembed [--force]     make the vectors of the current facts; with the cloud on their texts leave the machine
  python3 limgraph/__main__.py refresh               qmd update, then qmd embed
  python3 limgraph/__main__.py stats [--json]

Node: fact#12, fact:12, entity:Name, doc:<collection>/<path>, session:<id>.
Relations: """ + ", ".join(core.RELATIONS) + """

The command reads the default settings and stores under HERMES_HOME; the plugin settings of Hermes are not visible to it. The
environment variable LIM_GRAPH_SETTINGS — a path to a JSON object with the same keys — replaces the defaults here.
The cloud is off until you allow it: "cloud": true in that file, or LIM_GRAPH_CLOUD=1.
"""


def _flag(args, name, default=None, cast=str):
    if name in args:
        i = args.index(name)
        if i + 1 < len(args):
            return cast(args[i + 1])
    return default


def main(argv: list[str]) -> int:
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(USAGE)
        return 0
    try:
        svc = core.Service(settings=core.env_settings())
    except (OSError, ValueError) as e:
        print(f"lim-graph: the settings of LIM_GRAPH_SETTINGS cannot be read: {e}", file=sys.stderr)
        return 2
    cmd, args = argv[0], [a for a in argv[1:] if not a.startswith("--")]
    if cmd == "recall":
        kinds = _flag(argv, "--kinds")
        print(core.render_recall(svc.recall(args[0] if args else "", limit=_flag(argv, "--limit", 8, int),
                                            depth=_flag(argv, "--depth", 3, int), kinds=kinds.split(",") if kinds else None), svc))
    elif cmd == "neighbors":
        print(json.dumps(svc.neighbors(args[0] if args else "", limit=_flag(argv, "--limit", 20, int),
                                       relation=_flag(argv, "--relation")), ensure_ascii=False, indent=1))
    elif cmd == "link":
        if len(args) < 3:
            print(USAGE)
            return 2
        print(json.dumps(svc.link(args[0], args[1], args[2], note=_flag(argv, "--note", ""), origin=_flag(argv, "--origin", "inferred")),
                         ensure_ascii=False, indent=1))
    elif cmd == "unlink":
        lid = _flag(argv, "--id", None, int)
        print(json.dumps(svc.unlink(link_id=lid, **({} if lid is not None else {"src": args[0], "dst": args[1], "relation": args[2]}))
                         if (lid is not None or len(args) >= 3) else {"error": "--id or src dst relation is required"}, ensure_ascii=False))
    elif cmd == "rebuild":
        print(json.dumps(svc.rebuild(), ensure_ascii=False, indent=1))
    elif cmd == "reembed":
        out = svc.reembed(force="--force" in argv)
        print(json.dumps(out, ensure_ascii=False, indent=1))
        return 1 if out.get("error") else 0
    elif cmd == "refresh":
        out = svc.refresh_index()
        print(json.dumps(out, ensure_ascii=False, indent=1))
        return 1 if any((out.get(step) or {}).get("code") != 0 for step in ("update", "embed")) else 0
    elif cmd == "stats":
        st = svc.stats()
        st.pop("explicit_links", None) if "--json" not in argv and not st.get("explicit_links") else None
        print(json.dumps(st, ensure_ascii=False, indent=1))
    else:
        print(USAGE)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
