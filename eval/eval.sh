#!/bin/sh
# Recall measurement: assoc_recall (direct hits and everything together) against qmd search on a question set,
# negative questions («did it make something up») and — with --replay N — a replay of real user turns.
# Run: sh eval.sh [--replay N] [--json]
#   --replay N  replay at most N real turns and N turns without a record (the user's turns of state.db, read-only)
#   --json      print the result machine-readable instead of the table
# Writes eval-report.md and baseline.json next to itself (--baseline — only a path inside the eval/ directory).
# Exit code: 0 — passed;
#             1 — regression (a new miss, a false positive, a replay failure, an added known miss);
#             2 — broken measurement (no interpreter, a channel fell or the run crashed, qmd returned an error or nothing,
#                 a base did not open, the set is truncated against the reference, the reference was hand-edited,
#                 known misses above a third). On code 2 the reference is not saved.
# LIM_PY — the path to another interpreter (the one of the Hermes environment has numpy); LIM_QMD_CLI — another qmd command (tests).
PY="${LIM_PY:-python3}"
DIR=$(cd "$(dirname "$0")" && pwd)
if ! command -v "$PY" >/dev/null 2>&1 && [ ! -x "$PY" ]; then
  echo "broken measurement: no interpreter — $PY" >&2
  exit 2
fi
exec "$PY" "$DIR/eval.py" "$@"
