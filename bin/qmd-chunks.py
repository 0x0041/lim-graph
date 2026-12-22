"""The CLI of the semantic pieces of the qmd index as a command: ``python3 bin/qmd-chunks.py generate [collection…] | status |
init [collection…] | switch`` — the same as ``python3 limgraph/chunks.py …``. An update hook of index.yml may name the module
itself; this file is a stable name for a hand run."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from limgraph.chunks import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
