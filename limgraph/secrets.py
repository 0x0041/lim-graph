"""A secret of the environment for the plugin: the key of a provider by the name of its variable.

Hermes keeps the keys of the providers out of the terminal on purpose, so a plugin that runs inside the gateway reads them
the way Hermes does: ``os.environ`` first, then the environment file of Hermes through ``hermes_cli.config.load_env``. The
value goes to the caller only: it is never logged, never written into a file, never put into the output of a tool or of a
recall. ``""`` when neither source holds it — the caller decides what that means.

The consent stands here, before the key is looked for: a key that lies in the environment for another program is not a
permission to send the memory to a third party. ``api_key`` answers ``""`` without reading anything until the cloud is allowed —
the plugin setting ``cloud``, or the variable LIM_GRAPH_CLOUD for a run outside Hermes. Every cloud call of the package needs a
key from here, so there is no way around it; a caller that forgets to hand its setting over gets the closed door, not the open one.
"""
from __future__ import annotations

import os

CLOUD_ENV = "LIM_GRAPH_CLOUD"
_ENV: dict | None = None      # the environment file of Hermes, read once per process: a rotated key needs a restart


def cloud_allowed(value=None) -> bool:
    """Has the owner allowed the cloud? ``value`` — the setting ``cloud`` of the caller; None (or an empty text) — it says
    nothing, and the variable LIM_GRAPH_CLOUD is asked. Only a clear «yes» counts (true, on, yes, 1): anything else is «no»."""
    if value is None or value == "":
        value = os.environ.get(CLOUD_ENV, "")
    return value is True or str(value).strip().lower() in ("true", "on", "yes", "1")


def api_key(name: str, cloud=None) -> str:
    """The value of the environment variable ``name``: ``os.environ``, else the environment file of Hermes; ``""`` when
    neither holds it (also outside the gateway, where hermes_cli is not importable) — and always ``""``, with nothing read, while
    the cloud is not allowed (``cloud`` — the setting of the caller, ``cloud_allowed``). Never log or print what it returns."""
    if not cloud_allowed(cloud):
        return ""
    if not isinstance(name, str) or not name.strip():
        return ""
    name = name.strip()
    value = os.environ.get(name, "")
    if value:
        return value
    global _ENV
    if _ENV is None:
        try:
            from hermes_cli.config import load_env      # the gateway: the keys live in ~/.hermes/.env, not in the terminal
            _ENV = load_env() or {}
        except Exception:  # noqa: BLE001 — outside the gateway (the tests, a terminal without Hermes): no key, no traceback
            _ENV = {}
    value = _ENV.get(name, "")
    return value if isinstance(value, str) else (str(value) if value else "")


def qmd_env(name: str = "OPENROUTER_API_KEY", cloud=None) -> dict | None:
    """``os.environ`` plus the named key when it is known — for the ``qmd`` subprocesses once the index moved to a remote
    embedder (``embedOptions.apiKeyEnv`` of the qmd config names the same variable); ``None`` — inherit as before, when the
    key is not known (the local embedder needs none). While the cloud is not allowed the variable is taken OUT of the
    environment of the child: a qmd with a remote embedder must not send the question away on the call of this plugin. The key
    travels to the child only: never logged."""
    if not cloud_allowed(cloud):
        return {k: v for k, v in os.environ.items() if k != name} if name in os.environ else None
    key = api_key(name, cloud)
    return {**os.environ, name: key} if key else None
