"""Replay of real user turns through the same measurement code as the main set.

For every active fact with a source session (fact_versions.src_session_id) the query is what the user said
in that session (messages.role='user') before the fact was recorded; the expectation is fact:<id>. Both
databases are opened read-only. Service messages in the user role are skipped: context compressions arrive
as ``user`` (messages._compressed_summary), inactive rows are not the user's words (messages.active).
Turns after which nothing was recorded are a separate report line — how many facts surface on someone
else's utterance — without a threshold.

The query is the tail of those utterances (MAX_CHARS): token extraction reads a text from its start and
an embedding model takes a limited number of tokens, so a whole session cannot be the query. Utterance text never
reaches the report: only fact ids and counts do.
"""
from __future__ import annotations

import calendar
import collections
import sqlite3
import time

MAX_CHARS = 1500            # tail of the utterances before the recording
RECORDED_AT_IS_UTC = True   # the provider writes recorded_at as a naive UTC timestamp; messages.timestamp is epoch seconds
SAME_SECOND = 1.0           # recorded_at has second resolution: a message of the recording second still precedes the fact

Turn = collections.namedtuple("Turn", "fact_id session_id query n_msgs msg_id")
Alien = collections.namedtuple("Alien", "id session_id query")


class ReplayError(Exception):
    """The transcript cannot be read (the measurement is broken)."""


def _ro(path):
    try:
        c = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5)
        c.execute("pragma query_only=1")
        return c
    except sqlite3.Error:
        return None


def _flag(value) -> bool:
    """SQLite flags are 0/1 integers; text forms are tolerated."""
    return str(value).strip().lower() not in ("", "0", "0.0", "false", "no", "none", "null")


def parse_recorded(text):
    """'2030-01-02 03:04:05[.ffffff]' (also with 'T') → epoch seconds; None when unreadable."""
    try:
        t = time.strptime(str(text).strip().replace("T", " ")[:19], "%Y-%m-%d %H:%M:%S")
    except (ValueError, TypeError):
        return None
    return calendar.timegm(t) if RECORDED_AT_IS_UTC else time.mktime(t)


def tail(texts) -> str:
    """Last utterances within MAX_CHARS, in order."""
    parts, total = [], 0
    for text in reversed(texts):
        if total >= MAX_CHARS:
            break
        parts.append(text)
        total += len(text) + 1
    return "\n".join(reversed(parts))[-MAX_CHARS:]


def load(facts_db, state_db) -> dict:
    """Read-only: {"facts", "turns": [Turn], "alien": [Alien], "skipped": {reason: count}}."""
    f, s = _ro(facts_db), _ro(state_db)
    if f is None:
        raise ReplayError(f"the fact base did not open: {facts_db}")
    if s is None:
        raise ReplayError(f"the state base cannot be read: {state_db}")
    try:
        cols = [r[1] for r in s.execute("pragma table_info(messages)")]
        missing = [x for x in ("id", "session_id", "role", "content", "timestamp") if x not in cols]
        if missing:
            raise ReplayError("messages: no columns " + ", ".join(missing))
        flags = [x for x in ("_compressed_summary", "active") if x in cols]
        facts = f.execute("select fact_id, src_session_id, recorded_at from fact_versions where status='current' "
                          "and src_session_id is not null and trim(src_session_id)<>'' order by fact_id").fetchall()
        sessions = {r[0] for r in s.execute("select id from sessions")}
        by_session = collections.defaultdict(list)
        for fid, sid, rec_at in facts:
            by_session[sid].append((fid, rec_at))
        names = ["id", "content", "timestamp"] + flags
        select = "select " + ", ".join(names) + " from messages where session_id=? and role='user' order by id"
        turns, alien, skipped = [], [], collections.Counter()
        for sid, items in sorted(by_session.items()):
            if sid not in sessions:
                skipped["the source session is not in the state base"] += len(items)
                continue
            msgs = []
            for row in s.execute(select, (sid,)).fetchall():
                rec = dict(zip(names, row))
                if "_compressed_summary" in rec and _flag(rec["_compressed_summary"]):
                    continue          # a context compression arrives in the user role: not the user's words
                if "active" in rec and rec["active"] is not None and not _flag(rec["active"]):
                    continue          # an inactive row is not part of the transcript
                text = rec["content"].strip() if isinstance(rec["content"], str) else ""
                ts = rec["timestamp"]
                if not text or isinstance(ts, bool) or not isinstance(ts, (int, float)):
                    continue
                msgs.append((rec["id"], text, float(ts)))
            turn_ids = set()
            for fid, rec_at in items:
                t_rec = parse_recorded(rec_at)
                if t_rec is None:
                    skipped["the recording time was not parsed"] += 1
                    continue
                before = [m for m in msgs if m[2] < t_rec + SAME_SECOND]
                if not before:
                    skipped["no user turns before the record"] += 1
                    continue
                turns.append(Turn(fid, sid, tail([m[1] for m in before]), len(before), before[-1][0]))
                turn_ids.add(before[-1][0])
            alien += [Alien(m[0], sid, m[1][-MAX_CHARS:]) for m in msgs if m[0] not in turn_ids]
    except sqlite3.Error as e:
        raise ReplayError(f"the bases are read with an error: {e}") from e
    finally:
        f.close()
        s.close()
    return {"facts": len(facts), "turns": turns, "alien": alien, "skipped": dict(skipped)}


def run_replay(svc, cli, limit, channels, hit, k: int = 5) -> dict:
    """Replay through ``channels`` — the same function the main set is measured with.
    A replayed fact is found when it is in the seeds or the graph results; qmd holds documents, not facts."""
    data = load(svc.p["facts_db"], svc.p["state_db"])
    limit = max(0, int(limit))
    rows = []
    for t in data["turns"][:limit]:
        expect = [f"fact:{t.fact_id}"]
        ch = channels(svc, cli, t.query, f"the replay fact:{t.fact_id}")
        rows.append({"fact_id": t.fact_id, "msgs": t.n_msgs,
                     "assoc_seeds": hit(expect, ch["assoc_seeds"], []),
                     "assoc_all": hit(expect, ch["assoc_all"], [])})
    alien_turns = alien_with = alien_hits = 0
    for m in data["alien"][:limit]:
        ch = channels(svc, cli, m.query, f"a turn without a record {m.session_id[:8]}/{m.id}")
        found = {n for n in ch["seeds"][:k] + ch["results"][:k] if svc._nodes.get(n, {}).get("kind") == "fact"}
        alien_turns += 1
        alien_with += bool(found)
        alien_hits += len(found)
    return {"limit": limit, "facts_with_session": data["facts"], "turns": len(data["turns"]), "rows": rows,
            "hit_seeds": sum(r["assoc_seeds"] for r in rows), "hit_all": sum(r["assoc_all"] for r in rows),
            "misses": [r["fact_id"] for r in rows if not r["assoc_all"]],
            "alien_turns_total": len(data["alien"]), "alien_turns": alien_turns,
            "alien_with_fact": alien_with, "alien_fact_hits": alien_hits,
            "skipped": data["skipped"], "max_chars": MAX_CHARS}
