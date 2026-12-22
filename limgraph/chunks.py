"""Semantic chunks of the documents of the qmd index: a document is cut where its text ends a thought, not where a counter of
characters runs out. ``docs.py`` and ``core.py`` map a piece back to its original.

Why: qmd 2.9 cuts a document by constants of its code (``dist/store.js``: 3 600 characters a chunk, an overlap of 540, a
window of 800 characters for a «natural break»; neither ``index.yml`` nor the CLI has a setting for it). On long paragraphs
the break is often not found: a chunk ends in the middle of a line, starts with a continuation, cuts a word, a number or a
row of a table, and every chunk repeats the tail of its neighbour.

What: the PIECES of a document. ``generate`` reads the originals of a collection (the manifest ``chunks.json`` names the
directory of the originals, the patterns and the ignores — the same glob syntax as qmd), cuts every document by
``split_markdown`` and writes the pieces under ``<root>/<collection>/<path of the original without .md>.<NN>.md`` — keep the
root outside the directories of your documents (derived data: rebuilt from the originals, never a note, never a document in
a backup). qmd indexes the pieces alone (``switch_config`` points the collection at the root and adds the hook ``update:``
that runs ``generate <collection>`` before every re-index of the collection); ``docs.py`` maps every hit back to the
original. Incremental by nature: a changed original (mtime, size) is cut again and only its pieces are rewritten; a deleted
one — its pieces are removed (only inside the root, only names of pieces, only files whose ``source:`` names the original);
an unchanged one is not touched; two runs write nothing the second time.

A file of a piece (deterministic — a function of the text of the original alone, so an appended journal does not re-index
its earlier pieces):

    ---
    source: "<collection>/<path of the original>"
    chunk: <N>
    offset: <where the body of the piece starts in the original>
    section: "<H2 › H3 …>"          ← only when the trace is not empty; a JSON string
    <the other keys of the frontmatter of the original, line by line, in every piece>
    ---
    # <the title of the original by the rule of qmd>

    <the body of the piece — an exact slice of the original>

The rules of the cut:

* the boundary is the end of a sentence; the preferred boundaries are the headings of markdown and the ends of paragraphs;
* the body of a piece is 800–1 800 characters — soft: a whole structural element that is longer is not cut (a code block,
  a row of a table, a list item with its indented continuation), a short tail of a section joins the next one rather than
  making a piece of three lines; a piece shorter than 300 characters joins a neighbour of the same section;
* never cut a word, a number, a date, a version, a URL, a path, a ``[[wikilink]]``, a row of a table, a list item from its
  continuation, a code block shorter than the limit (a longer one — by the lines of the code, every piece a whole fenced
  block), a heading from what follows it; the rules of a sentence end are those of ``textcut`` (shared with the embedding
  adapter: a period of an abbreviation, a number, a path or a link is not the end; never inside a pair that closes);
* every piece carries the trace of the headings of its section (``section`` — the context, as the breadcrumbs of a file)
  and the title of the document as its H1 (qmd adds the title to the text it embeds);
* an overlap — the last sentence of the previous piece as a quoted line, at most 15 % of that piece — only where the
  boundary fell inside a long block that had to be cut: at a clean structural boundary an overlap mostly adds duplicates;
  a table cut by its rows repeats its header instead; code pieces do not overlap.

Not done here: an LLM-written context prefix before the body of a piece (the idea of Anthropic's Contextual Retrieval) —
``Chunk.context_note`` is the empty place for it.

Standard library only; Python 3.9+. The locks use ``fcntl``: macOS and Linux. The module works as ``limgraph.chunks`` and as a
script (``python3 limgraph/chunks.py generate <collection>``); it imports nothing of the package but the rules of the cut
(``textcut``, one code with the embedding adapter).
"""
from __future__ import annotations

import bisect
import errno
import fcntl
import json
import os
import re
import shlex
import stat
import sys
import time
from dataclasses import dataclass
from pathlib import Path

try:
    from . import textcut
except ImportError:                          # noqa: SIM105 — as a script: python3 limgraph/chunks.py generate <collection>
    import textcut  # type: ignore

MIN = 800              # characters of a piece below which the next unit is taken even past MAX (the limit is soft)
MAX = 1800             # characters of the body of a piece (the frontmatter and the H1 are not counted)
MIN_CHARS = MIN        # the names split_markdown takes its defaults from
MAX_CHARS = MAX
HARD_MAX = 3300        # a single sentence longer than this is cut by lines, then by words: qmd would cut it itself otherwise
OVERLAP_SHARE = 0.15   # an overlap — only where a long block had to be cut — is at most this share of the previous piece
OVERLAP_MIN = 40       # …and never shorter than this: a tail of a few characters is no context
REGULAR_MIN = 300      # size regularisation: a piece shorter than this joins a neighbour of the same section when there is one
SECTION_SEP = " › "    # the headings of the section in «section»
CHUNK_RX = re.compile(r"^(?P<stem>.+)\.(?P<n>\d{2,3})\.md$")      # the name of a piece: <stem>.<NN>.md
TITLE_RX = re.compile(r"^ {0,3}##?\s+(.+?)\s*#*\s*$", re.M)       # the title by the rule of qmd: the first «# » or «## » line
MANIFEST, STATE, LOCK = "chunks.json", "state.json", ".lock"
OWN_KEYS = ("source", "chunk", "section", "offset")  # the keys of the frontmatter of a piece; a collision sends the block of the original into the body
LOCK_WAIT = 300        # seconds to wait for the lock of the root, then — exit 0 with a warning (qmd must not stop)
SKIP_HEADINGS = ("Turn log",)   # the headings whose sections give NO pieces: automatic verbatim excerpts. A journal section that quotes the
                                # messages of the day word for word holds the questions themselves, and a piece of it would answer a question
                                # with that very question. The rest of the document is cut as before
RULE_STAMP = "2|" + "|".join(SKIP_HEADINGS)   # the cut rule as the state remembers it, per collection (state.json, ``_rules``): when it changes, every original of the collection is cut again once
TERMINATORS = ".!?…。！？"

_FENCE = re.compile(r" {0,3}(`{3,}|~{3,})")
_HEADING = re.compile(r" {0,3}(#{1,6})\s+(.+?)\s*#*\s*\Z")
_HR = re.compile(r" {0,3}([-*_])(?:[ \t]*\1){2,}[ \t]*\Z")
_LIST = re.compile(r"[ \t]*([-*+]|\d{1,9}[.)])[ \t]+\S")
_ROW = re.compile(r"[ \t]*\|")
_SEP_ROW = re.compile(r"[ \t]*\|?[ \t:|-]+(?:\|[ \t:|-]+)*\|?[ \t]*\Z")
_QUOTE = re.compile(r"[ \t]*>")


@dataclass
class Chunk:
    """One semantic chunk: an exact slice of the source (``text[start:end]``) with what the rendering adds around it."""
    start: int
    end: int
    context: tuple = ()       # the headings above the chunk, outermost first, without the title of the document
    overlap: str = ""         # the tail of the previous piece — a forced cut of a long block
    prefix: str = ""          # the fence of a code piece, the header of a table, the indent of a continuation of a list item
    suffix: str = ""          # the closing fence of a code piece
    context_note: str = ""    # a place for an LLM-written context prefix (Anthropic Contextual Retrieval) — empty until that step is decided
    text: str = ""            # the whole text of the chunk as indexed (the title and the header not included)
    synthetic: bool = False   # the text is not a slice of the source (a giant row of a table rewritten as a list)

    def __len__(self) -> int:
        return len(self.text)


@dataclass
class _Unit:
    kind: str                 # front | heading | hr | code | table | item | quote | para
    start: int
    end: int
    sticky: bool = False      # goes with what follows it: frontmatter, a heading, a horizontal rule
    overlap: str = ""
    prefix: str = ""
    suffix: str = ""
    level: int = 0
    context: tuple = ()       # the headings above the unit (for a heading: above it)
    extra: int = 0            # how many more pieces follow in the same block (a forced cut)
    synthetic: str = ""       # the text of the unit when it is not a slice of the source (a giant row of a table as a list)


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" \t"))


def _fence_closes(bare: str, marker: str) -> bool:
    return re.match(r" {0,3}" + re.escape(marker[0]) + "{" + str(len(marker)) + r",}[ \t]*\Z", bare) is not None


def _title(text: str, fallback: str = "") -> str:
    """The title of a markdown document by the rule of qmd (``dist/store.js``: extractTitle — the first line «# » or «## »;
    «Notes» alone steps over to the next ``##``), else the first heading of any level, else ``fallback`` (the name of the
    file without ``.md``). The pieces of a document carry it as their H1, so qmd titles them as it titled the original."""
    first = None
    for line in text.splitlines()[:5000]:
        if re.match(r" {0,3}##?\s+\S", line):
            m = re.match(r" {0,3}##?\s+(.+?)\s*#*\s*\Z", line)
            title = (m.group(1) if m else "").strip()
            if title in ("📝 Notes", "Notes"):
                first = first or title
                continue
            return title
        m = _HEADING.match(line)
        if m and first is None:
            first = m.group(2).strip()
    return first or fallback


def _blocks(text: str) -> list[_Unit]:
    """The structural units of a markdown document, in order: frontmatter, headings, horizontal rules, code blocks, tables
    (one unit per row), lists (one unit per item with its continuation), quotes, paragraphs. Offsets are those of ``text``;
    blank lines belong to no unit."""
    lines = text.splitlines(keepends=True)
    offs: list[int] = []
    p = 0
    for ln in lines:
        offs.append(p)
        p += len(ln)
    n = len(lines)

    def bare(k: int) -> str:
        return lines[k].rstrip("\r\n")

    def end_of(k: int) -> int:
        return offs[k] + len(lines[k])

    out: list[_Unit] = []
    crumb: list[tuple[int, str]] = []
    i = 0
    if n and bare(0) == "---":
        j = 1
        while j < n and bare(j) not in ("---", "..."):
            j += 1
        if j < n:
            out.append(_Unit("front", 0, end_of(j), sticky=True))
            i = j + 1
    while i < n:
        s = bare(i)
        t = s.strip()
        if not t:
            i += 1
            continue
        ctx = tuple(title for _, title in crumb)
        m = _FENCE.match(s)
        if m:
            j = i + 1
            while j < n and not _fence_closes(bare(j), m.group(1)):
                j += 1
            out.append(_Unit("code", offs[i], end_of(j) if j < n else len(text), context=ctx))
            i = j + 1
            continue
        if t.startswith("<!--") and "-->" not in t:
            j = i
            while j < n and "-->" not in bare(j):
                j += 1
            out.append(_Unit("para", offs[i], end_of(j) if j < n else len(text), context=ctx))
            i = j + 1
            continue
        m = _HEADING.match(s)
        if m:
            level = len(m.group(1))
            while crumb and crumb[-1][0] >= level:
                crumb.pop()
            out.append(_Unit("heading", offs[i], end_of(i), sticky=True, level=level, context=ctx))
            crumb.append((level, m.group(2).strip()))
            i += 1
            continue
        if _HR.match(s):
            out.append(_Unit("hr", offs[i], end_of(i), sticky=True, context=ctx))
            i += 1
            continue
        if _ROW.match(s):
            j = i + 1
            while j < n and _ROW.match(bare(j)):
                j += 1
            out.append(_Unit("table", offs[i], end_of(j - 1), context=ctx))
            i = j
            continue
        if _LIST.match(s):
            top = _indent(s)
            j = i
            start = offs[i]
            while j < n:
                s2 = bare(j)
                t2 = s2.strip()
                if not t2:
                    k = j + 1
                    while k < n and not bare(k).strip():
                        k += 1
                    if k < n and (_indent(bare(k)) > 0 or _LIST.match(bare(k))):
                        j = k
                        continue
                    break
                if _FENCE.match(s2) or _HEADING.match(s2) or _ROW.match(s2) or _QUOTE.match(s2):
                    break
                if _LIST.match(s2) and _indent(s2) == top:
                    if offs[j] > start:
                        out.append(_Unit("item", start, offs[j], context=ctx))
                    start = offs[j]
                j += 1
            if j >= n:
                j = n
            out.append(_Unit("item", start, end_of(j - 1), context=ctx))
            i = j
            continue
        if _QUOTE.match(s):
            j = i + 1
            while j < n and _QUOTE.match(bare(j)):
                j += 1
            out.append(_Unit("quote", offs[i], end_of(j - 1), context=ctx))
            i = j
            continue
        j = i + 1
        while j < n:
            s2 = bare(j)
            if (not s2.strip() or _FENCE.match(s2) or _HEADING.match(s2) or _HR.match(s2) or _ROW.match(s2)
                    or _QUOTE.match(s2) or (_LIST.match(s2) and _indent(s2) == 0)):
                break
            j += 1
        out.append(_Unit("para", offs[i], end_of(j - 1), context=ctx))
        i = j
    return out


def _prose_pieces(text: str, start: int, end: int, limit: int, prefix_at) -> list[tuple[int, int, str, str]]:
    """The ranges of the pieces of a prose block ``text[start:end]`` longer than ``limit``: every piece ends at the end of a
    sentence nearest before ``limit`` (not nearer than ``limit // 2``); a sentence longer than ``limit`` stays whole up to
    ``HARD_MAX``; what has no sentence end at all (a log, a list of paths) is cut by the ends of its lines, then by the
    ends of words — never inside a word. Returns [(start, end, overlap, prefix)] — the overlap is the last sentence of the
    previous piece (at most ``OVERLAP_SHARE`` of it), the prefix is what a piece starting in the middle of a line needs before it
    (the indent of a list item, the ``>`` of a quote; ``prefix_at(start)`` says it)."""
    ends = [start + e for e in textcut.sentence_ends(text[start:end], TERMINATORS)]
    pieces: list[tuple[int, int, str, str]] = []
    pos = start
    while end - pos > limit:
        lo, hi = pos + limit // 2, pos + limit
        k = bisect.bisect_right(ends, hi) - 1
        cut = ends[k] if k >= 0 and ends[k] > lo else None
        if cut is None:
            k = bisect.bisect_right(ends, hi)      # the sentence is longer than the limit: whole, up to HARD_MAX
            if k < len(ends) and ends[k] > hi and ends[k] - pos <= HARD_MAX:
                cut = ends[k]
        if cut is None:
            nl = text.rfind("\n", lo, hi)
            if nl > pos:
                cut = nl
            else:
                cut = pos + len(textcut.cut(text[pos:min(end, pos + HARD_MAX)], limit))
                while cut > pos and text[cut - 1] not in " \t\n":
                    cut -= 1                     # never inside a word
                cut = max(cut, pos + 1)
        pieces.append((pos, cut, "", ""))
        nxt = cut
        while nxt < end and text[nxt] in " \t\r\n":
            nxt += 1
        if nxt <= pos:
            break
        pos = nxt
    if pos < end:
        pieces.append((pos, end, "", ""))
    out: list[tuple[int, int, str, str]] = []
    for a, b, _, _ in pieces:
        overlap = ""
        if out:
            tail_ends = [out[-1][0] + e for e in textcut.sentence_ends(text[out[-1][0]:out[-1][1]], TERMINATORS)]
            if len(tail_ends) >= 2:               # the last sentence of the previous piece (it ends at the last boundary)
                tail = text[tail_ends[-2]:tail_ends[-1]].strip()
                if len(tail) <= max(OVERLAP_MIN, int(OVERLAP_SHARE * (out[-1][1] - out[-1][0]))):
                    overlap = tail                 # at most OVERLAP_SHARE of the previous piece
        prefix = prefix_at(a) if a > start and text[a - 1] != "\n" else ""
        out.append((a, b, overlap, prefix))
    return out


def _expand(u: _Unit, text: str, limit: int) -> list[_Unit]:
    """The packable units of one block: a block that fits is one unit; a long one is cut by its own natural parts — a code
    block by its lines (every piece a whole fenced block), a table by its rows (every piece with the header), a list item,
    a quote or a paragraph by the ends of its sentences (``_prose_pieces``)."""
    size = u.end - u.start
    if size <= limit:
        return [u]
    body = text[u.start:u.end]
    if u.kind == "code":
        lines = body.splitlines(keepends=True)
        if len(lines) < 3:
            return [u]
        marker = _FENCE.match(lines[0]).group(1)
        opener = lines[0]
        closer = lines[-1] if len(lines) >= 2 and _fence_closes(lines[-1].rstrip("\r\n"), marker) else ""
        inner = lines[1:-1] if closer else lines[1:]
        budget = max(200, limit - len(opener) - len(closer) - 1)
        out: list[_Unit] = []
        a: int | None = None
        used = 0
        for k, ln in enumerate(inner):
            if a is None:
                a = k
                used = 0
            if used and used + len(ln) > budget:      # the line would pass the budget: the piece ends before it
                s0 = u.start + len(opener) + sum(len(x) for x in inner[:a])
                e0 = s0 + sum(len(x) for x in inner[a:k])
                out.append(_Unit("code", s0, e0, prefix=opener, suffix=closer or "```\n", context=u.context))
                a = k
                used = 0
            used += len(ln)
            last = k == len(inner) - 1
            if last:
                s0 = u.start + len(opener) + sum(len(x) for x in inner[:a])
                e0 = s0 + sum(len(x) for x in inner[a:k + 1])
                closer_text = closer if closer else "```\n"
                out.append(_Unit("code", s0, e0, prefix=opener, suffix=closer_text, context=u.context))
                a = None
        return out
    if u.kind == "table":
        lines = body.splitlines(keepends=True)
        first = 2 if len(lines) > 2 and _SEP_ROW.match(lines[1].rstrip("\r\n")) else 1
        names = [x.strip() for x in re.split(r"(?<!\\)\|", lines[0].strip().strip("|"))]
        if any(len(x) > HARD_MAX for x in lines[first:]):
            return _rows_as_list(u, lines, first, names)
        header = "".join(lines[:first])
        budget = max(200, limit - len(header) - 1)
        base = u.start + len(header)            # the first data row
        offsets = [base]
        for ln in lines[first:]:
            offsets.append(offsets[-1] + len(ln))
        out: list[_Unit] = []

        def emit(a: int, k: int) -> None:        # the rows a..k of the piece
            s0 = u.start if a == first else offsets[a - first]
            out.append(_Unit("table", s0, offsets[k - first + 1], prefix="" if a == first else header, context=u.context))

        a = first
        used = 0
        for k in range(first, len(lines)):
            if used and used + len(lines[k]) > budget:   # the row would pass the budget: the piece ends before it
                emit(a, k - 1)
                a = k
                used = 0
            used += len(lines[k])
            if k == len(lines) - 1:
                emit(a, k)
        return out
    if u.kind == "item":
        m = _LIST.match(body)
        width = m.end() - 1 if m else 2      # the column where the text of the item starts: its continuation keeps the indent
        prefix_at = lambda a: " " * width  # noqa: E731
    elif u.kind == "quote":
        prefix_at = lambda a: "> "  # noqa: E731
    else:
        prefix_at = lambda a: ""  # noqa: E731
    out = []
    pieces = _prose_pieces(text, u.start, u.end, limit, prefix_at)
    for a, b, overlap, prefix in pieces:
        out.append(_Unit(u.kind, a, b, overlap=overlap, prefix=prefix, context=u.context))
    return out


def _rows_as_list(u: _Unit, lines: list[str], first: int, names: list[str]) -> list[_Unit]:
    """A table with a row longer than ``HARD_MAX``: qmd would cut such a row itself, inside a word. Every such row is
    rewritten as a list — ``- **<the cell of the header>**: <the cell>`` — and cut by the ends of sentences like prose; the
    ordinary rows stay a table (by rows, with the header). The line numbers of a chunk still point into the table."""
    out: list[_Unit] = []
    header = "".join(lines[:first])
    pos = u.start + len(header)
    for k in range(first, len(lines)):
        row_start, row_end = pos, pos + len(lines[k])
        pos = row_end
        if len(lines[k]) <= HARD_MAX:
            if out and out[-1].kind == "table" and out[-1].end - out[-1].start + len(out[-1].prefix) + len(lines[k]) <= MAX:
                out[-1].end = row_end
            else:
                out.append(_Unit("table", row_start, row_end, prefix="" if k == first else header, context=u.context))
            continue
        cells = [x.strip() for x in re.split(r"(?<!\\)\|", lines[k].strip().strip("|"))]
        items = [f"- **{names[j]}**: {cell}" if j < len(names) and names[j] else f"- {cell}" for j, cell in enumerate(cells)]
        synthetic = "\n".join(items)
        for a, b, overlap, _ in _prose_pieces(synthetic, 0, len(synthetic), MAX, lambda x: ""):
            out.append(_Unit("para", row_start, row_end, overlap=overlap, synthetic=synthetic[a:b], context=u.context))
    return out


def split(text: str, title: str, limit: int = MAX, min_chars: int = MIN) -> list[Chunk]:
    """The semantic chunks of ``text`` (the rules of the module): ``Chunk.text`` is what gets indexed — the overlap and the
    prefix, the exact slice of the source, the suffix; ``Chunk.start``/``end`` are the offsets of the slice. A document of
    at most ``limit`` characters is one chunk. An empty or blank document has none."""
    if not text or not text.strip():
        return []
    units: list[_Unit] = []
    for u in _blocks(text):
        pieces = _expand(u, text, limit)
        for k, p in enumerate(pieces):
            p.extra = len(pieces) - 1 - k
        units.extend(pieces)
    chunks: list[Chunk] = []
    cur: list[_Unit] = []

    def size() -> int:
        if not cur:
            return 0
        return sum(len(x.synthetic) if x.synthetic else x.end - x.start for x in cur) + len(cur[0].overlap) \
            + sum(len(x.prefix) + len(x.suffix) for x in cur)

    def close() -> None:
        if not cur:
            return
        parts: list[str] = []                      # the slice of every unit with what its rendering adds around it, the gaps as they are
        for k, x in enumerate(cur):
            parts.append(x.prefix)
            parts.append(x.synthetic if x.synthetic else text[x.start:x.end])
            parts.append(x.suffix)
            if k + 1 < len(cur) and not x.synthetic and not cur[k + 1].synthetic:
                gap = text[x.end:cur[k + 1].start]
                if x.suffix or cur[k + 1].prefix:                # the fence or the header of the original lies in the gap: the rendering has it already
                    gap = re.sub(r"\S+", "", gap)
                parts.append(gap)
        body = "".join(parts)
        first = next((x for x in cur if x.kind not in ("front", "hr")), cur[0])
        if first.kind == "heading":
            context = tuple(x for x in first.context if x != title)
        else:
            context = tuple(x for x in cur[0].context if x != title)
        overlap = cur[0].overlap
        chunks.append(Chunk(start=cur[0].start, end=cur[-1].end, context=context, overlap=overlap,
                            prefix=cur[0].prefix, suffix=cur[-1].suffix,
                            text=(f"> ↩ {overlap}\n\n" if overlap else "") + body,
                            synthetic=any(x.synthetic for x in cur)))
        cur.clear()

    for u in units:
        tail_sticky = bool(cur) and cur[-1].sticky
        if u.sticky:
            if cur and not tail_sticky and u.kind in ("heading", "hr") and size() >= min_chars:
                close()                             # a new section starts when the chunk is already big enough
            cur.append(u)
            continue
        if cur:
            added = (u.end - u.start) + len(u.overlap) + len(u.prefix) + len(u.suffix)
            if tail_sticky:                         # headings (or frontmatter) wait for this unit: the chunk before them decides
                k = len(cur)
                while k > 0 and cur[k - 1].sticky:
                    k -= 1
                before = sum((x.end - x.start) + len(x.overlap) + len(x.prefix) + len(x.suffix) for x in cur[:k])
                if before and (before >= min_chars or before + added > limit * 5 // 4) and before + added > limit:
                    waiting = cur[k:]               # the headings go with the unit into the next chunk
                    del cur[k:]
                    close()
                    cur.extend(waiting)
            elif u.prefix or u.overlap:
                close()                             # the added parts belong at the top of a chunk
            elif size() + added > limit and (size() >= min_chars or size() + added > limit * 5 // 4):
                close()                             # a short chunk takes the next unit past MAX, but not by a quarter more
        cur.append(u)
        if u.suffix:
            close()
    close()
    return _regularise(text, chunks)


def _regularise(text: str, chunks: list[Chunk]) -> list[Chunk]:
    """Size regularisation: a chunk shorter than ``REGULAR_MIN`` joins its neighbour of the same section — the previous one
    when it has the same headings, else the next one; a chunk that is alone in its section (a heading with nothing under it,
    a tiny document) stays as it is. The joined chunk is the exact slice from the start of the first to the end of the last."""
    out: list[Chunk] = []
    pending: Chunk | None = None
    for c in chunks:
        if pending is None:
            pending = c
            continue
        if (len(pending.text) < REGULAR_MIN and pending.context == c.context and not pending.suffix and not c.prefix
                and not pending.synthetic and not c.synthetic and len(pending.text) + len(c.text) <= MAX * 5 // 4):
            pending = Chunk(start=pending.start, end=c.end, context=c.context, overlap=pending.overlap,   # the tail of c is inside now
                            prefix=pending.prefix, suffix=c.suffix, context_note=pending.context_note or c.context_note,
                            text=pending.prefix + text[pending.start:c.end] + c.suffix)
            continue
        if (len(c.text) < REGULAR_MIN and c.context == pending.context and not pending.suffix and not c.prefix
                and not pending.synthetic and not c.synthetic and len(pending.text) + len(c.text) <= MAX * 5 // 4):
            pending = Chunk(start=pending.start, end=c.end, context=pending.context, overlap=pending.overlap, prefix=pending.prefix,
                            suffix=c.suffix, context_note=pending.context_note or c.context_note,
                            text=pending.prefix + text[pending.start:c.end] + c.suffix)
            continue
        out.append(pending)
        pending = c
    if pending is not None:
        out.append(pending)
    return out


# =====================================================================
# The pieces as data, the files, the generator, the manifest, the config
# =====================================================================

def default_root() -> Path:
    """The root of the pieces: ``$LIM_CHUNKS_ROOT``, else ``$HERMES_HOME/lim-graph/chunks``, else ``~/.hermes/lim-graph/chunks``."""
    env = os.environ.get("LIM_CHUNKS_ROOT")
    if env:
        return Path(env).expanduser()
    home = os.environ.get("HERMES_HOME")
    return Path(home).expanduser() / "lim-graph" / "chunks" if home else Path.home() / ".hermes" / "lim-graph" / "chunks"


def is_chunk_path(name: str) -> bool:
    """Is ``name`` (the path inside a collection) the name of a piece — ``<stem>.<NN>.md``?"""
    return CHUNK_RX.match(name or "") is not None


def original_of(path: str) -> str:
    """``system/README.03.md`` → ``system/README.md``; a path that is not a piece is returned as it was."""
    m = CHUNK_RX.match(path or "")
    return f"{m.group('stem')}.md" if m else path


def chunk_number(path: str) -> "int | None":
    """The number of the piece (from 1) — ``system/README.03.md`` → 3; None for a path that is not a piece."""
    m = CHUNK_RX.match(path or "")
    return int(m.group("n")) if m else None


def _frontmatter(text: str) -> "tuple[str, str]":
    """(the frontmatter block of a markdown document with its closing line, the rest) — the block is the first ``---…---``
    (or ``…``) of the text; nothing is taken when the first line is not ``---`` or the block never closes."""
    if not text.startswith("---"):
        return "", text
    lines = text.splitlines(keepends=True)
    j = 1
    while j < len(lines) and lines[j].rstrip("\r\n") not in ("---", "..."):
        j += 1
    if j >= len(lines):
        return "", text
    return "".join(lines[: j + 1]), "".join(lines[j + 1:])


def _keys_of(block: str) -> list[str]:
    return [ln.split(":", 1)[0].strip() for ln in block.splitlines()[1:-1] if ":" in ln and not ln[:1].isspace()]


def _norm_heading(title: str) -> str:
    return " ".join(str(title or "").split()).casefold()


def skip_ranges(text: str, skip=None) -> list[tuple[int, int]]:
    """The ranges of the sections that give no pieces (``SKIP_HEADINGS``): from the heading line to the next
    heading of the same or a higher level — the end of the text when there is none — as [(start, end)] in the offsets of
    ``text``; [] without such a heading. A heading is met by its text alone (without the ``#``, the blanks collapsed,
    whatever the case); a line «## …» inside a fenced block is not a heading (``_blocks``). The sections may nest — the
    ranges overlap then; ``_cut_out`` merges them."""
    names = {_norm_heading(h) for h in (SKIP_HEADINGS if skip is None else skip)}
    names.discard("")
    if not names:
        return []
    units = [u for u in _blocks(text) if u.kind == "heading"]
    out: list[tuple[int, int]] = []
    for i, u in enumerate(units):
        m = _HEADING.match(text[u.start:u.end].rstrip("\r\n"))
        if not m or _norm_heading(m.group(2)) not in names:
            continue
        end = len(text)
        for v in units[i + 1:]:
            if v.level <= u.level:
                end = v.start
                break
        out.append((u.start, max(end, u.end)))
    return out


def _cut_out(text: str, ranges) -> "tuple[str, object, object]":
    """``text`` without the ``ranges`` [(start, end)] — overlapping and touching ones merged — and the two functions that map
    a position of the result back to a position of ``text``: the first for the START of a piece, the second for its END.
    A position of the result never lies inside a range: the characters before a range keep their numbers, the ones after
    it get the length of everything cut before them. The position right at a range is the same in the result for the
    character before the range and the character after it — a piece that starts there starts AFTER the range, a piece that
    ends there ends BEFORE it."""
    merged: list[list[int]] = []
    for s, e in sorted((int(s), int(e)) for s, e in ranges):
        if e <= s:
            continue
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    if not merged:
        return text, _no_shift, _no_shift
    parts: list[str] = []
    pos = 0
    for s, e in merged:
        parts.append(text[pos:s])
        pos = e
    parts.append(text[pos:])

    def back(p: int, at_start: bool) -> int:
        shift = 0
        for s, e in merged:
            if (p + shift >= s) if at_start else (p + shift > s):
                shift += e - s
            else:
                break
        return p + shift

    return "".join(parts), (lambda p: back(p, True)), (lambda p: back(p, False))


def _no_shift(p: int) -> int:
    return p


def split_markdown(text: str, max_chars: int = MAX_CHARS, min_chars: int = MIN_CHARS, skip=None) -> list[dict]:
    """The pieces of ``text`` in the order of the text: ``[{"text": the body, "title": the title, "section": [the trace of
    the headings], "number": N, "start": where the body starts in ``text``, "end": where it ends}``. The frontmatter stays
    in the body of the first piece (the status and the tags of the document are read from the head — ``relevance.doc_status``)
    and the line of the title — the first heading of the document by the rule of qmd — leaves the bodies: it is the H1 of
    every piece. The sections whose heading is in ``skip`` (None — ``SKIP_HEADINGS``: the automatic verbatim excerpts)
    leave the text before the cut: they give no pieces at all, and ``start``/``end`` of the pieces around
    them still point into ``text``. An empty text — or one made of such sections alone — gives one piece with an empty body.
    Deterministic: the same text gives the same pieces."""
    text = (text or "").replace("\r\n", "\n")
    title = _title(text)
    cuts = skip_ranges(text, skip)
    m = TITLE_RX.search(text)
    first_heading = re.search(r"^ {0,3}#{1,6}[ \t]+\S", text, re.M)
    if m and first_heading and m.start() == first_heading.start():
        cuts.append((m.start(), m.end()))               # the line of the title leaves the body (the H1 of every piece)
    body, back_start, back_end = _cut_out(text, cuts)
    pieces = split(body, title, max_chars, min_chars) if body.strip() else []
    out = []
    for i, c in enumerate(pieces, 1):
        out.append({"text": c.text, "title": title, "section": list(c.context), "number": i,
                    "start": back_start(c.start), "end": back_end(c.end)})
    if not out:
        out.append({"text": "", "title": title, "section": [], "number": 1, "start": 0, "end": 0})
    return out


def render(source: str, title: str, section, number: int, body: str, frontmatter=None, offset: "int | None" = None) -> str:
    """The file of a piece: the frontmatter of the piece (``source``, ``chunk``, ``offset``, ``section`` when the trace is not
    empty, then the lines of ``frontmatter`` of the original as they are), the H1, the body. Deterministic — nothing here
    depends on the time or on the number of pieces of the document."""
    lines = ["---", f"source: {json.dumps(source, ensure_ascii=False)}", f"chunk: {int(number)}"]
    if offset is not None:
        lines.append(f"offset: {int(offset)}")
    trace = section if isinstance(section, str) else SECTION_SEP.join(section or ())
    if trace:
        lines.append(f"section: {json.dumps(trace, ensure_ascii=False)}")
    for ln in frontmatter or ():
        if ln.strip():
            lines.append(ln.rstrip("\r\n"))
    lines.append("---")
    return "\n".join(lines) + f"\n# {title}\n\n{body}".rstrip() + "\n"


def read_config(config_path=None) -> dict:
    """A minimal reading of ``index.yml`` without a YAML library: ``{"collections": {name: {"path", "pattern", "ignore":
    [...], "update", "context": {…}}}, "raw": the text}``. Only the shape qmd uses is understood — ``key: value`` two levels
    deep under ``collections:``, values quoted or plain, lists in […], a nested ``context:`` of ``"/": "…"`` lines;
    anything else is skipped. ``config_path=None`` — ``$QMD_CONFIG_DIR/index.yml``, else ``$XDG_CONFIG_HOME/qmd/index.yml``,
    else the same path under the ``.config`` directory of the home."""
    cfg = Path(config_path) if config_path is not None else _config_path()
    raw = cfg.read_text(encoding="utf-8")                                           # a missing or unreadable file is an error
    return {"collections": _collections_of(raw), "raw": raw}


def _config_path() -> Path:
    if os.environ.get("QMD_CONFIG_DIR"):                      # the directory of index.yml itself
        return Path(os.environ["QMD_CONFIG_DIR"]).expanduser() / "index.yml"
    if os.environ.get("XDG_CONFIG_HOME"):
        return Path(os.environ["XDG_CONFIG_HOME"]).expanduser() / "qmd" / "index.yml"
    return Path.home() / ".config" / "qmd" / "index.yml"


def _unquote(v: str) -> str:
    v = v.strip()
    if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
        inner = v[1:-1]
        return inner.replace('\\"', "\"").replace("''", "'") if v[0] == "\"" else inner.replace("''", "'")
    return v


def _collections_of(raw: str) -> dict:
    out: dict = {}
    lines = raw.splitlines()
    i = 0
    n = len(lines)

    def indent(k: int) -> int:
        return len(lines[k]) - len(lines[k].lstrip(" "))

    while i < n and not re.match(r"^collections:\s*$", lines[i]):
        i += 1
    i += 1
    while i < n and lines[i].strip() and not lines[i].startswith(("models:", "global_context:")):
        if indent(i) != 2 or ":" not in lines[i]:
            i += 1
            continue
        name = lines[i].split(":", 1)[0].strip()
        spec: dict = {}
        i += 1
        while i < n and (not lines[i].strip() or indent(i) > 2):
            s = lines[i].strip()
            if s and indent(i) == 4 and ":" in s and not s.startswith("#"):
                k, v = s.split(":", 1)
                k, v = k.strip(), v.strip()
                if v.startswith("["):
                    spec[k] = _inline_list(v)
                elif v == "":
                    nested: dict = {}
                    i += 1
                    while i < n and lines[i].strip() and indent(i) > 4:
                        nk, _, nv = lines[i].strip().partition(":")
                        nested[_unquote(nk)] = _unquote(nv)
                        i += 1
                    spec[k] = nested
                    continue
                else:
                    spec[k] = _unquote(v)
            i += 1
        out[name] = spec
    return out


def _inline_list(v: str) -> list:
    inner = v.strip()[1:-1] if v.strip().endswith("]") else v.strip()[1:]
    return [_unquote(x) for x in re.split(r",\s*(?=(?:[^\"]*\"[^\"]*\")*[^\"]*$)", inner) if x.strip()]


def load_manifest(root=None) -> "dict | None":
    """The manifest of the root — ``{"version": 1, "root", "collections": {name: {"origin", "pattern": […], "ignore": […]}}}`` —
    or None without the file (the index is not chunked)."""
    f = Path(root if root is not None else default_root()) / MANIFEST
    if not f.is_file():
        return None
    try:
        data = json.loads(f.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) and isinstance(data.get("collections"), dict) else None


def chunked_collections(root=None) -> "frozenset[str]":
    m = load_manifest(root)
    return frozenset(str(k) for k in (m["collections"] if m else ()))


def origin_of(collection: str, root=None) -> "str | None":
    m = load_manifest(root)
    spec = (m.get("collections") or {}).get(collection) if m else None
    return str(spec.get("origin")) if isinstance(spec, dict) and spec.get("origin") else None


def _rx(glob: str):
    """A glob of qmd as a regular expression over the relative posix path: ``**/`` — any directories, ``*`` — inside one
    name, ``?`` — one character."""
    out = []
    i = 0
    g = glob.replace("\\", "/")
    while i < len(g):
        if g.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif g.startswith("**", i):
            out.append(".*")
            i += 2
        elif g[i] == "*":
            out.append("[^/]*")
            i += 1
        elif g[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(g[i]))
            i += 1
    return re.compile("".join(out) + r"\Z")


def _files(origin: Path, patterns: list, ignores: list) -> list[str]:
    rx_p = [_rx(p) for p in patterns or ["**/*.md"]]
    rx_i = [_rx(p) for p in ignores or ()]
    names = []
    for f in origin.rglob("*"):
        if not f.is_file():
            continue
        rel = f.relative_to(origin).as_posix()
        if any(r.match(rel) for r in rx_p) and not any(r.match(rel) for r in rx_i):
            names.append(rel)
    return sorted(names)


class _Lock:
    """The lock of the root (``.lock``, ``fcntl.flock``): one writer at a time — qmd's hook and a hand-run ``generate``.
    Waits up to ``LOCK_WAIT`` seconds; then ``held`` stays False and the caller goes away with a warning (qmd must not
    stop because of it)."""

    def __init__(self, root: Path):
        self.path = root / LOCK
        self.fd = None
        self.held = False

    def __enter__(self) -> "_Lock":
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o644)
            deadline = time.monotonic() + LOCK_WAIT
            while True:
                try:
                    fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    self.held = True
                    return self
                except OSError as e:
                    if e.errno not in (errno.EACCES, errno.EAGAIN) or time.monotonic() > deadline:
                        return self
                    time.sleep(0.2)
        except OSError:
            return self

    def __exit__(self, *exc) -> None:
        if self.fd is not None:
            try:
                if self.held:
                    fcntl.flock(self.fd, fcntl.LOCK_UN)
            finally:
                os.close(self.fd)


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _load_state(root: Path) -> dict:
    f = root / STATE
    try:
        data = json.loads(f.read_text(encoding="utf-8")) if f.is_file() else {}
    except (OSError, ValueError):
        data = {}
    return data if isinstance(data, dict) else {}


def _source_of(path: Path) -> str:
    """``source:`` of the frontmatter of a file — or "" (the file is not a piece written by this module)."""
    try:
        with path.open("r", encoding="utf-8") as fh:
            head = fh.read(4000)
    except (OSError, UnicodeDecodeError):
        return ""
    if not head.startswith("---"):
        return ""
    m = re.search(r'^source: ("(?:[^"\\]|\\.)*"|\S.*?)\r?$', head, re.M)
    if not m:
        return ""
    try:
        return str(json.loads(m.group(1)))
    except ValueError:
        return m.group(1)


def _is_piece_file(path: Path) -> bool:
    """Is the file a PIECE written by the generator — does its frontmatter carry both ``source:`` and ``chunk:`` (the two keys
    ``render`` writes into every piece)? Such a file is never an ORIGINAL: a manifest that names the directory of the pieces
    of another root as the origin would otherwise cut every piece into pieces again (``README.01.01.md``). An original may
    carry a ``source:`` of its own (a clipping, a link) — without ``chunk:`` it stays an original."""
    try:
        with path.open("r", encoding="utf-8") as fh:
            head = fh.read(65536)
    except (OSError, UnicodeDecodeError):
        return False
    block, _rest = _frontmatter(head)
    keys = _keys_of(block) if block else []
    return "source" in keys and "chunk" in keys


def _pieces_alone(directory: Path) -> bool:
    """Does ``directory`` hold pieces ALONE — at least one markdown file under it, and every one of them a piece
    (``_is_piece_file``)? The directory of the pieces of another root: the config that points a collection at it names
    no originals."""
    seen = False
    try:
        for f in sorted(directory.rglob("*.md"))[:500]:
            if not f.is_file():
                continue
            seen = True
            if not _is_piece_file(f):
                return False
    except OSError:
        return False
    return seen


def _document(text: str, source: str, stem: str) -> "tuple[list[str], list[dict]]":
    """(the lines of the frontmatter for the pieces or [] when the block goes into the body, the pieces) of one original."""
    block, _ = _frontmatter(text)
    keys = _keys_of(block)
    lines = block.splitlines()[1:-1] if block else []
    pieces = split_markdown(text)
    if block and not any(k in OWN_KEYS for k in keys):
        # the block is the frontmatter of every piece; the body of the first piece keeps it as well: the status and the
        # tags of the document are read from the head (relevance.doc_status) and the word search finds them as before
        return lines, pieces
    if block:
        # a collision of keys: the block of the original goes into the body of the first piece as it is
        fenced = "```yaml\n" + block.rstrip("\n") + "\n```\n"
        first = pieces[0]
        body = first["text"]
        if body.startswith(block):
            first["text"] = fenced + body[len(block):].lstrip("\n")
        else:
            first["text"] = fenced + body
    return [], pieces


def generate(collection: str, root=None, force: bool = False) -> dict:
    """The pieces of one collection, incrementally. The originals are read by the manifest (``origin``, ``pattern``, ``ignore``
    — the glob syntax of qmd); ``state.json`` keeps {collection: {path: [mtime_ns, size, the number of pieces]}} and the cut
    rule it was written under — per collection (``_rules``: ``RULE_STAMP``). A changed original (or ``force``) is cut again, an
    unchanged one is not read; when the rule has changed since the collection was written (``SKIP_HEADINGS``, the limits)
    every original of THAT collection is cut again once whatever its mtime and size; an unchanged original whose pieces
    are not all on disk any more (deleted by hand, a cleanup — the state still remembers them) is cut again as well
    (``restored``): else the hook of qmd would leave the collection out of the index. The files are written atomically and
    only when the content differs; the pieces beyond the new number and the pieces of the originals that are gone are
    removed — only inside ``<root>/<collection>/``, only names of pieces, only files whose ``source:`` names the original.
    A file of the origin that is itself a piece (its own ``source:`` and ``chunk:``) is never an original: it is skipped and
    said in ``errors``. The root is locked (``.lock``). An error of one original does not stop the others (``errors``).
    Returns {collection, documents, chunks, written, removed, unchanged, restored, oversized: [the texts longer than HARD_MAX],
    errors: [[path, message]], seconds}. Raises FileNotFoundError without a manifest or without the collection in it."""
    t0 = time.perf_counter()     # every early return below says its seconds too: the CLI prints them
    root = Path(root if root is not None else default_root())
    m = load_manifest(root)
    if not m:
        raise FileNotFoundError(f"no manifest in {root} ({MANIFEST}) — run: chunks.py init")
    spec = m["collections"].get(collection)
    if not isinstance(spec, dict) or not spec.get("origin"):
        raise FileNotFoundError(f"the manifest of {root} does not know the collection {collection!r}")
    origin = Path(spec["origin"])
    out = {"collection": collection, "documents": 0, "chunks": 0, "written": 0, "removed": 0, "unchanged": 0, "restored": 0,
           "oversized": [], "errors": [], "locked": True, "seconds": 0.0}
    if origin.resolve() == (root / collection).resolve():
        # the pieces are never the originals of themselves: a manifest written from a config that was already switched
        # would cut every piece into pieces again — refused, said, nothing written
        out["errors"].append([str(origin), "the manifest names the directory of the pieces as the origin of the collection — "
                                            "run: chunks.py init (the manifest takes the originals from the manifest of the switched root)"])
        return out
    if not origin.is_dir():
        out["errors"].append([str(origin), "the directory of the originals is not there"])
        return out
    target = root / collection
    with _Lock(root) as lock:
        if not lock.held:
            out["locked"] = False
            out["errors"].append([str(root), f"the root is locked by another run ({LOCK}), gave up after {LOCK_WAIT} s"])
            return out
        state = _load_state(root)
        rules = state.get("_rules")
        if not isinstance(rules, dict):
            # a state written before the stamps were per collection: its one common stamp (``_rule``) stood for every collection
            rules = {k: state["_rule"] for k in state if not k.startswith("_")} if "_rule" in state else {}
            state.pop("_rule", None)
        # the cut rule changed since THIS collection was written (SKIP_HEADINGS, the limits): every original of it is cut again
        # once. The stamp is per collection: with one common stamp generate_all would recut the first collection alone and
        # the next one would read the new stamp as its own
        recut = rules.get(collection) != RULE_STAMP
        mine = state.get(collection) if isinstance(state.get(collection), dict) else {}
        mine = dict(mine)
        patterns = spec.get("pattern") or "**/*.md"
        names = _files(origin, [patterns] if isinstance(patterns, str) else list(patterns), spec.get("ignore") or [])
        skipped = {rel for rel in names if _is_piece_file(origin / rel)}
        if skipped:
            # pieces are never originals (a manifest that named the directory of the pieces of another root as the origin):
            # skipped and said — the rest of the directory is cut as before
            names = [rel for rel in names if rel not in skipped]
            out["errors"].append([sorted(skipped)[0], f"{len(skipped)} file(s) of the origin are pieces themselves (their own source: "
                                                     "and chunk:) — never originals, skipped; check the origin of the collection (chunks.py init)"])
        present = {f.relative_to(target).as_posix() for f in target.rglob("*.md") if f.is_file()} if mine and target.is_dir() else set()
        for rel in names:
            path = origin / rel
            try:
                st = path.stat()
                keep = [st.st_mtime_ns, st.st_size]
                number = int(mine[rel][2]) if rel in mine and len(mine[rel]) > 2 else 0
                if not force and not recut and mine.get(rel, [None])[:2] == keep:
                    lost = _pieces_missing(rel, number, present)
                    if number and not lost:
                        out["unchanged"] += 1
                        out["documents"] += 1
                        out["chunks"] += number
                        continue
                    if number:                   # the original did not change, but its pieces are not all on disk any more: cut again
                        out["restored"] += 1
                text = path.read_text(encoding="utf-8")
                stem = rel[:-3] if rel.endswith(".md") else rel
                fm, pieces = _document(text, f"{collection}/{rel}", stem)
                for k, piece in enumerate(pieces, 1):
                    if len(piece["text"]) > HARD_MAX:
                        out["oversized"].append(f"{collection}/{rel}.{k:02d}")
                    body = piece["text"]
                    name = f"{stem}.{k:02d}.md" if len(pieces) < 100 else f"{stem}.{k:03d}.md"
                    dest = target / name
                    content = _render_piece(f"{collection}/{rel}", piece["title"] or stem, piece, body, fm)
                    if dest.is_file() and dest.read_text(encoding="utf-8") == content:
                        continue
                    _write_atomic(dest, content)
                    out["written"] += 1
                mine[rel] = [st.st_mtime_ns, st.st_size, len(pieces)]
                out["documents"] += 1
                out["chunks"] += len(pieces)
            except (OSError, UnicodeDecodeError, ValueError) as e:
                out["errors"].append([rel, f"{type(e).__name__}: {e}"])
        # the pieces that must go: beyond the number of an original, or of an original that is gone — in the directory of the
        # collection and in the directories under it (the originals may sit in directories of their own: research/<topic>/<note>.md)
        live = set(names)
        if target.is_dir():
            for f in sorted(x for x in target.rglob("*") if x.is_file()):
                m2 = CHUNK_RX.match(f.name)
                if not m2:
                    continue
                rel = f.relative_to(target).as_posix()
                rel = rel[: -len(f.name)] + f"{m2.group('stem')}.md"    # the original of the piece, relative to the collection
                src = _source_of(f)
                if src != f"{collection}/{rel}":
                    continue                 # not a piece of this original written here: never touched
                if rel in live and rel in mine and int(m2.group("n")) <= int(mine[rel][2]):
                    continue
                try:
                    f.unlink()
                    out["removed"] += 1
                except OSError as e:
                    out["errors"].append([str(f.relative_to(target)), f"{type(e).__name__}: {e}"])
            for d in sorted((x for x in target.rglob("*") if x.is_dir()), key=lambda x: len(x.parts), reverse=True):
                try:                        # a directory left without a single file goes too (the deepest first)
                    next(d.iterdir())
                except StopIteration:
                    d.rmdir()
                except OSError:
                    pass
        for rel in list(mine):
            if rel not in live:
                del mine[rel]
        state[collection] = mine
        state["_rules"] = {**rules, collection: RULE_STAMP}
        _write_atomic(root / STATE, json.dumps(state, ensure_ascii=False, indent=1, sort_keys=True))
    out["seconds"] = round(time.perf_counter() - t0, 3)
    return out


def _pieces_missing(rel: str, number: int, present: set) -> int:
    """How many of the ``number`` pieces of the original ``rel`` are NOT among ``present`` (the files under the collection, as
    the generator names the pieces: ``<stem>.<NN>.md``, two digits — three from the hundredth). The state remembers the
    number; the disk may have lost the files since (deleted by hand, a cleanup)."""
    stem = rel[:-3] if rel.endswith(".md") else rel
    return sum(1 for k in range(1, number + 1) if f"{stem}.{k:02d}.md" not in present and f"{stem}.{k:03d}.md" not in present)


def _render_piece(source: str, title: str, piece: dict, body: str, frontmatter: list) -> str:
    return render(source, title, piece["section"], piece["number"], body, frontmatter, offset=piece.get("start"))


def generate_all(config_path=None, root=None, force: bool = False) -> dict:
    """``generate`` for every collection of the manifest: {name: the result | {"error": …}}; without a manifest — {}."""
    root = Path(root if root is not None else default_root())
    m = load_manifest(root)
    if not m:
        return {}
    out: dict = {}
    for name in sorted(m["collections"]):
        try:
            out[name] = generate(name, root, force)
        except (OSError, LookupError, ValueError) as e:
            out[name] = {"error": f"{type(e).__name__}: {e}"}
    return out


def init_manifest(config_path=None, root=None, collections=None) -> Path:
    """The manifest of the root from ``index.yml``: for every collection (or the named ones) — ``path`` → ``origin``, ``pattern``,
    ``ignore``; the file is written when it differs. Returns its path.
    A config that is already switched (``path: <root>/<name>``, ``switch_config``) names the directory of the PIECES: the
    origin is then taken from the manifest that root already has — otherwise ``init`` run a second time after ``switch``
    would make the pieces the originals of themselves, and the generator would cut every piece into pieces again
    (``a.01.01.md``); without such a manifest the path is taken as it stands — unless the directory holds pieces ALONE
    (``_pieces_alone``: every markdown file under it carries its own ``source:`` and ``chunk:``): the pieces of ANOTHER
    root are no originals, and ``init`` refuses with ValueError — nothing is written."""
    cfg = read_config(config_path)
    root = Path(root if root is not None else default_root())
    m = load_manifest(root) or {"version": 1, "root": str(root), "collections": {}}
    m["version"], m["root"] = 1, str(root)
    for name, spec in cfg["collections"].items():
        if collections is not None and name not in collections:
            continue
        p = str(spec.get("path") or "").rstrip("/")
        origin = str(spec.get("path") or m.get("collections", {}).get(name, {}).get("origin") or "")
        if p and p.rsplit("/", 1)[-1] == name and len(p) > len(name) + 1:
            known = load_manifest(p[: -len(name)].rstrip("/")) or {}      # the config points at the pieces: the originals are where that root keeps them
            was = (known.get("collections") or {}).get(name)
            if isinstance(was, dict) and was.get("origin"):
                origin = str(was["origin"])
        if not origin:
            continue
        if origin == p and Path(p).is_dir() and _pieces_alone(Path(p)):
            raise ValueError(f"index.yml names the directory of the PIECES of another root as the collection {name!r} ({p}: every "
                             "markdown file there carries its own source: and chunk:) and no manifest of that root names the "
                             "originals — point the collection at the originals; nothing is written")
        pattern = spec.get("pattern") or "**/*.md"
        m["collections"][name] = {"origin": origin, "pattern": [pattern] if isinstance(pattern, str) else list(pattern),
                                  "ignore": list(spec.get("ignore") or [])}
    _write_atomic(root / MANIFEST, json.dumps(m, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
    return root / MANIFEST


def _hook_command(name: str) -> str:
    """The command of qmd's ``update:`` hook: the interpreter that wrote the config, this file, the collection."""
    return f"{shlex.quote(sys.executable or 'python3')} {shlex.quote(str(Path(__file__).resolve()))} generate {name}"


def switch_config(config_path=None, root=None, backup: bool = True) -> Path:
    """``index.yml`` of the chunked index: the ``path:`` of every collection of the manifest becomes ``<root>/<name>`` and the
    line ``update:`` right after it names the hook that regenerates the pieces before every re-index; the rest of the text
    is kept character by character (a copy ``index.yml.bak-<time>`` is left beside unless ``backup`` is False). An unreadable
    yaml raises ValueError and nothing is written. Returns the path of the config."""
    cfg_path = Path(config_path) if config_path is not None else _config_path()
    root = Path(root if root is not None else default_root())
    m = load_manifest(root)
    if not m:
        raise FileNotFoundError(f"no manifest in {root} ({MANIFEST}) — run: chunks.py init")
    raw = cfg_path.read_text(encoding="utf-8")
    lines = raw.splitlines(keepends=True)
    out: list[str] = []
    i = 0
    section = None
    current = None
    seen = set()
    while i < len(lines):
        line = lines[i]
        nl = line[len(line.rstrip("\r\n")):] or "\n"
        s = line.strip()
        if s and not line[0].isspace():                       # a top-level key
            section = s.split(":", 1)[0] if s.endswith(":") or ":" in s else None
            current = None
            out.append(line)
            i += 1
            continue
        if section == "collections" and re.match(r"^ {2}[^\s#][^:]*:", line):
            current = s.split(":", 1)[0].strip()
        elif section == "collections" and current in m["collections"] and re.match(r"^ {4}path:\s*\S", line):
            out.append(f"    path: {root / current}{nl}")
            out.append(f"    update: {_hook_command(current)}{nl}")
            seen.add(current)
            i += 1
            continue
        if section == "collections" and current in m["collections"] and re.match(r"^ {4}update:\s*\S", line):
            i += 1                                                               # the old hook of the collection goes
            continue
        out.append(line)
        i += 1
    missing = sorted(set(m["collections"]) - seen)
    if missing:
        raise ValueError(f"index.yml has no «path:» for the collections {missing}; nothing is written")
    if backup:
        (cfg_path.with_name(f"{cfg_path.name}.bak-{time.strftime('%Y%m%d-%H%M%S')}")).write_text(raw, encoding="utf-8")
    _write_atomic(cfg_path, "".join(out))
    return cfg_path


def main(argv=None) -> int:
    """The CLI: ``generate [--force] [collection…]`` (the hook of qmd; without names — every collection of the manifest;
    ``--force`` — every original is cut again whatever its mtime and size), ``status``, ``init [collection…]``, ``switch``.
    0 — done, «nothing to change» included; 1 — the arguments, the manifest or the config are wrong. An inner error of the
    generator goes to stderr with code 0 — qmd must not stop its update because of it (``LIM_CHUNKS_STRICT=1`` — code 1)."""
    argv = list(sys.argv[1:] if argv is None else argv)
    strict = os.environ.get("LIM_CHUNKS_STRICT") == "1"
    if not argv or argv[0] not in ("generate", "status", "init", "switch"):
        print("usage: chunks.py generate [--force] [collection…] | status | init [collection…] | switch", file=sys.stderr)
        return 1
    try:
        if argv[0] == "generate":
            force = "--force" in argv[1:]
            names = [a for a in argv[1:] if a != "--force"]
            if names:
                results = {}
                for name in names:
                    try:
                        results[name] = generate(name, force=force)
                    except (OSError, LookupError, ValueError) as e:
                        results[name] = {"error": f"{type(e).__name__}: {e}"}
            else:
                results = generate_all(force=force)
            for name, r in results.items():
                if "error" in r:
                    print(f"chunks[{name}]: {r['error']}", file=sys.stderr)
                    if strict:
                        return 1
                    continue
                print(f"chunks[{name}]: documents {r['documents']}, pieces {r['chunks']}, written {r['written']}, "
                      f"removed {r['removed']}, unchanged {r['unchanged']}, {r['seconds']} s", file=sys.stderr)
                if r.get("restored"):
                    print(f"chunks[{name}]: {r['restored']} original(s) cut again — their pieces were not on disk any more", file=sys.stderr)
                for path, message in r["errors"]:
                    print(f"chunks[{name}] {path}: {message}", file=sys.stderr)
                if r["oversized"]:
                    print(f"chunks[{name}]: {len(r['oversized'])} pieces longer than {HARD_MAX} characters (qmd cuts them further)", file=sys.stderr)
            return 0
        if argv[0] == "status":
            m = load_manifest()
            if not m:
                print("no manifest: the index is not chunked")
                return 0
            for name, spec in sorted(m["collections"].items()):
                print(f"{name}: {spec.get('origin')} → {default_root() / name}")
            return 0
        if argv[0] == "init":
            path = init_manifest(collections=argv[1:] or None)
            print(path)
            return 0
        path = switch_config()
        print(path)
        return 0
    except (OSError, ValueError) as e:
        print(f"chunks.py {argv[0]}: {type(e).__name__}: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
