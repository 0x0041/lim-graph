"""The rules of a good cut over text — shared by the embedding adapter (``embed_proxy``: an input longer than its limit is
vectorised from its beginning) and by the semantic chunks of the documents (``chunks``): one code for the rule that a
cut by a bare number of characters is a bad cut.

The rules:

* a period ends a sentence only when a space or the end of the text follows it — looked up in the text, not in the cut
  («3.14», «plan.md», «e.g.» stay whole) — and it is not the period of an abbreviation («etc.», «Dr.», «5.»); a number, a date
  or a version may end a sentence;
* the end is never inside a heading of markdown, nor inside a pair of brackets, quotes or a code span that really closes; a
  mark left open for good vetoes nothing, and the pairing restarts at every paragraph;
* the end of the last word before the limit is the last resort — not right after an abbreviation, not inside a pair that
  really closes, and when that word sits in a heading — the end of the line before the heading;
* without a single space — ``limit`` characters (one token, nothing else to keep).

Standard library only.
"""
from __future__ import annotations

import re

SENTENCE = ".!?…:"                       # the end of a sentence — followed by a space or by the end of the text
CLOSERS = "\"»”)]"                       # what may close a sentence: quotes and brackets
SPACES = " \n\t"
OPENERS = {"(": ")", "[": "]", "{": "}", "«": "»", "“": "”"}
ABBREV = ("dr.", "mr.", "mrs.", "ms.", "prof.", "etc.", "e.g.", "i.e.", "vs.", "cf.", "fig.")
NUMBER = re.compile(r"\d+(?:\.\d+)*")    # a number, a date, a version: «3», «2.71», «7.3.12»


def token_start(head: str, i: int) -> int:
    """Where the word that ends before ``i`` starts."""
    return max(head.rfind(" ", 0, i), head.rfind("\n", 0, i), head.rfind("\t", 0, i)) + 1


def period_is_abbreviation(head: str, i: int) -> bool:
    """Is the period at ``i`` the period of an abbreviation — a single letter or digit before it («J.», «5.») or a
    word of the list («Dr.», «etc.», case-insensitive)? After such a period a sentence does not end."""
    word = head[token_start(head, i):i]
    if len(word) == 1 and word.isalnum():
        return True
    tail = head[max(0, i - 7):i + 1].lower()
    return any(tail.endswith(entry) and not (len(tail) > len(entry) and tail[-len(entry) - 1].isalnum())
               for entry in ABBREV)


def word_ends_cleanly(head: str, i: int) -> bool:
    """Does a word end before the boundary at ``i`` — not a path, a link or a file name? A number, a date or a version may
    end a sentence as well as a word. The punctuation of the boundary and the closing quotes are not a part of the word."""
    word = head[token_start(head, i):i].rstrip(CLOSERS).rstrip(SENTENCE)
    if NUMBER.fullmatch(word):
        return True
    return not ("/" in word or "@" in word or "." in word)


def pairs(head: str, text: str):
    """For every position of ``head``: whether it stands inside a pair of brackets, quotes or a code span — counted only when
    the pair really closes: within the head, or later in the same paragraph of the text. A mark left open for good is the
    ordinary unclosed mark of a long text (a typo, a smiley, an inch sign): it vetoes nothing after it. The pairing restarts
    at every paragraph break. Also: where the line of every position starts (a heading of markdown is never cut)."""
    inside, line_start = [False] * len(head), [0] * len(head)
    stack: list = []                             # (the opening character, its position)
    diff = [0] * (len(head) + 1)
    closers = {")": "(", "]": "[", "}": "{", "»": "«", "”": "“"}

    def close(ch: str, i: int) -> bool:
        for k in range(len(stack) - 1, -1, -1):
            if stack[k][0] == ch:
                o = stack.pop(k)[1]
                diff[o] += 1
                diff[i] -= 1
                return True
        return False

    start = 0
    for i, ch in enumerate(head):
        if ch in OPENERS:
            stack.append((ch, i))
        elif ch in closers:
            close(closers[ch], i)
        elif ch in "\"`" and not close(ch, i):
            stack.append((ch, i))
        if ch == "\n":
            after, before = head[i + 1:i + 3], head[max(0, i - 2):i]
            if after.startswith(("\n", "\r\n")) or before.endswith(("\n", "\n\r")):
                stack.clear()                    # a new paragraph: the pairing starts over
        line_start[i] = start
        if ch == "\n":
            start = i + 1
    rest = text[len(head):].split("\n\n", 1)[0]   # the rest of the paragraph the limit falls into
    for opener, position in stack:               # left open within the head: closed later in the paragraph, or for good?
        later = rest.count(opener) % 2 == 1 if opener in "\"`" else OPENERS[opener] in rest
        if later:
            diff[position] += 1
    depth = 0
    for i in range(len(head)):
        depth += diff[i]
        inside[i] = depth > 0
    return inside, line_start


def cut(text: str, limit: int) -> str:
    """``text`` up to the end of a sentence or a paragraph nearest before ``limit``: a cut by a bare number of characters is a
    bad cut. The rules are those of the module (above).

    * the end is not nearer than ``limit // 2``: otherwise the end of the last word before ``limit`` is taken — not right
      after an abbreviation, not inside a pair that really closes, and when that word sits in a heading — the end of the
      line before the heading;
    * without a single space — ``limit`` characters (one token, nothing else to keep)."""
    if len(text) <= limit:
        return text
    head = text[:limit]
    inside, line_start = pairs(head, text)
    half = limit // 2
    for i in range(len(head) - 1, half - 1, -1):
        ch = head[i]
        if ch == "\n":
            if i == 0:
                continue
            end = i                               # the paragraph ends before the line break
        elif ch in SENTENCE or ch in CLOSERS:
            if not text[i + 1].isspace():         # the look-ahead goes into the text: «3.14», «plan.md», «e.g.»
                continue
            if head[line_start[i]:i + 1].lstrip().startswith("#"):
                continue                          # inside a heading of markdown
            if ch == "." and period_is_abbreviation(head, i):
                continue                          # «etc.», «Dr.», «5.»
            if not word_ends_cleanly(head, i):
                continue                          # a path, a link or a file name ends here
            end = i + 1
        else:
            continue
        if inside[i]:
            continue                              # inside a pair that really closes; an unclosed mark does not count
        return text[:end].rstrip() if ch == "\n" else text[:end]
    for i in range(len(head) - 1, 0, -1):         # the end of a word
        if head[i] not in SPACES:
            continue
        if head[line_start[i]:i].lstrip().startswith("#"):
            newline = head.rfind("\n", 0, line_start[i])
            if newline > 0:                       # a word inside a heading: the end of the line before it
                return text[:newline].rstrip()
        if head[i - 1] == "." and period_is_abbreviation(head, i - 1):
            continue                              # not right after «J.», «Dr.», «5.»
        if inside[i - 1]:
            continue                              # inside a pair that really closes; an unclosed mark does not count
        return text[:i].rstrip()
    return head


def sentence_ends(text: str, terminators: str = ".!?…", closers: str = CLOSERS + "*_") -> list[int]:
    """The ends of the sentences of ``text`` — the position right after a terminator and what closes it (quotes, brackets,
    the marks of bold), before a space or at the end of the text — by the rules of the module: never the period of an
    abbreviation, never inside a number, a date, a path or a link, never inside a heading of markdown, never inside a pair
    that really closes. A colon is not a terminator here: a sentence with a colon introduces a list, a table or a code block
    and must not part with it. Ascending, without duplicates."""
    if not text:
        return []
    inside, line_start = pairs(text, text)
    out: list[int] = []
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if ch not in terminators:
            i += 1
            continue
        j = i                                          # the terminator
        k = i
        while k + 1 < n and text[k + 1] in closers:   # the closing quotes, brackets and the marks of bold after the terminator
            k += 1
        end = k + 1
        i = k + 1
        if end < n and not text[end].isspace():
            continue                                  # «3.14», «plan.md», «e.g.», «[[a]].x»
        if text[line_start[k]:end].lstrip().startswith("#"):
            continue                                  # inside a heading of markdown
        if ch == "." and period_is_abbreviation(text, j):
            continue                                  # «etc.», «Dr.», «5.»
        if not word_ends_cleanly(text[:end], j):
            continue                                  # a path, a link or a file name ends here
        if inside[k]:
            continue                                  # inside a pair that really closes («(see above.)»); after its closer it is a boundary
        out.append(end)
    return out
