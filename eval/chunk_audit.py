"""Audit of the chunking of the documents — «before» (the chunks qmd itself makes) against «after» (limgraph.chunks) on the
same texts: where the cuts fall and how big the chunks are. Read-only towards the index and the vault: the texts are taken
from a copy of the index, written out to a temporary directory, chunked by the installed qmd (``chunk_dump.mjs``: its
``chunkDocument`` — the constants of its code, no setting) and by ``limgraph.chunks.split``; nothing is embedded.

    python3 chunk_audit.py --index <copy of index.sqlite> --set <N>|all --out <report.json>

``--set N`` — the first N documents of at least 200 characters, the collections taken in turn so that a big one does not
fill the sample; ``all`` (the default) — every active document of the index. Needs node and an installed qmd: its own chunker
makes the «before».

The numbers: the share of the chunks that end mid-sentence (the last character is not a closing mark, a table row, a code
fence or a heading), that start with a continuation (a lower-case letter, a table row without its header), the cuts inside
a token (a word, a number, a path, a link), inside a ``[[wikilink]]``, inside a row of a table, inside a code block; the
lengths (min, median, mean, max); the chunks shorter than 200 characters and why; the neighbouring chunks with a repeated
head (an overlap); for «after» — the chunks whose index document (the title and the header included) would pass 3 600
characters, where qmd cuts a second time.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sqlite3
import statistics
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from limgraph import chunks as C  # noqa: E402

END_OK = re.compile(r"[.!?:;…»\"”)\]\\*_`~|]$")
FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})", re.M)
ROW = re.compile(r"^[ \t]*\|")
QMD_LIMIT = 3600


def documents(index: Path) -> list[tuple[str, str, str]]:
    con = sqlite3.connect(f"file:{index}?mode=ro", uri=True)
    try:
        return [(c, p, d) for c, p, d in con.execute("""select d.collection, d.path, x.doc from documents d join content x on x.hash = d.hash
                                                       where d.active = 1 order by d.collection, d.path""")]
    finally:
        con.close()


def sample(docs: list[tuple[str, str, str]], n: int) -> list[tuple[str, str, str]]:
    """The first ``n`` documents of at least 200 characters, one of every collection in turn: the same sample for the same index."""
    queues: dict[str, list] = {}
    for d in docs:
        if len(d[2]) >= 200:
            queues.setdefault(d[0], []).append(d)
    out: list = []
    while queues and len(out) < n:
        for coll in list(queues):
            out.append(queues[coll].pop(0))
            if not queues[coll]:
                del queues[coll]
            if len(out) >= n:
                break
    return out


def _open_pair(text: str, pos: int, open_m: str, close_m: str) -> bool:
    """Is the pair ``open_m…close_m`` OPEN at the cut ``pos`` — its opening mark stands before ``pos`` and no closing mark
    stands after that opening one? Only a pair open at the moment of the cut is broken by it: a plain count
    of the marks before the cut would call every cut after one unbalanced ``[[`` (quoted in a text without its end) a
    broken link."""
    o = text.rfind(open_m, 0, pos)
    return o >= 0 and o > text.rfind(close_m, 0, pos)


def _code_ranges(text: str) -> list[tuple[int, int]]:
    """The fenced code blocks of ``text`` as [(the start of the opening fence, the end of the closing line)]: a fence opens
    a block when none is open and closes it when the same character, at least as long, stands alone on its line — the rule
    of markdown, as ``limgraph.chunks._blocks`` cuts them; a block that never closes runs to the end of the text. A fence
    is not counted by parity: a three-backtick line inside a four-backtick block, or a line of a block that starts with
    backticks, would turn the parity around and every next cut of the document would count as inside code."""
    out: list[tuple[int, int]] = []
    marker: "str | None" = None
    start = 0
    pos = 0
    for ln in text.splitlines(keepends=True):
        bare = ln.rstrip("\r\n")
        m = FENCE.match(bare)
        if marker is None:
            if m:
                marker, start = m.group(1), pos
        elif m and m.group(1)[0] == marker[0] and len(m.group(1)) >= len(marker) and not bare[m.end():].strip():
            out.append((start, pos + len(ln)))
            marker = None
        pos += len(ln)
    if marker is not None:
        out.append((start, len(text)))
    return out


def measure(items: list[dict]) -> dict:
    """``items``: [{text, chunks: [{start, end, body, rendered}]}] — ``body`` is what the checks read: the slice of the source
    with what the rendering adds around it (the chunk of qmd for «before»), ``rendered`` the text as indexed. A cut between
    two neighbouring pieces is counted once — at the end of the first of them."""
    n = 0
    lens: list[int] = []
    mid_end = lower_start = heading_start = token_cut = link_cut = row_cut = code_cut = line_end = 0
    pairs = overl = 0
    short: Counter = Counter()
    over_qmd = 0
    for it in items:
        text = it["text"]
        code = _code_ranges(text)
        prev = None
        for k, ch in enumerate(it["chunks"]):
            n += 1
            s = ch["body"].strip()
            lens.append(len(ch["rendered"]))
            over_qmd += len(ch["rendered"]) > QMD_LIMIT
            last = s[-1:] if s else ""
            last_line = s.rsplit("\n", 1)[-1].lstrip()
            end_pos = ch["end"]
            at_line_end = end_pos >= len(text) or text[end_pos] == "\n" or (end_pos > 0 and text[end_pos - 1] == "\n")
            if not (END_OK.search(s) or last_line.startswith(("#", "|")) or last in ("~~~", "```")):
                if at_line_end:
                    line_end += 1                 # a whole line without terminal punctuation (a list item, a heading-like line)
                else:
                    mid_end += 1
            first_line = s.split("\n", 1)[0].lstrip()
            if first_line[:1].islower():
                lower_start += 1
            elif (first_line.startswith("|") and prev is not None and prev.rsplit("\n", 1)[-1].lstrip().startswith("|")
                  and not C._SEP_ROW.match(s.split("\n", 2)[1] if s.count("\n") >= 1 else "")):
                lower_start += 1                      # a table goes on without its header: a continuation as well
            heading_start += first_line.startswith("#")
            end, start = ch["end"], ch["start"]
            if end < len(text) and k < len(it["chunks"]) - 1:
                if text[end - 1] not in " \t\n" and text[end] not in " \t\n":
                    token_cut += 1
                link_cut += _open_pair(text, end, "[[", "]]")
                row_cut += bool(ROW.match(text[text.rfind("\n", 0, end) + 1:end])) and text[end] != "\n"
                code_cut += any(a < end < b for a, b in code)
            if start > 0 and text[start - 1] not in " \t\n" and text[start] not in " \t\n":
                token_cut += 1
            if prev is not None:
                pairs += 1
                head = s[:100].strip()
                overl += bool(head) and head in prev[-700:]
            if len(ch["rendered"]) < 200:
                why = ("a document shorter than 200 characters" if len(it["chunks"]) == 1 else
                       "the tail of a code block" if last in ("~~~", "```") else
                       "a heading with little under it" if first_line.startswith("#") else "a short tail of a section")
                short[why] += 1
            prev = s

    def pct(x: int) -> float:
        return round(100 * x / n, 1) if n else 0.0
    ls = sorted(lens)
    return {
        "documents": len(items), "chunks": n, "chunks_per_doc": round(n / max(1, len(items)), 2),
        "len_min": ls[0] if ls else 0, "len_median": statistics.median(lens) if lens else 0,
        "len_mean": round(statistics.mean(lens)) if lens else 0, "len_p90": ls[int(len(ls) * 0.9)] if ls else 0,
        "len_max": ls[-1] if ls else 0, "over_1800": sum(1 for x in lens if x > 1800), "over_qmd_3600": over_qmd,
        "ends_mid_sentence_pct": pct(mid_end), "ends_at_line_end_without_punctuation_pct": pct(line_end),
        "starts_with_continuation_pct": pct(lower_start),
        "starts_with_heading_pct": pct(heading_start), "cuts_inside_token": token_cut, "cuts_inside_wikilink": link_cut,
        "cuts_inside_table_row": row_cut, "cuts_inside_code": code_cut,
        "overlap_pct": round(100 * overl / pairs, 1) if pairs else 0, "shorter_than_200": dict(short),
    }


def run(index: Path, select: str, out: Path, node: str = "node") -> dict:
    docs = documents(index)
    chosen = docs if select == "all" else sample(docs, int(select))
    if not chosen:
        raise SystemExit("Failed: the index holds no active document" + ("" if select == "all" else " of at least 200 characters"))
    with tempfile.TemporaryDirectory(prefix="qmd-chunks-audit-") as tmp:
        root = Path(tmp)
        listing = []
        kept = []
        for coll, path, text in chosen:
            dest = root / coll / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(text, encoding="utf-8")
            listing.append(str(dest))
            kept.append((coll, path, text))
        (root / "list.txt").write_text("\n".join(listing), encoding="utf-8")
        dump = root / "dump.json"
        qmd_bin = shutil.which("qmd")
        store = Path(qmd_bin).resolve().parents[1] / "dist" / "store.js" if qmd_bin else None
        if store is None or not store.exists():
            raise SystemExit("Failed: the installed qmd was not found (its dist/store.js makes the «before») — install qmd first")
        subprocess.run([node, str(HERE / "chunk_dump.mjs"), str(root / "list.txt"), str(dump), str(store)],
                       check=True, capture_output=True, text=True)
        qmd_chunks = json.loads(dump.read_text(encoding="utf-8"))
    before, after = [], []
    after_by: dict = {}
    dump_by = {r["file"]: r for r in qmd_chunks}
    for coll, path, text in kept:
        r = dump_by.get(str(root / coll / path)) or {}
        if r.get("chunks"):
            before.append({"text": text.replace("\r\n", "\n"), "chunks": [{"start": c["pos"], "end": c["pos"] + len(c["text"]), "body": c["text"], "rendered": c["text"]} for c in r["chunks"]]})
        text_n = text.replace("\r\n", "\n")
        stem = path.rsplit("/", 1)[-1].rsplit(".", 1)[0]
        fm, pieces = C._document(text_n, f"{coll}/{path}", stem)
        body = text_n.replace("\r\n", "\n")
        title_line = C.TITLE_RX.search(body)
        shift = (title_line.end() - title_line.start()) if title_line else 0
        item = {"text": body, "chunks": [
            {"start": p_["start"], "end": p_["end"],
             "body": p_["text"], "rendered": C.render(f"{coll}/{path}", p_["title"] or stem, p_["section"], p_["number"], p_["text"], fm, p_["start"])}
            for p_ in pieces]}
        after.append(item)
        after_by.setdefault(coll, []).append(item)
    report = {"set": select, "before": measure(before), "after": measure(after),
              "after_by_collection": {c: measure(items) for c, items in sorted(after_by.items())}}
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--index", required=True)
    ap.add_argument("--set", default="all", help="how many documents to take, or all")
    ap.add_argument("--out", required=True)
    ap.add_argument("--node", default="node")
    a = ap.parse_args()
    if a.set != "all" and not (a.set.isdigit() and int(a.set) > 0):
        ap.error("--set takes a positive number or all")
    report = run(Path(a.index), a.set, Path(a.out), a.node)
    for side in ("before", "after"):
        m = report[side]
        print(f"[{side}] docs {m['documents']} chunks {m['chunks']} ({m['chunks_per_doc']}/doc) | len min {m['len_min']} med {m['len_median']} mean {m['len_mean']} p90 {m['len_p90']} max {m['len_max']} | >1800: {m['over_1800']} | >3600 (qmd cuts again): {m['over_qmd_3600']}")
        print(f"   ends mid-sentence {m['ends_mid_sentence_pct']} % (at a line end without punctuation {m['ends_at_line_end_without_punctuation_pct']} %) | starts with a continuation {m['starts_with_continuation_pct']} % | starts with a heading {m['starts_with_heading_pct']} %")
        print(f"   cuts inside a token {m['cuts_inside_token']} | wikilink {m['cuts_inside_wikilink']} | table row {m['cuts_inside_table_row']} | code {m['cuts_inside_code']} | overlap of neighbours {m['overlap_pct']} % | <200: {m['shorter_than_200']}")
    by = report["after_by_collection"]
    print("[after by collection] " + " | ".join(f"{c}: docs {v['documents']}, chunks {v['chunks']}, >3600: {v['over_qmd_3600']}, "
                                                 f"wikilink {v['cuts_inside_wikilink']}, code {v['cuts_inside_code']}" for c, v in by.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
