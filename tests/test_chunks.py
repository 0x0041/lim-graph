"""Tests of limgraph/chunks.py — the semantic pieces of the documents of the qmd index: the rules of the cut (a boundary is
the end of a sentence or a structural line, never a bare number of characters), the file of a piece, the names, the
incremental generator, the reading of index.yml and its switching.

Run: cd tests && python3 -m unittest test_chunks
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from limgraph import chunks  # noqa: E402

LONG_PARA = ("A wall of text about the queue. " * 4 + "Version 7.3.12 of 05.02.2030 is out. ") * 14          # ≈ 2 300 characters, sentence by sentence
TABLE = "| Option | Price | What is there |\n|---|---|---|\n" + "".join(f"| Option {i} with a comment | {i * 100} | A short comment on the table row number {i}. |\n" for i in range(1, 90))   # ≈ 6 500 characters
DOC = ("---\nstatus: in progress\ndate: 2030-01-02\n---\n# Task queue — a log\n\n## Snapshot\n\n"
       "- **Goal:** mechanical tracking of tasks, e.g. a queue above.\n- **Status:** built on 06.02.2030 at 10:00, i.e. accepted.\n\n"
       "## History\n\n" + LONG_PARA + "\n\n## Table\n\n" + TABLE + "\n\n## Code\n\n```python\nx = 1\ny = 2\n```\n\n"
       "> A quote with [[dir/link|alias]] inside. The second sentence of the quote.\n\nThe last paragraph with 3.14 and a path dir/tasks/x.md. The end.\n")


class Names(unittest.TestCase):
    def test_the_names_of_the_contract(self):
        self.assertTrue(chunks.is_chunk_path("README.03.md"))
        self.assertTrue(chunks.is_chunk_path("dir/sub/b.01.md"))
        self.assertFalse(chunks.is_chunk_path("README.md"))
        self.assertFalse(chunks.is_chunk_path("README.1.md"))          # two digits at least
        self.assertFalse(chunks.is_chunk_path("README.0123.md"))       # three at most
        self.assertEqual(chunks.original_of("system/README.03.md"), "system/README.md")
        self.assertEqual(chunks.original_of("notes/note.100.md"), "notes/note.md")
        self.assertEqual(chunks.original_of("system/README.md"), "system/README.md")      # not a piece — as it was
        self.assertEqual(chunks.chunk_number("system/README.03.md"), 3)
        self.assertIsNone(chunks.chunk_number("system/README.md"))
        self.assertEqual((chunks.MIN_CHARS, chunks.MAX_CHARS), (800, 1800))
        self.assertEqual((chunks.MANIFEST, chunks.STATE, chunks.LOCK), ("chunks.json", "state.json", ".lock"))


class Split(unittest.TestCase):
    def setUp(self):
        self.pieces = chunks.split_markdown(DOC)

    def test_a_short_document_is_one_piece_with_the_title_and_the_frontmatter_in_its_body(self):
        ps = chunks.split_markdown("---\nstatus: retired\n---\n# Short\n\nOne paragraph of text.\n")
        self.assertEqual(len(ps), 1)
        self.assertEqual(ps[0]["title"], "Short")
        self.assertEqual(ps[0]["section"], [])
        self.assertTrue(ps[0]["text"].startswith("---\nstatus: retired\n---"))   # the head keeps the status of the document
        self.assertNotIn("# Short", ps[0]["text"])                           # the line of the title became the H1
        self.assertEqual(ps[0]["number"], 1)
        self.assertEqual(ps[0]["start"], 0)

    def test_an_empty_text_is_one_piece_with_an_empty_body(self):
        ps = chunks.split_markdown("")
        self.assertEqual(len(ps), 1)
        self.assertEqual((ps[0]["text"], ps[0]["title"], ps[0]["number"]), ("", "", 1))
        self.assertEqual(chunks.split_markdown("   \n\n")[0]["text"].strip(), "")

    def test_a_heading_only_document_is_one_piece(self):
        ps = chunks.split_markdown("# A heading alone\n\n## And a subheading\n")
        self.assertEqual(len(ps), 1)
        self.assertIn("## And a subheading", ps[0]["text"])

    def test_the_long_paragraph_is_cut_by_sentences_inside_the_range(self):
        long_one = [p for p in self.pieces if "A wall of text" in p["text"]]
        self.assertGreaterEqual(len(long_one), 2)
        for p in long_one:
            self.assertLessEqual(len(p["text"]), chunks.MAX_CHARS * 5 // 4)   # soft: the heading and the frontmatter ride along
            self.assertTrue(p["text"].rstrip().endswith(("queue.", "is out.", "accepted.")), msg=repr(p["text"][-40:]))
        for p in self.pieces:
            self.assertLessEqual(len(p["text"]), chunks.MAX_CHARS * 5 // 4)

    def test_every_piece_ends_at_a_sentence_end_or_a_structural_line(self):
        for p in self.pieces:
            last = p["text"].rstrip()
            self.assertRegex(last[-1:], r"[.!?)\]`|\"»*_~-]|…", msg=repr(last[-60:]))

    def test_no_piece_starts_with_a_continuation_of_a_sentence(self):
        for p in self.pieces:
            first = p["text"].lstrip().split("\n", 1)[0].lstrip()
            if first.startswith(("> ↩", "---", "|", "```", "#")):
                continue
            self.assertNotRegex(first[:1], r"[a-z]")

    def test_the_numbers_are_consecutive_and_the_sections_are_traced(self):
        self.assertEqual([p["number"] for p in self.pieces], list(range(1, len(self.pieces) + 1)))
        sections = [tuple(p["section"]) for p in self.pieces]
        self.assertIn(("History",), sections)
        self.assertTrue(any(s == ("Table",) for s in sections), sections)
        self.assertTrue(any("## Code\n" in p["text"] for p in self.pieces))                     # a small section joins the piece before it
        self.assertEqual(sections[0], ())                                       # before the first heading of level 2

    def test_a_heading_is_never_the_last_line_of_a_piece(self):
        for p in self.pieces[:-1]:
            self.assertFalse(p["text"].rstrip().rsplit("\n", 1)[-1].lstrip().startswith("#"), msg=repr(p["text"][-40:]))

    def test_small_sections_join_one_piece(self):
        text = "# A document\n\n" + "".join(f"## Section {i}\n\nA short paragraph number {i} of a few words.\n\n" for i in range(1, 9))
        ps = chunks.split_markdown(text)
        self.assertLess(len(ps), 8)                                             # eight sections of two lines are not eight pieces
        self.assertTrue(all(len(p["text"]) >= 300 or i == len(ps) - 1 for i, p in enumerate(ps)))

    def test_the_concatenation_of_the_bodies_is_the_original_without_the_line_of_the_title(self):
        header = "| Option | Price | What is there | |---|---|---|"
        lines = [l for p in self.pieces for l in p["text"].splitlines() if not l.startswith("> ↩")]   # the overlaps aside
        norm = lambda s: " ".join(s.replace(header, "").split())  # noqa: E731 — the repeated header of a long table is counted apart
        joined = " ".join(" ".join(lines).split())
        original = " ".join(DOC.replace("# Task queue — a log\n", "").split())
        self.assertEqual(norm(joined), norm(original))
        self.assertEqual(joined.count(header), 5)                                        # …once per piece of the table

    def test_no_cut_inside_a_word_a_number_a_date_a_path_a_wikilink_or_bold(self):
        body = DOC.replace("# Task queue — a log\n", "")
        positions = []
        shift = 0
        for p in self.pieces:
            start = p["start"] - (len("# Task queue — a log\n") if p["start"] > 40 else 0)
            positions.append(start)
        for a in positions[1:]:
            self.assertFalse(body[a - 1].isalnum() and body[a].isalnum(), msg=repr(body[a - 20:a + 20]))
            before = body[:a]
            self.assertEqual(before.count("[["), before.count("]]"))
            self.assertEqual(before.count("**") % 2, 0)
            self.assertEqual(before.count("```") % 2, 0)
            self.assertFalse(body[a] == "|" and body[:a].rsplit("\n", 1)[-1].startswith("|") and body[a - 1] != "\n")

    def test_abbreviations_numbers_dates_and_initials_are_not_boundaries(self):
        text = "# T\n\n" + ("Short forms, e.g. this and i.e. that, etc. do not end a sentence. The number 3.14 and the date 05.02.2030 and "
                            "the version 7.3.12 are whole. A book by J. R. Smith is read. ") * 30
        ps = chunks.split_markdown(text)
        for p in ps:
            for bad in ("e.g.\n", "i.e.\n", "etc.\n", "3.\n14", "18.\n12", "5.\n1", "J.\nR"):
                self.assertNotIn(bad, p["text"])
            self.assertTrue(p["text"].rstrip().endswith(("sentence.", "whole.", "read.")), msg=repr(p["text"][-40:]))
        self.assertGreater(len(ps), 2)

    def test_a_table_is_whole_when_it_fits_and_cut_between_rows_with_its_header_otherwise(self):
        small = "# T\n\n" + TABLE[:TABLE.index("| Option 3")] + "\n\n" + "Word. " * 20
        self.assertEqual(len([p for p in chunks.split_markdown(small) if "Option 2 with a comment" in p["text"]]), 1)
        rows = [p for p in self.pieces if "| Option " in p["text"]]
        self.assertGreaterEqual(len(rows), 2)
        for p in rows:
            lines = p["text"].splitlines()
            self.assertIn("| Option | Price | What is there |\n|---|---|---|\n", p["text"])              # every piece of the table has its header
            first_data = re.search(r"^\| Option \d+ with", p["text"], re.M)                   # the first row of data…
            self.assertIsNotNone(first_data)
            self.assertLess(p["text"].index("|---|---|---|"), first_data.start())             # …comes after the repeated header
            for line in lines:
                if line.startswith("|"):
                    self.assertRegex(line, r"\|\s*$")                                                   # a row is whole

    def test_list_items_stay_whole_and_a_long_item_is_cut_by_sentences_with_the_indent(self):
        text = "# T\n\n## List\n\n" + "".join(f"- Item {i} is short.\n" for i in range(1, 30)) + "\n- " + ("A long item. " * 150) + "\n"
        ps = chunks.split_markdown(text)
        items = [p for p in ps if "Item 1 is short" in p["text"]]
        self.assertEqual(len(items), 1)
        for p in ps:
            lines = [l for l in p["text"].splitlines() if not l.startswith("> ↩")][1 if p["text"].startswith("> ↩") else 0:]
            for k, line in enumerate(lines):
                if k and line.startswith("  ") and not lines[k - 1].startswith("  "):
                    self.assertTrue(lines[k - 1].startswith("- "), msg=repr(lines[k - 1][:40]))         # a continuation follows its item or another continuation
                elif k and line.startswith("- ") and lines[k - 1].startswith("  "):
                    self.fail("a new item right after a continuation: " + repr(lines[k - 1][:40]))

    def test_a_code_block_is_atomic_and_a_long_one_is_cut_between_its_lines_with_closed_fences(self):
        code = "# T\n\n## Code\n\n```python\n" + "".join(f"x{i} = {i}\n" for i in range(300)) + "```\n"
        ps = chunks.split_markdown(code)
        pieces = [p for p in ps if "```" in p["text"]]
        self.assertGreater(len(pieces), 1)
        for p in pieces:
            self.assertEqual(p["text"].count("```") % 2, 0)
            self.assertIn("```python\n", p["text"])
            self.assertTrue(p["text"].rstrip().endswith("```"))
            self.assertIn("## Code", ps[0]["text"])                       # the heading stays with the first piece
        whole = "# T\n\n```sh\nqmd update\n```\n\n" + "Text. " * 100
        self.assertEqual(len([p for p in chunks.split_markdown(whole) if "qmd update" in p["text"]]), 1)

    def test_an_overlap_only_where_a_long_block_was_cut(self):
        text = "# T\n\n" + ("The first sentence of a long paragraph with a length of its own that is enough. " * 60) + "\n"
        ps = chunks.split_markdown(text)
        self.assertGreater(len(ps), 2)
        self.assertEqual([p["text"].startswith("> ↩ ") for p in ps], [False] + [True] * (len(ps) - 1))   # every piece after a forced cut
        tail = ps[1]["text"].split("\n", 1)[0]
        self.assertTrue(tail.endswith("is enough."), tail)                                          # the last sentence of the previous piece
        clean = "# T\n\n" + "A short paragraph of two sentences. One more sentence here.\n\n" * 60
        self.assertFalse(any(p["text"].startswith("> ↩") for p in chunks.split_markdown(clean)))        # clean boundaries: no overlap
        self.assertLessEqual(len(tail), chunks.OVERLAP_SHARE * (len(ps[0]["text"]) + 20))

    def test_the_frontmatter_keys_of_the_original_and_a_collision(self):
        fm, ps = chunks._document(DOC, "tasks/x.md", "x")
        self.assertEqual(fm, ["status: in progress", "date: 2030-01-02"])
        self.assertTrue(ps[0]["text"].startswith("---\nstatus: in progress"))
        fm2, ps2 = chunks._document("---\nsource: foreign\n---\n# T\n\nText.\n", "tasks/y.md", "y")
        self.assertEqual(fm2, [])
        self.assertTrue(ps2[0]["text"].startswith("```yaml\n---\nsource: foreign\n---\n```"))   # the block goes into the body

    def test_determinism(self):
        self.assertEqual(chunks.split_markdown(DOC), chunks.split_markdown(DOC))
        crlf = chunks.split_markdown(DOC.replace("\n", "\r\n"))
        self.assertEqual([p["start"] for p in crlf], [p["start"] for p in self.pieces])      # CRLF is normalised: the same pieces
        self.assertEqual([p["text"] for p in crlf], [p["text"] for p in self.pieces])

    def test_the_title_by_the_rule_of_qmd(self):
        self.assertEqual(chunks._title("text without a heading\n\n## H2 first\n\n# H1 later\n"), "H2 first")
        self.assertEqual(chunks._title("## 📝 Notes\n\n## The real one\n"), "The real one")
        self.assertEqual(chunks._title("### H3\n"), "H3")
        self.assertEqual(chunks._title("nothing\n", "file"), "file")
        self.assertEqual(self.pieces[0]["title"], "Task queue — a log")

    def test_a_giant_table_row_is_rewritten_as_a_list(self):
        row = "| Name | " + ("A very long cell with sentences. " * 150) + "|"
        ps = chunks.split_markdown("# T\n\n| col1 | col2 |\n|---|---|\n" + row + "\n| a | b |\n")
        self.assertTrue(all(len(p["text"]) <= chunks.MAX_CHARS * 5 // 4 for p in ps))
        self.assertTrue(any("- **col1**: Name\n- **col2**: A very long" in p["text"] for p in ps))


class Render(unittest.TestCase):
    def test_the_file_of_a_piece_is_deterministic_and_has_the_header(self):
        fm, ps = chunks._document(DOC, "tasks/queue.md", "queue")
        text = chunks.render("tasks/queue.md", ps[0]["title"], ps[0]["section"], ps[0]["number"], ps[0]["text"], fm, ps[0]["start"])
        self.assertTrue(text.startswith('---\nsource: "tasks/queue.md"\nchunk: 1\noffset: '))
        self.assertIn("\nstatus: in progress\ndate: 2030-01-02\n---\n# Task queue — a log\n\n", text)
        self.assertNotIn(" of ", text.splitlines()[1])                     # no «piece i of n»: an appended journal keeps its pieces
        later = chunks.render("tasks/queue.md", ps[2]["title"], ps[2]["section"], ps[2]["number"], ps[2]["text"], fm, ps[2]["start"])
        self.assertIn(f'chunk: {ps[2]["number"]}\n', later)
        self.assertIn("section: " + json.dumps(" › ".join(ps[2]["section"]), ensure_ascii=False), later)
        self.assertEqual(text, chunks.render("tasks/queue.md", ps[0]["title"], ps[0]["section"], ps[0]["number"], ps[0]["text"], fm, ps[0]["start"]))


QUOTE_A = "User (09:15): where is the spare key? "
QUOTE_B = "User (09:16): what is the code of the parking lot? "
DIARY = ("---\nstatus: in progress\n---\n# 2030-01-02, a day\n\n## Summary of the day\n\nSummary of the day: three tasks are done. " + ("One more sentence of the summary. " * 40) + "\n\n"
         "## Open\n\n" + ("Five questions are open, all on the cut. " * 40) + "\n\n"
         "## Turn log\n\n### 09:15\n" + QUOTE_A + "\n\n### 09:16\n" + QUOTE_B + "\n\n- an item of the log with the word «needle»\n\n"
         "## Outcome\n\n" + ("Outcome: all is closed and checked. " * 60) + "\n")


class SkippedSections(unittest.TestCase):
    """The sections that give no pieces (``SKIP_HEADINGS``): the automatic verbatim excerpts of a journal never reach the
    index — a quoted question would answer itself; the rest of the document is cut as before and the offsets of the pieces
    still point into the original."""

    def test_the_config_and_the_default(self):
        self.assertEqual(chunks.SKIP_HEADINGS, ("Turn log",))
        self.assertIn("Turn log", chunks.RULE_STAMP)

    def test_no_piece_holds_the_verbatim_quotes(self):
        ps = chunks.split_markdown(DIARY)
        joined = "".join(p["text"] for p in ps)
        self.assertNotIn("the spare key", joined)
        self.assertNotIn("the parking lot", joined)
        self.assertNotIn("«needle»", joined)                           # the list item of the section goes with it
        self.assertNotIn("Turn log", joined)
        self.assertIn("Summary of the day", joined)
        self.assertIn("Outcome", joined)
        self.assertFalse(any("Turn log" in " ".join(p["section"]) for p in ps))
        self.assertGreater(len(ps), 3)
        self.assertEqual([p["number"] for p in ps], list(range(1, len(ps) + 1)))
        for p in ps:
            self.assertLessEqual(len(p["text"]), chunks.MAX_CHARS * 5 // 4)
            self.assertTrue(p["text"].rstrip().endswith((".", "!", "?", ")")), msg=repr(p["text"][-40:]))

    def test_the_offsets_still_point_into_the_original_and_nothing_else_is_lost(self):
        ps = chunks.split_markdown(DIARY)
        head = DIARY.index("## Turn log\n")
        tail = DIARY.index("## Outcome\n")
        self.assertLess(head, tail)
        for p in ps:
            # a piece either stays clear of the section or spans it whole (the tail of the previous section and the heading of the next one join)
            self.assertTrue(p["end"] <= head or p["start"] >= tail or (p["start"] <= head and p["end"] >= tail), (p["number"], p["start"], p["end"]))
            self.assertIn(DIARY[p["start"]:p["start"] + 20], p["text"])                                       # the body starts where it says
            self.assertIn(DIARY[p["end"] - 20:p["end"]].strip(), p["text"])                                   # …and ends where it says
        self.assertEqual([p["start"] for p in ps], sorted(p["start"] for p in ps))
        lines = [l for p in ps for l in p["text"].splitlines() if not l.startswith("> ↩")]                # the overlaps aside
        norm = lambda s: " ".join(s.split())  # noqa: E731
        self.assertEqual(norm(" ".join(lines)), norm(DIARY.replace("# 2030-01-02, a day\n", "").replace(DIARY[head:tail], "")))

    def test_the_section_runs_to_the_next_heading_of_the_same_or_a_higher_level(self):
        text = ("# T\n\n## A\n\n" + "The text of section A as a whole. " * 60 + "\n\n## Turn log\n\n" + "Quote one verbatim. " * 80
                + "\n\n### Inside the log\n\n" + "Another quote inside. " * 80 + "\n\n## B\n\n" + "The text of section B as a whole. " * 60 + "\n")
        joined = "".join(p["text"] for p in chunks.split_markdown(text))
        self.assertNotIn("Quote one", joined)
        self.assertNotIn("Another quote", joined)
        self.assertIn("The text of section A", joined)
        self.assertIn("The text of section B", joined)
        nested = ("# T\n\n## Tasks\n\n### Turn log\n\n" + "A nested quote. " * 80 + "\n\n### Other\n\n" + "Another text of the section. " * 80 + "\n")
        joined = "".join(p["text"] for p in chunks.split_markdown(nested))
        self.assertNotIn("A nested quote", joined)                   # an H3 of that name goes as well, up to the next H3
        self.assertIn("Another text of the section", joined)

    def test_the_same_line_inside_a_code_block_is_not_a_heading(self):
        text = "# T\n\n```\n## Turn log\n```\n\n" + "Text after the code. " * 80 + "\n"
        joined = "".join(p["text"] for p in chunks.split_markdown(text))
        self.assertIn("## Turn log", joined)                   # it is the content of a block of code: kept
        self.assertIn("Text after the code", joined)

    def test_case_and_blanks_do_not_matter_and_another_list_can_be_given(self):
        text = "# T\n\n##  turn LOG  ##\n\n" + "A quote in any case. " * 80 + "\n\n## B\n\n" + "Text of B. " * 80 + "\n"
        self.assertNotIn("A quote in any case", "".join(p["text"] for p in chunks.split_markdown(text)))
        self.assertIn("the spare key", "".join(p["text"] for p in chunks.split_markdown(DIARY, skip=())))          # an empty list cuts everything
        other = chunks.split_markdown(DIARY, skip=("Outcome",))
        joined = "".join(p["text"] for p in other)
        self.assertIn("the spare key", joined)                          # the default list is not applied when another one is given
        self.assertNotIn("Outcome", joined)
        self.assertEqual([p["text"] for p in chunks.split_markdown(DIARY)], [p["text"] for p in chunks.split_markdown(DIARY, skip=None)])

    def test_a_document_of_the_skipped_section_alone_is_one_empty_piece(self):
        ps = chunks.split_markdown("# Journal\n\n## Turn log\n\n" + "Quote. " * 80 + "\n")
        self.assertEqual(len(ps), 1)
        self.assertEqual((ps[0]["text"], ps[0]["title"], ps[0]["number"]), ("", "Journal", 1))
        ps = chunks.split_markdown("# Turn log\n\n" + "Quote. " * 80 + "\n\n# B\n\n" + "Text of B. " * 80 + "\n")   # the title line is that heading
        self.assertEqual(len(ps), 1)
        self.assertIn("Text of B", ps[0]["text"])
        self.assertNotIn("Quote", ps[0]["text"])
        ps = chunks.split_markdown("---\nstatus: in progress\n---\n## Turn log\n\n" + "Quote. " * 80 + "\n")   # the frontmatter stays in the head
        self.assertEqual(len(ps), 1)
        self.assertTrue(ps[0]["text"].startswith("---\nstatus: in progress\n---"))
        self.assertNotIn("Quote", ps[0]["text"])

    def test_the_rendered_file_carries_no_quote_and_the_offsets_grow(self):
        fm, ps = chunks._document(DIARY, "journal/2030-01-02.md", "2030-01-02")
        files = [chunks.render("journal/2030-01-02.md", p["title"], p["section"], p["number"], p["text"], fm, p["start"]) for p in ps]
        self.assertTrue(all("the spare key" not in f and "Turn log" not in f for f in files))
        self.assertTrue(all('offset: %d\n' % p["start"] in f for p, f in zip(ps, files)))
        after = [p["start"] for p in ps if "Outcome: all is closed" in p["text"]]
        self.assertTrue(after, after)                                                                    # the section after the skipped one is cut
        self.assertTrue(any(p["start"] >= DIARY.index("## Outcome\n") for p in ps))                      # …from its own offsets, past the skipped section
        self.assertGreater(ps[-1]["end"], DIARY.index("Outcome: all is closed"))


class Root(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="chunks-test-"))
        self.origin = self.tmp / "origin"
        (self.origin / "private").mkdir(parents=True)
        (self.origin / "a.md").write_text(DOC, encoding="utf-8")
        (self.origin / "private" / "ignored.md").write_text("# Ignored\n\nText.\n", encoding="utf-8")
        (self.origin / "notes.txt").write_text("not markdown", encoding="utf-8")
        self.root = self.tmp / "root"
        self.root.mkdir()
        (self.root / chunks.MANIFEST).write_text(json.dumps({"version": 1, "root": str(self.root), "collections": {
            "tasks": {"origin": str(self.origin), "pattern": ["**/*.md"], "ignore": ["private/**"]}}}), encoding="utf-8")
        self.p = {"LIM_CHUNKS_ROOT": str(self.root)}
        self.env = mock.patch.dict(os.environ, self.p)
        self.env.start()

    def tearDown(self):
        self.env.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_default_root_and_the_manifest(self):
        self.assertEqual(chunks.default_root(), self.root)
        self.assertEqual(chunks.chunked_collections(), frozenset({"tasks"}))
        self.assertEqual(chunks.origin_of("tasks"), str(self.origin))
        self.assertIsNone(chunks.origin_of("nope"))
        self.assertEqual(chunks.chunked_collections(self.tmp / "elsewhere"), frozenset())
        self.assertIsNone(chunks.load_manifest(self.tmp / "elsewhere"))

    def test_generate_is_incremental_and_removes_only_its_own_pieces(self):
        r = chunks.generate("tasks")
        self.assertEqual((r["documents"], r["errors"], r["removed"]), (1, [], 0))
        self.assertGreater(r["chunks"], 1)
        self.assertEqual(r["written"], r["chunks"])
        names = sorted(p.name for p in (self.root / "tasks").iterdir())
        self.assertTrue(all(chunks.is_chunk_path(n) and n.startswith("a.") for n in names), names)
        self.assertFalse((self.root / "tasks" / "private").exists())        # the ignore of the manifest
        again = chunks.generate("tasks")
        self.assertEqual((again["written"], again["unchanged"], again["chunks"]), (0, 1, r["chunks"]))
        with self.assertRaises(FileNotFoundError):
            chunks.generate("nope")
        # a shorter original: the pieces beyond the new number go
        (self.origin / "a.md").write_text("# Short\n\nText.\n", encoding="utf-8")
        os.utime(self.origin / "a.md", ns=(0, 10 ** 12))
        r3 = chunks.generate("tasks")
        self.assertEqual(r3["chunks"], 1)
        self.assertEqual(sorted(p.name for p in (self.root / "tasks").iterdir()), ["a.01.md"])
        # a foreign file with the name of a piece is never touched
        (self.root / "tasks" / "b.01.md").write_text('---\nsource: "tasks/other.md"\n---\n# x\n', encoding="utf-8")
        (self.root / "tasks" / "c.01.md").write_text("no header at all\n", encoding="utf-8")
        (self.root / "tasks" / "README.md").write_text("not a piece\n", encoding="utf-8")
        (self.origin / "a.md").unlink()
        r4 = chunks.generate("tasks")
        self.assertEqual((r4["removed"], r4["documents"]), (1, 0))
        self.assertEqual(sorted(p.name for p in (self.root / "tasks").iterdir()), ["README.md", "b.01.md", "c.01.md"])
        self.assertEqual(json.loads((self.root / chunks.STATE).read_text(encoding="utf-8"))["tasks"], {})

    def test_no_half_written_files_and_the_state(self):
        chunks.generate("tasks")
        self.assertFalse(list(self.root.rglob("*.tmp")))
        st = json.loads((self.root / chunks.STATE).read_text(encoding="utf-8"))
        self.assertEqual(st["tasks"]["a.md"][2], len(chunks.split_markdown(DOC)))

    def test_force_and_the_lock(self):
        r = chunks.generate("tasks")
        self.assertEqual(chunks.generate("tasks", force=True)["written"], 0)       # the same content: nothing is written
        self.assertEqual(r["locked"], True)
        with chunks._Lock(self.root) as first:
            self.assertTrue(first.held)
            import fcntl
            fd2 = os.open(self.root / chunks.LOCK, os.O_RDWR)
            try:
                with self.assertRaises(OSError):
                    fcntl.flock(fd2, fcntl.LOCK_EX | fcntl.LOCK_NB)         # one writer at a time
            finally:
                os.close(fd2)
        with mock.patch.object(chunks, "LOCK_WAIT", 0):
            with chunks._Lock(self.root) as first:
                r2 = chunks.generate("tasks")                                 # the root is locked: it goes away with a warning
                self.assertEqual((r2["locked"], r2["written"]), (False, 0))
                self.assertIn("locked", r2["errors"][0][1])

    def test_generate_writes_no_piece_of_the_skipped_section_and_cuts_again_once_when_the_rule_changes(self):
        """The generator honours SKIP_HEADINGS: no file of the pieces holds the verbatim quotes of the journal; the state
        remembers the cut rule (``_rules``) and when it changes every original is cut again once, mtime and size alike."""
        (self.origin / "d.md").write_text(DIARY, encoding="utf-8")
        r = chunks.generate("tasks")
        self.assertEqual(r["documents"], 2)
        files = {p.name: p.read_text(encoding="utf-8") for p in (self.root / "tasks").iterdir()}
        self.assertTrue(all("the spare key" not in t and "the parking lot" not in t for t in files.values()))
        self.assertEqual(sorted(n for n in files if n.startswith("d.")), ["d.%02d.md" % i for i in range(1, len(chunks.split_markdown(DIARY)) + 1)])
        self.assertEqual(json.loads((self.root / chunks.STATE).read_text(encoding="utf-8"))["_rules"], {"tasks": chunks.RULE_STAMP})
        again = chunks.generate("tasks")
        self.assertEqual((again["written"], again["unchanged"]), (0, 2))                 # the same rule: nothing is read again
        state = json.loads((self.root / chunks.STATE).read_text(encoding="utf-8"))
        state["_rules"]["tasks"] = "1|"
        (self.root / chunks.STATE).write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
        recut = chunks.generate("tasks")
        self.assertEqual((recut["written"], recut["unchanged"]), (0, 0))                 # read and cut again, the files are the same
        self.assertEqual(recut["documents"], 2)
        self.assertEqual(json.loads((self.root / chunks.STATE).read_text(encoding="utf-8"))["_rules"], {"tasks": chunks.RULE_STAMP})
        with mock.patch.object(chunks, "RULE_STAMP", "3|other"):
            self.assertEqual(chunks.generate("tasks")["unchanged"], 0)
        # a diary with the section alone: one piece of the head alone
        (self.origin / "only.md").write_text("# The log alone\n\n## Turn log\n\n" + "Quote. " * 80 + "\n", encoding="utf-8")
        r2 = chunks.generate("tasks")
        self.assertEqual(r2["errors"], [])
        self.assertEqual((self.root / "tasks" / "only.01.md").read_text(encoding="utf-8"), '---\nsource: "tasks/only.md"\nchunk: 1\noffset: 0\n---\n# The log alone\n')

    def test_stale_pieces_in_the_directories_of_the_originals_go_and_foreign_files_stay(self):
        """An original in a directory of its own (research/<topic>/<note>.md) has its pieces there too; when it is gone they
        go — in that directory, not only at the top of the collection — with the empty directory; a piece of a piece (the
        result of a manifest that named the pieces as the originals) goes the same way; a foreign file stays."""
        (self.origin / "sub").mkdir()
        (self.origin / "sub" / "n.md").write_text(DOC, encoding="utf-8")
        r = chunks.generate("tasks")
        self.assertEqual(r["errors"], [])
        nested = sorted(p.name for p in (self.root / "tasks" / "sub").iterdir())
        self.assertEqual(nested, ["n.%02d.md" % i for i in range(1, len(chunks.split_markdown(DOC)) + 1)])
        (self.root / "tasks" / "sub" / "n.99.md").write_text('---\nsource: "tasks/sub/n.md"\nchunk: 99\n---\n# n\n\nan extra one\n', encoding="utf-8")
        (self.root / "tasks" / "sub" / "n.01.01.md").write_text('---\nsource: "tasks/sub/n.01.md"\nchunk: 1\n---\n# n\n\na piece of a piece\n', encoding="utf-8")
        (self.root / "tasks" / "sub" / "README.md").write_text("not a piece\n", encoding="utf-8")
        (self.root / "tasks" / "sub" / "foreign.01.md").write_text('---\nsource: "tasks/other.md"\nchunk: 1\n---\n# x\n', encoding="utf-8")
        (self.origin / "sub" / "n.md").unlink()
        r2 = chunks.generate("tasks")
        self.assertEqual((r2["removed"], r2["errors"]), (len(nested) + 2, []))
        self.assertEqual(sorted(p.name for p in (self.root / "tasks" / "sub").iterdir()), ["README.md", "foreign.01.md"])
        (self.root / "tasks" / "sub" / "README.md").unlink()
        (self.root / "tasks" / "sub" / "foreign.01.md").unlink()
        r3 = chunks.generate("tasks")
        self.assertEqual((r3["removed"], r3["errors"]), (0, []))
        self.assertFalse((self.root / "tasks" / "sub").exists())             # nothing left inside: the directory goes

    def test_generate_all_and_errors_of_one_original(self):
        (self.origin / "bad.md").write_bytes(b"\xff\xfe\x00bad")
        out = chunks.generate_all()
        self.assertEqual(set(out), {"tasks"})
        self.assertEqual(len(out["tasks"]["errors"]), 1)
        self.assertEqual(out["tasks"]["documents"], 1)                        # the good one is done all the same
        self.assertIn("bad.md", out["tasks"]["errors"][0][0])
        (self.root / chunks.MANIFEST).unlink()
        self.assertEqual(chunks.generate_all(), {})

    def test_read_config_and_switch_config(self):
        cfg = self.tmp / "index.yml"
        raw = ('global_context: "Context"\ncollections:\n  owner:\n    path: /tmp/vault\n    pattern: "**/*.md"\n'
               '    ignore: ["private/**", "a, b"]\n    context:\n      "/": "Notes"\n  tasks:\n    path: /tmp/vault/private/tasks\n'
               '    pattern: "**/*.md"\n    update: old hook\nmodels:\n  embed: "http://127.0.0.1:8199/v1#q"\n')
        cfg.write_text(raw, encoding="utf-8")
        data = chunks.read_config(cfg)
        self.assertEqual(set(data["collections"]), {"owner", "tasks"})
        self.assertEqual(data["collections"]["owner"]["path"], "/tmp/vault")
        self.assertEqual(data["collections"]["owner"]["ignore"], ["private/**", "a, b"])
        self.assertEqual(data["collections"]["owner"]["context"], {"/": "Notes"})
        self.assertEqual(data["collections"]["tasks"]["update"], "old hook")
        self.assertEqual(data["raw"], raw)
        (self.root / chunks.MANIFEST).write_text(json.dumps({"version": 1, "root": str(self.root), "collections": {
            "tasks": {"origin": "/tmp/vault/private/tasks", "pattern": ["**/*.md"], "ignore": []}}}), encoding="utf-8")
        with mock.patch.dict(os.environ, {"LIM_CHUNKS_ROOT": str(self.root)}):
            chunks.switch_config(cfg, self.root)
        text = cfg.read_text(encoding="utf-8")
        self.assertIn(f"    path: {self.root}/tasks\n    update: {chunks.shlex.quote(sys.executable)} ", text)
        self.assertNotIn("old hook", text)
        self.assertIn('global_context: "Context"\ncollections:\n  owner:\n    path: /tmp/vault\n    pattern: "**/*.md"\n'
                      '    ignore: ["private/**", "a, b"]\n    context:\n      "/": "Notes"\n  tasks:\n', text)   # the rest character by character
        self.assertIn('models:\n  embed: "http://127.0.0.1:8199/v1#q"\n', text)
        self.assertEqual(len(list(self.tmp.glob("index.yml.bak-*"))), 1)
        (self.root / chunks.MANIFEST).write_text(json.dumps({"version": 1, "root": str(self.root), "collections": {
            "nope": {"origin": "/x", "pattern": ["**/*.md"], "ignore": []}}}), encoding="utf-8")
        with self.assertRaises(ValueError):
            chunks.switch_config(cfg, self.root, backup=False)
        self.assertEqual(cfg.read_text(encoding="utf-8"), text)

    def test_the_rule_is_stamped_per_collection_so_a_changed_rule_recuts_every_collection(self):
        """The stamp of the rule is kept per collection: with one stamp for all, generate_all would write the new one into the
        state after the first collection and every next one would read it as its own — after SKIP_HEADINGS had gained a
        section, ``aaa`` would be cut again and ``zzz`` would keep the pieces of a section that gives none any more."""
        base = self.tmp / "rule"
        origin = base / "origin"
        text = ("# A document\n\n" + "The first paragraph of text. " * 60 + "\n\n## Turn log\n\n" + "An automatic excerpt of a turn. " * 220
                + "\n\n## Decision\n\n" + "The decision is made here. " * 60)
        root = base / "root"
        root.mkdir(parents=True)
        collections = {}
        for name in ("aaa", "zzz"):                      # the order generate_all goes in: sorted names
            (origin / name).mkdir(parents=True)
            (origin / name / "doc.md").write_text(text, encoding="utf-8")
            collections[name] = {"origin": str(origin / name), "pattern": ["*.md"], "ignore": []}
        (root / chunks.MANIFEST).write_text(json.dumps({"version": 1, "root": str(root), "collections": collections}), encoding="utf-8")
        with mock.patch.object(chunks, "SKIP_HEADINGS", ()), mock.patch.object(chunks, "RULE_STAMP", "1|"):
            first = chunks.generate_all(root=root)
        self.assertEqual({k: v["unchanged"] for k, v in first.items()}, {"aaa": 0, "zzz": 0})
        stale = lambda: {k: sum(1 for p in (root / k).glob("*.md") if "An automatic excerpt" in p.read_text(encoding="utf-8")) for k in ("aaa", "zzz")}  # noqa: E731
        self.assertEqual(stale(), {"aaa": 4, "zzz": 4})
        with mock.patch.object(chunks, "SKIP_HEADINGS", ("Turn log",)), mock.patch.object(chunks, "RULE_STAMP", "2|Turn log"):
            second = chunks.generate_all(root=root)
            self.assertEqual({k: (v["unchanged"], v["written"] > 0) for k, v in second.items()}, {"aaa": (0, True), "zzz": (0, True)})   # BOTH are cut again
            self.assertEqual({k: sorted(p.name for p in (root / k).glob("*.md")) for k in ("aaa", "zzz")}, {"aaa": ["doc.01.md", "doc.02.md"], "zzz": ["doc.01.md", "doc.02.md"]})
            self.assertEqual(stale(), {"aaa": 0, "zzz": 0})
            self.assertEqual(json.loads((root / chunks.STATE).read_text(encoding="utf-8"))["_rules"], {"aaa": "2|Turn log", "zzz": "2|Turn log"})
            third = chunks.generate_all(root=root)
            self.assertEqual({k: (v["unchanged"], v["written"]) for k, v in third.items()}, {"aaa": (1, 0), "zzz": (1, 0)})     # the rule is the same again: nothing is read
            # a state written before the stamps were per collection (the one common ``_rule``): every collection takes it as its own
            state = json.loads((root / chunks.STATE).read_text(encoding="utf-8"))
            state["_rule"] = state.pop("_rules")["aaa"]
            (root / chunks.STATE).write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
            self.assertEqual({k: v["unchanged"] for k, v in chunks.generate_all(root=root).items()}, {"aaa": 1, "zzz": 1})
            self.assertEqual(set(json.loads((root / chunks.STATE).read_text(encoding="utf-8"))["_rules"]), {"aaa", "zzz"})
            self.assertNotIn("_rule", json.loads((root / chunks.STATE).read_text(encoding="utf-8")))

    def test_pieces_lost_on_disk_are_written_again_and_the_cli_has_force(self):
        """Pieces deleted by hand (a cleanup) must be written again although the original did not change: the state remembers
        them, and ``qmd update`` would take the collection out of its index. The generator compares the number of the pieces
        in the state with the files on disk and cuts such an original again (``restored``)."""
        r = chunks.generate("tasks")
        n = r["chunks"]
        self.assertGreaterEqual(n, 3)
        gone = sorted((self.root / "tasks").glob("a.*.md"))[:2]
        for p in gone:
            p.unlink()
        (self.origin / "later.md").write_text("# Later\n\nThe text of the later original. " * 30 + "\n", encoding="utf-8")
        os.utime(self.origin / "later.md", ns=(10 ** 12, 10 ** 12 + 5))
        again = chunks.generate("tasks")
        self.assertEqual((again["restored"], again["unchanged"], again["documents"]), (1, 0, 2))
        self.assertEqual(sorted(p.name for p in (self.root / "tasks").iterdir()), ["a.%02d.md" % i for i in range(1, n + 1)] + ["later.01.md"])
        self.assertEqual(again["errors"], [])
        quiet = chunks.generate("tasks")
        self.assertEqual((quiet["restored"], quiet["unchanged"], quiet["written"]), (0, 2, 0))        # everything is on disk: nothing is read
        for p in (self.root / "tasks").glob("later.*.md"):
            p.unlink()
        with mock.patch("sys.stderr", new_callable=__import__("io").StringIO) as err:
            self.assertEqual(chunks.main(["generate", "tasks"]), 0)                                  # the hook of qmd before its update
        self.assertIn("1 original(s) cut again", err.getvalue())
        self.assertTrue((self.root / "tasks" / "later.01.md").is_file())
        with mock.patch("sys.stderr", new_callable=__import__("io").StringIO) as err:
            self.assertEqual(chunks.main(["generate", "--force", "tasks"]), 0)                       # --force: every original again, the same files
        self.assertIn("unchanged 0,", err.getvalue())
        self.assertFalse(list(self.root.rglob("*.tmp")))
        self.assertEqual(chunks.main(["--force"]), 1)                                                 # alone it is not a command

    def test_a_piece_is_never_an_original_and_init_refuses_a_directory_of_pieces_alone(self):
        """``init`` on a config naming the directory of the PIECES of another root (no manifest there) must not take it for the
        origin: the generator would cut every piece into pieces again (``README.01.01.md``). The pieces are recognised by
        their own ``source:`` and ``chunk:``: ``init`` refuses a directory of pieces alone, ``generate`` skips the pieces
        among the originals and says so; an original with a ``source:`` of its own and no ``chunk:`` stays one."""
        foreign = self.tmp / "standroot" / "system"
        foreign.mkdir(parents=True)
        (foreign / "README.01.md").write_text(chunks.render("system/README.md", "README", ["Section"], 1, "The body of a piece. " * 60, [], offset=0), encoding="utf-8")
        (foreign / "README.02.md").write_text(chunks.render("system/README.md", "README", ["Section"], 2, "The second body. " * 60, [], offset=900), encoding="utf-8")
        cfg = self.tmp / "foreign.yml"
        cfg.write_text("collections:\n  system:\n    path: %s\n    pattern: \"**/*.md\"\n" % foreign, encoding="utf-8")
        with self.assertRaises(ValueError) as refused:
            chunks.init_manifest(cfg, self.root, collections=["system"])
        self.assertIn("PIECES of another root", str(refused.exception))
        self.assertFalse((self.root / "system").exists())                                            # nothing is written
        with mock.patch.object(chunks, "_config_path", return_value=cfg), mock.patch("sys.stderr", new_callable=__import__("io").StringIO) as err:
            self.assertEqual(chunks.main(["init", "system"]), 1)                                     # the CLI says it and writes nothing
        self.assertIn("nothing is written", err.getvalue())
        self.assertEqual(list(chunks.load_manifest(self.root)["collections"]), ["tasks"])             # the manifest of the fixture: not a word about «system»
        # a manifest of the old kind (the pieces named as the origin) is still refused by generate, nothing is written
        (self.root / chunks.MANIFEST).write_text(json.dumps({"version": 1, "root": str(self.root), "collections": {
            "system": {"origin": str(self.root / "system"), "pattern": ["**/*.md"], "ignore": []}}}), encoding="utf-8")
        (self.root / "system").mkdir()
        shutil.copytree(foreign, self.root / "system", dirs_exist_ok=True)
        r = chunks.generate("system")
        self.assertEqual((r["written"], r["documents"]), (0, 0))
        self.assertIn("pieces as the origin", r["errors"][0][1])
        # a mixed directory: the originals are cut, a piece among them is skipped and said, an original with its own source: stays
        mixed = self.tmp / "mixed" / "system"
        mixed.mkdir(parents=True)
        shutil.copy(foreign / "README.01.md", mixed / "README.01.md")
        (mixed / "2030-01-03.md").write_text("---\nsource: https://example.com/notes\nstatus: active\n---\n# 2030-01-03\n\nA note of the day. " * 40 + "\n", encoding="utf-8")
        cfg.write_text("collections:\n  system:\n    path: %s\n    pattern: \"**/*.md\"\n" % mixed, encoding="utf-8")
        chunks.init_manifest(cfg, self.root, collections=["system"])
        self.assertEqual(chunks.origin_of("system"), str(mixed))                                     # not pieces alone: taken as it stands
        for p in (self.root / "system").iterdir():
            p.unlink()
        r2 = chunks.generate("system")
        self.assertEqual((r2["documents"], r2["written"], r2["restored"]), (1, r2["chunks"], 0))
        self.assertEqual((r2["errors"][0][0], "pieces themselves" in r2["errors"][0][1]), ("README.01.md", True))
        self.assertFalse(list((self.root / "system").glob("README.01.*.md")))                         # never a piece of a piece
        names = sorted(p.name for p in (self.root / "system").iterdir())
        self.assertTrue(names and all(n.startswith("2030-01-03.") and chunks.is_chunk_path(n) for n in names), names)   # the daily note by its name is not a piece: an original
        self.assertEqual(list(json.loads((self.root / chunks.STATE).read_text(encoding="utf-8"))["system"]), ["2030-01-03.md"])
        self.assertTrue(chunks._is_piece_file(self.root / "system" / names[0]))       # …and what was written IS a piece
        self.assertFalse(chunks._is_piece_file(self.origin / "a.md"))                                # an original is not

    def test_init_on_a_switched_config_keeps_the_originals_and_generate_refuses_the_pieces_as_originals(self):
        """``init`` run again after ``switch``: the config points at the pieces, the manifest of that root keeps the originals —
        they are taken from there; without such a manifest ``init`` refuses (the directory holds pieces alone); a manifest
        that names the directory of the pieces as the origin is refused by ``generate``, nothing is written."""
        chunks.generate("tasks")
        cfg = self.tmp / "index.yml"
        cfg.write_text('collections:\n  tasks:\n    path: %s\n    pattern: "**/*.md"\n    ignore: ["private/**"]\n' % (self.origin), encoding="utf-8")
        chunks.init_manifest(cfg, self.root, collections=["tasks"])
        chunks.switch_config(cfg, self.root, backup=False)
        self.assertIn(str(self.root / "tasks"), cfg.read_text(encoding="utf-8"))
        (self.root / chunks.MANIFEST).unlink()
        self.assertIsNone(chunks.load_manifest(self.root))
        with self.assertRaises(ValueError):                                       # the switched config, the manifest of the root gone: the pieces are no originals
            chunks.init_manifest(cfg, self.root, collections=["tasks"])
        self.assertIsNone(chunks.load_manifest(self.root))
        (self.root / chunks.MANIFEST).write_text(json.dumps({"version": 1, "root": str(self.root), "collections": {
            "tasks": {"origin": str(self.root / "tasks"), "pattern": ["**/*.md"], "ignore": ["private/**"]}}}), encoding="utf-8")
        self.assertEqual(chunks.origin_of("tasks"), str(self.root / "tasks"))
        r = chunks.generate("tasks")
        self.assertEqual((r["written"], r["documents"]), (0, 0))                         # refused: the pieces are not originals
        self.assertIn("pieces as the origin", r["errors"][0][1])
        self.assertFalse(any(".01.01." in p.name for p in (self.root / "tasks").iterdir()))
        # the manifest of the switched root still knows the originals: init keeps them
        (self.root / chunks.MANIFEST).write_text(json.dumps({"version": 1, "root": str(self.root), "collections": {
            "tasks": {"origin": str(self.origin), "pattern": ["**/*.md"], "ignore": ["private/**"]}}}), encoding="utf-8")
        chunks.init_manifest(cfg, self.root, collections=["tasks"])
        self.assertEqual(chunks.origin_of("tasks"), str(self.origin))
        n = len(chunks.split_markdown(DOC))
        self.assertEqual(sorted(p.name for p in (self.root / "tasks").iterdir()), ["a.%02d.md" % i for i in range(1, n + 1)])

    def test_init_manifest_and_the_cli(self):
        cfg = self.tmp / "index.yml"
        cfg.write_text('collections:\n  tasks:\n    path: /tmp/vault/private/tasks\n    pattern: "**/*.md"\n    ignore: ["**/*-materials/**"]\n'
                       '  other:\n    path: /tmp/o\n    pattern: "*.md"\n', encoding="utf-8")
        path = chunks.init_manifest(cfg, self.root, collections=["tasks"])
        self.assertEqual(path, self.root / chunks.MANIFEST)
        m = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(m["collections"], {"tasks": {"origin": "/tmp/vault/private/tasks", "pattern": ["**/*.md"], "ignore": ["**/*-materials/**"]}})
        chunks.init_manifest(cfg, self.root)
        self.assertEqual(set(m["collections"]) | {"other"}, {"tasks", "other"})
        del m
        with mock.patch.dict(os.environ, {"LIM_CHUNKS_ROOT": str(self.root)}), mock.patch("sys.stdout", new_callable=__import__("io").StringIO) as out:
            self.assertEqual(chunks.main(["status"]), 0)
        self.assertIn("tasks: /tmp/vault/private/tasks", out.getvalue())
        self.assertEqual(chunks.main(["bogus"]), 1)
        self.assertEqual(chunks.main(["generate", "nope"]), 0)             # the hook never stops qmd
        with mock.patch.dict(os.environ, {"LIM_CHUNKS_ROOT": str(self.root), "LIM_CHUNKS_STRICT": "1"}):
            self.assertEqual(chunks.main(["generate", "nope"]), 1)
        with mock.patch.object(chunks, "_config_path", return_value=self.tmp / "missing.yml"), mock.patch("sys.stderr", new_callable=__import__("io").StringIO):
            self.assertEqual(chunks.main(["init", "tasks"]), 1)           # without a readable index.yml: an error, nothing written
        self.assertFalse((self.root / "missing.yml").exists())

    def test_the_cli_says_an_absent_origin_and_does_not_fall(self):
        """A run that ends early (no directory of the originals) has its error printed, not a traceback; the hook stays 0."""
        shutil.rmtree(self.origin)
        with mock.patch("sys.stderr", new_callable=__import__("io").StringIO) as err:
            self.assertEqual(chunks.main(["generate", "tasks"]), 0)
        self.assertIn("the directory of the originals is not there", err.getvalue())


if __name__ == "__main__":
    unittest.main()
