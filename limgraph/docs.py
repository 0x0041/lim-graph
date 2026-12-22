"""Documents of the qmd index for the recall, the measurement and lim-docs — one code for all three (standard library only).

``texts``      what the reranker scores and where the status of a document is read from (relevance.doc_status):
               title + the first DOC_CHARS characters of the body, from the qmd index, read-only; with ``chunks``
               ({path: the chunk of the vector search}) a document longer than DOC_CHARS is scored by title + the whole
               chunk of the index that holds that window (``full_chunk``: content_vectors says where every chunk starts;
               a chunk longer than CHUNK_CHARS is cut at the end of a sentence) — the place the vector search found lies
               deeper than the window of the head, in the sections ``chunk_sections`` of the filter (relevance.DEFAULT_CHUNK_SECTIONS);
               without a chunk in the index — the window itself; the status is still read from the head;
``candidates`` the BM25 pool: the stemmed expression of core.py in every collection, then one stem at a time in every
               collection of the route — the first one and the notes before the rest — in native order, at most POOL.
               With ``sections`` the collections are those of the route of the question (``collections_for``, ``SECTIONS``);
               with ``expr`` and ``added`` — the BM25 expression of ``expand`` and its added words, each searched alone;
``vcandidates`` the vector pool: ``qmd vsearch <question> -c <collection>... -n <k> --format json`` over the collections
               of the route in one call; a path once, with the score and the content (``snippet``) of its best chunk
               as qmd prints them;
``expand``     the expansion of the question: the other names of the entities met in it (``aliases``) and the
               manual synonyms (``synonyms``) → the expanded question (the vector query and the second variant of the
               reranker) and the BM25 expression;
``lookup``     the whole path over the route: BM25 ∪ vector pool → the reranker floor → the status of every
               survivor → the top-n; a failed vector search over a word pool that answered is not a failure of the channel:
               the output goes out by the words with the note of ``vector_failure`` (documents without vectors — ``pending`` —
               make qmd answer code 1 to every vsearch until ``qmd embed`` runs; ``refresh`` runs ``qmd update`` and ``qmd embed``);
``search``     ``qmd search <expr> -c <collection> -n <n> --format json``: an error is not an empty result.

qmd search takes AND and OR as ordinary words (two words joined by either operator find nothing where the same two words
without it do), so the expression goes to qmd as it is — for a qmd that understands it — and every added
word is in the pool through its own search, as the stems are.

``table`` — {section: collections} instead of ``SECTIONS`` (the key ``sections`` of the settings); ``index`` and ``config`` — the
qmd index and the qmd config of the caller instead of the default paths of core.default_paths.

The chunked index: a collection whose qmd config points to a root of pieces (``limgraph.chunks``, the manifest of the root
names the collections) is searched as ever, but every hit is the ORIGINAL document again — the path of the piece is mapped
back to the original (``_original``), the pieces of one original collapse into one path, the status is still read from the
head of the document and the reranker reads the best piece of it (the piece of the vector hit, else the piece with the most
stems of the question, else the first one): ``texts`` reads the pieces from the index by the range of their names and
``lookup`` reports the piece and its section of the headings next to the path of the original. Without the manifest of the
root every function here works on whole documents.
"""
from __future__ import annotations

import inspect
import json
import logging
import re
import sqlite3
import subprocess
from pathlib import Path

from .secrets import qmd_env

LOG = logging.getLogger("lim-graph")

DOC_CHARS = 600      # the reranker reads title + this many characters of the document
CHUNK_CHARS = 8000   # …and title + the whole chunk of the index (qmd keeps one vector per chunk of 2 500–3 000 characters) when the vector search found one: a longer chunk is cut at the end of a sentence up to this many characters (≈ 2 500 tokens)
POOL = 20            # BM25 candidates before the relevance floor
COLLECTIONS = ("notes", "owner")   # the default of lim-docs and of a search without a route
TEXT_COLS = ("content", "text", "doc", "body", "data")
SECTIONS = {          # a section of the memory → its qmd collections; the key ``sections`` of the settings replaces the table
    "notes": ("notes",),          # short notes with decisions and outcomes
    "tasks": ("tasks",),          # task files
    "system": ("system",),        # how the installation is built: READMEs, the stack
    "journal": ("journal",),      # daily notes
    "research": ("research",),    # reports, a folder per topic
    "library": ("library",),      # reference material
    "owner": ("owner",),          # the owner's own notes
    "archive": ("archive",),      # what is kept but not searched by a route
    "sources": ("sources",),      # raw documents of other people
}
NOTES_SECTION = "notes"
VECTOR_K = 10        # vector candidates of one qmd vsearch call over the collections of the route
VECTOR_PIECES = 6    # …asked for as this many times more hits when a collection of the route is chunked: vsearch answers with pieces, several of one document, and the pieces fold onto their originals and are cut to ``k`` documents again — with ``k`` pieces alone the channel would bring only a few documents
MAX_POOL = 40        # BM25 ∪ vector candidates before the reranker
ADDED_MAX = 8        # added words of the expansion, each searched alone in every collection of the route
VTIMEOUT = 60        # seconds for qmd vsearch: it expands the question with a model (seconds, not tenths)
REFRESH_TIMEOUT = 3600   # seconds for qmd update and for qmd embed of one refresh (docs.refresh): the vectors of a few dozen documents can take minutes
PENDING_TIP = re.compile(r"(\d+) documents? need embeddings", re.I)   # what qmd answers to vsearch while documents have no vectors


class QmdUnavailable(Exception):
    """qmd did not answer: an error is not an empty result."""


class IndexUnavailable(Exception):
    """The qmd index did not open or does not read: nothing is dropped silently."""


def _core():
    from . import core      # lazy: core imports this module at load
    return core


def tokens(query: str) -> list[str]:
    """Search words of the query (core.query_tokens)."""
    return _core().query_tokens(query)


def expression(toks: list[str]) -> str:
    """All stems together as an FTS5 query — the light stemming of core.py."""
    return _core()._fts_expr(toks)


def term(tok: str) -> str:
    """One search term as an FTS5 prefix (core._fts_term)."""
    return _core()._fts_term(tok)


def path_of(hit: dict) -> str | None:
    """``qmd://<collection>/<path>`` → ``<collection>/<path>``; None for a hit without a file."""
    return str(hit.get("file", "")).replace("qmd://", "") or None


def collections_for(sections, table=None) -> tuple:
    """The collections of the route: the collections of every section in the order of the sections, a collection once.
    ``table`` — {section: collections} instead of ``SECTIONS``. An unknown section is an error, not a silent skip."""
    known = table if isinstance(table, dict) and table else SECTIONS
    out: list[str] = []
    for name in sections:
        if name not in known:
            raise ValueError(f"unknown section of the memory: {name!r} (known: {', '.join(known)})")
        colls = known[name]
        out += [str(c) for c in (colls if isinstance(colls, (list, tuple)) else [colls])]
    return tuple(dict.fromkeys(out))


def _chunk_collections(sections, table=None) -> frozenset:
    """The collections of ``sections`` that the table knows: a section named in ``chunk_sections`` but absent from an own table
    is simply not there — the list of the filter may be wider than the layout."""
    known = table if isinstance(table, dict) and table else SECTIONS
    return frozenset(collections_for([s for s in sections or () if s in known], known))


def indexed(collections, index=None) -> tuple:
    """Those of ``collections`` the qmd index holds an active document of, in their order. A route names every section it may
    need, and an installation need not have them all; qmd answers a missing collection with plain text, which would read as a
    failure of the whole channel. An index that does not open or read leaves the list as it is: the search itself will say
    what is wrong."""
    colls = tuple(collections)
    p = _index_path(index)
    try:
        q = sqlite3.connect(f"file:{p}?mode=ro", uri=True, timeout=5)
    except sqlite3.Error:
        return colls
    try:
        held = {r[0] for r in q.execute("select distinct collection from documents where active=1")}
    except sqlite3.Error:
        return colls
    finally:
        q.close()
    return tuple(c for c in colls if c in held)


def _route(collections, sections, table=None) -> tuple:
    """The collections to search: by the sections of the route when given (the priority over ``collections``), else
    the given ones, else the default COLLECTIONS. An empty route or an empty list means «not given»."""
    if sections:
        return collections_for(sections, table)
    if isinstance(collections, str):
        return (collections,)
    return tuple(collections) if collections else tuple(COLLECTIONS)


def _qmd(cli: list, verb: str, args: list, what: str, timeout: int, cloud=None) -> list[dict]:
    """The JSON list ``qmd <verb> <args> --format json`` prints. Raises QmdUnavailable when qmd fails
    (a non-zero code, not JSON, not a list of hits): an error is not an empty result. ``cloud`` — the consent of the caller, here
    and in every function below: without it qmd does not get the key (limgraph.secrets.qmd_env); None — LIM_GRAPH_CLOUD."""
    cmd = list(cli) + [verb] + list(args) + ["--format", "json"]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=qmd_env(cloud=cloud))
    except (OSError, subprocess.SubprocessError) as e:
        raise QmdUnavailable(f"qmd {verb} failed ({what}): {e}") from e
    if p.returncode != 0:
        raise QmdUnavailable(f"qmd {verb} returned code {p.returncode} ({what}): {(p.stderr or p.stdout).strip()[:160]}")
    try:
        data = json.loads(p.stdout or "[]")
    except ValueError:
        # qmd exits 0 even for a missing collection and prints a plain-text message
        raise QmdUnavailable(f"qmd did not return JSON ({what}): {p.stdout.strip()[:160]}") from None
    if not isinstance(data, list) or any(not isinstance(h, dict) for h in data):
        raise QmdUnavailable(f"qmd did not return a list of hits ({what}): {p.stdout.strip()[:160]}")
    return data


def search(cli: list, expr: str, coll: str, n: int, cloud=None) -> list[dict]:
    """The hits of ``qmd search`` as qmd prints them. Raises QmdUnavailable when qmd fails."""
    return _qmd(cli, "search", [expr, "-c", coll, "-n", str(n)], coll, 30, cloud)


CHUNK_HEADER = re.compile(r"^@@ -\d+(?:,\d+)? @@[^\n]*(?:\n|$)")   # the hunk header qmd prints before a chunk: «@@ -8,4 @@ (7 before, 19 after)»


def chunk_of(hit: dict) -> str:
    """The content of the chunk ``qmd vsearch`` found: the field ``snippet`` without the hunk header qmd prints before
    it (``CHUNK_HEADER``); "" for a hit without a snippet."""
    return CHUNK_HEADER.sub("", str(hit.get("snippet") or "").lstrip(), count=1).strip()


_CHUNK_STATE: dict = {}   # (the path of the qmd config, its mtime_ns, its size) → (the chunked collections, the root of their manifest)
_CHUNK_ROOTS: dict = {}   # the same key → {collection: the root of the manifest that names it}
_FM_RX = re.compile(r"\A---\r?\n(.*?)\r?\n---\r?\n?", re.S)      # the frontmatter block of a piece of the chunked index
_H1_RX = re.compile(r"\A\s*#\s+(.*?)\s*(?:\r?\n|$)")              # the H1 line the generator puts under the frontmatter of every piece


def _config_key(cfg: Path) -> "tuple | None":
    """The key of the caches of the config: its path, mtime_ns and size; None when it does not stat."""
    try:
        st = cfg.stat()
    except OSError:
        return None
    return (str(cfg), st.st_mtime_ns, st.st_size)


def chunk_state(config_path=None) -> tuple[frozenset, str | None]:
    """(the collections whose qmd index is chunked, the root of their manifest) as the qmd config says it. A switched collection
    keeps the path of its pieces under one root (``limgraph.chunks.switch_config`` rewrites ``path: <root>/<name>``); the
    parent of such a path is the root of the manifest, and the manifest of the root says which collections are chunked
    (``chunks.chunked_collections``). A collection is chunked only when the manifest under ITS OWN path names it — never a
    manifest of another root, whatever other roots the config holds; a switched collection its own root does not name
    is not chunked and a warning is logged. An ordinary collection often lies in a directory of its own name too
    (``notes`` in ``…/notes``): it is a switched one only when a manifest stands beside it or its hook ``update:`` runs the
    generator, and there is no warning otherwise. The root returned is the one every chunked collection shares; when they live under
    more than one root it is None and a warning is logged — each collection's own root is ``collection_root``.
    The state is cached by (the path of the config, its mtime_ns, its size): the config is read once per change, every hit of a
    search costs one cached lookup. Without the module (``limgraph.chunks`` — the lazy import, as ``relevance`` and
    ``embed_proxy``), without the config or without a manifest — (frozenset(), None): the index is not chunked.
    ``config_path=None`` — the qmd config of ``core.default_paths``."""
    cfg = Path(config_path) if config_path is not None else _core().default_paths()["qmd_config"]
    key = _config_key(cfg)
    if key is None:
        return frozenset(), None
    if key in _CHUNK_STATE:
        return _CHUNK_STATE[key]
    result: tuple[frozenset, str | None] = (frozenset(), None)
    roots: dict = {}
    try:
        from . import chunks      # lazy: without the module of the chunks the index is not chunked
    except ImportError:
        _CHUNK_STATE[key], _CHUNK_ROOTS[key] = result, roots
        return result
    try:
        cfg_data = chunks.read_config(cfg)
        configured = cfg_data.get("collections") if isinstance(cfg_data, dict) else None
    except Exception:
        configured = None
    colls: set = set()
    manifests: dict = {}         # the root → the collections its manifest names, read once per root
    if isinstance(configured, dict):
        for name, spec in configured.items():
            if not isinstance(spec, dict):
                continue
            p = str(spec.get("path") or "").rstrip("/")
            if not p or p.rsplit("/", 1)[-1] != name:          # a switched path: <root>/<name>
                continue
            parent = p[: -len(name)].rstrip("/")
            if not parent:
                continue
            if parent not in manifests:
                try:
                    manifests[parent] = set(chunks.chunked_collections(parent))
                except Exception:
                    manifests[parent] = set()
            if name in manifests[parent]:
                colls.add(name)
                roots[name] = parent                              # the root under the collection's own path and no other
            elif (Path(parent) / chunks.MANIFEST).exists() or "chunks.py" in str(spec.get("update") or ""):   # else an ordinary directory
                LOG.warning("the qmd collection «%s» points to a directory of pieces %s, but the manifest of that root does not name it — "
                            "the index of this collection is taken as not chunked (another root is not substituted)", name, parent)
    distinct = sorted(set(roots.values()))
    root = distinct[0] if len(distinct) == 1 else None
    if len(distinct) > 1:
        LOG.warning("the chunked collections live under different roots of pieces (%s): there is no common root, docs.collection_root "
                    "gives the root of each collection", ", ".join(distinct))
    if colls:
        result = (frozenset(colls), root)
    _CHUNK_STATE[key], _CHUNK_ROOTS[key] = result, roots
    return result


def collection_root(collection: str, config_path=None) -> "str | None":
    """The root of the manifest under which ``collection`` is chunked — the parent of its switched path ``<root>/<name>``
    when the manifest there names it; None when the collection is not chunked (``chunk_state`` says which ones are). The
    per-collection truth where ``chunk_state`` carries one root for all of them: with collections under more than one root
    its second element is None and this function answers each one's own."""
    cfg = Path(config_path) if config_path is not None else _core().default_paths()["qmd_config"]
    key = _config_key(cfg)
    if key is None:
        return None
    if key not in _CHUNK_STATE:
        chunk_state(config_path)
    return _CHUNK_ROOTS.get(key, {}).get(collection)


_RX_DOUBLED = re.compile(r"(?:^|/)(?P<d>[^/]+)/(?P=d)(?=/|$)")   # a directory nested in a directory of the same name: archive/archive/…
_IN_INDEX: dict = {}      # (the index, the collection, the name) → (the mtime_ns and size of the index when asked, whether the index holds the document)


def _doubled(name: str) -> "str | None":
    """``name`` without the directory nested in a directory of the same name — ``archive/archive/daily/x.md`` →
    ``archive/daily/x.md``; None without such a directory. The outer directory is the original, the nested one is a copy a
    careless move or unpacking leaves in the source of the collection."""
    m = _RX_DOUBLED.search(name or "")
    if not m:
        return None
    return name[: m.start()] + name[m.start() + len(m.group("d")) + 1:]


def _index_path(index=None) -> Path:
    return Path(index) if index is not None else _core().default_paths()["qmd_index"]


def _in_index(index, coll: str, name: str) -> bool:
    """Does the qmd index hold the ACTIVE document ``<coll>/<name>`` — the document itself or, in a chunked index, its pieces
    (``<stem>.<NN>.md``, the range of the names of the generator)? Read-only; an index that does not open answers False.
    The answer is cached by the index and its mtime and size: a doubled directory is a property of the source, asked of a
    handful of names."""
    p = _index_path(index)
    key = (str(p), coll, name)
    try:
        st = p.stat()
    except OSError:
        return False
    stamp = (st.st_mtime_ns, st.st_size)
    known = _IN_INDEX.get(key)
    if known and known[0] == stamp:
        return known[1]
    stem = name[:-3] if name.endswith(".md") else name
    try:
        q = sqlite3.connect(f"file:{p}?mode=ro", uri=True, timeout=5)
        try:
            q.execute("pragma query_only=1")
            held = q.execute("select 1 from documents where collection=? and active=1 and (path=? or (path>=? and path<?)) limit 1",
                             (coll, name, stem + ".", stem + "/")).fetchone() is not None
        finally:
            q.close()
    except sqlite3.Error:
        held = False
    _IN_INDEX[key] = (stamp, held)
    return held


def _original(path: str, coll: str, index=None, config=None) -> str:
    """The path of the ORIGINAL document for a hit of the qmd index: when ``coll`` is chunked in the qmd config
    (``chunk_state``) and the name of the hit is a piece (``chunks.is_chunk_path``), the piece is mapped back to its
    original (``chunks.original_of``); then a document that lies in a directory nested in a directory of the same name
    (``_doubled``: the copy of the source) folds onto the one outside it when the index holds that one (``_in_index``);
    otherwise the path is what it was. The search of a chunked index answers with pieces and the caller must see the original:
    its path, its title, its head and its status; the doubled copy is not that original either and would take a second place.
    ``index`` and ``config`` — the qmd index and config the caller reads (None — the default ones of ``core.default_paths``)."""
    chunked, _root = chunk_state(config)
    out = path
    if coll in chunked:
        name = path.partition("/")[2]
        if name:
            from . import chunks
            if chunks.is_chunk_path(name):
                out = chunks.original_of(path)
    twin = _doubled(out.partition("/")[2])
    if twin and _in_index(index, coll, twin):
        return f"{coll}/{twin}"
    return out


def _chunk_head(text: str) -> tuple[str, str, dict]:
    """(the H1 line, the body without the frontmatter and without the H1 line, the keys of the frontmatter) of a piece of
    the chunked index, as ``limgraph.chunks.render`` writes it: the frontmatter block is the first ``---…---``
    of the file, the H1 is the line under it; the values of the keys are JSON strings of the generator — read as strings,
    anything unreadable stays the text it was. An empty file — ("", "", {})."""
    keys: dict = {}
    rest = text or ""
    m = _FM_RX.match(rest)
    if m:
        for line in m.group(1).splitlines():
            k, sep, v = line.partition(":")
            if not sep:
                continue
            k, v = k.strip(), v.strip()
            try:
                keys[k] = json.loads(v)
            except ValueError:
                keys[k] = v.strip("\"'")
        rest = rest[m.end():]
    h1 = ""
    m2 = _H1_RX.match(rest)
    if m2:
        h1 = m2.group(1).strip()
        rest = rest[m2.end():]
    return h1, rest.lstrip("\r\n").strip(), keys


def _chunk_rows(q: sqlite3.Connection, coll: str, path: str, textcol: str | None) -> list[tuple]:
    """The pieces of the original ``<coll>/<path>`` in the qmd index: the rows of the range ``path >= stem + '.'`` and
    ``path < stem + '/'`` (the layout of the names of the generator, ``<stem>.<NN>.md``), filtered by
    ``chunks.is_chunk_path`` and by ``original_of`` (so that a neighbour like ``<stem>.old.01.md`` is not taken for a
    piece of this original), sorted by the number of the piece: [(path of the piece, number, H1, body, frontmatter keys, file)].
    [] when the index holds the document itself (a collection not yet chunked)."""
    from . import chunks      # lazy: the caller reaches here only for a collection the manifest calls chunked
    if not textcol:
        return []
    stem = path[:-3] if path.endswith(".md") else path
    rows = q.execute("select path, hash from documents where collection=? and active=1 and path >= ? and path < ?",
                     (coll, stem + ".", stem + "/")).fetchall()
    out: list[tuple] = []
    for cpath, h in rows:
        if not chunks.is_chunk_path(cpath):
            continue
        full = f"{coll}/{cpath}"
        if chunks.original_of(full) != f"{coll}/{path}":
            continue
        num = chunks.chunk_number(full)
        if num is None:
            continue
        x = q.execute(f"select {textcol} from content where hash=?", (h,)).fetchone()
        content = x[0] if x and isinstance(x[0], str) else ""
        h1, body, keys = _chunk_head(content)
        out.append((cpath, num, h1, body, keys, content))
    out.sort(key=lambda t: t[1])
    return out


def _chunk_by_snippet(pieces: list[tuple], snippet: str):
    """The piece whose body holds the window ``snippet`` of the vector search — the first lines of at least 10 characters,
    each 120, then 60, then 30, then 10 characters long, as ``full_chunk`` looks the window up in the body of the document.
    The body is searched before the whole file (the frontmatter and the H1 line stand in every piece of the document alike);
    None when no piece holds the window."""
    if not snippet:
        return None
    lines = [x.strip() for x in snippet.splitlines() if len(x.strip()) >= 10][:3]
    for field in (3, 5):                                     # 3 — the body of the piece; 5 — its whole file (the frontmatter, the H1)
        for line in lines:
            for width in (120, 60, 30, 10):
                probe = line[:width]
                if len(probe) != width:
                    continue
                for piece in pieces:
                    if probe in piece[field]:
                        return piece
    return None


def vcandidates(cli: list, query: str, collections, k: int = VECTOR_K, *, index=None, config=None, cloud=None) -> dict:
    """{path: {"title": title of the hit, "score": the score as qmd prints it, "chunk": the content of the chunk
    (``chunk_of``; "" when qmd prints none)}} of ``qmd vsearch`` over the collections in one call, in native order,
    a path once (vsearch returns chunks: the best chunk of a file comes first, and its content is kept).
    ``k`` is the number of DOCUMENTS wanted; 0 or no collections — nothing is asked. Raises QmdUnavailable.
    A hit of a chunked collection is its ORIGINAL (``_original``): the pieces of one original collapse into one path — the best
    of them first, its snippet kept. When a collection of the route is chunked the call asks for ``k * VECTOR_PIECES`` hits:
    vsearch answers with pieces, several of one document, and ``k`` pieces would bring far fewer than ``k`` documents; the extra
    pieces cost the one call nothing and the result is cut to ``k`` originals again. A route without a chunked collection is
    asked for ``k``. ``index``, ``config`` — the qmd index and config of the caller (``_original``)."""
    colls = tuple(collections)
    if not colls or k <= 0:
        return {}
    chunked, _root = chunk_state(config)
    ask = k * VECTOR_PIECES if any(c in chunked for c in colls) else k
    args = [query]
    for coll in colls:
        args += ["-c", coll]
    args += ["-n", str(ask)]
    out: dict = {}
    for h in _qmd(cli, "vsearch", args, ", ".join(colls), VTIMEOUT, cloud):
        path = path_of(h)
        if path:
            path = _original(path, path.partition("/")[0], index, config)
        if path and path not in out:
            out[path] = {"title": str(h.get("title") or ""), "score": h.get("score"), "chunk": chunk_of(h)}
            if len(out) >= k:
                break
    return out


_RX_NAME: dict[str, re.Pattern] = {}


def _mentioned_in(query: str, name: str) -> bool:
    """Is the ``name`` in the question? Case-insensitive, from the start of a word: a longer name also with an ending behind it
    («Docker» is met in «dockers»), a short one (up to 4 letters) as a whole word only — the rule of the entity seeds
    of core.Service._seeds, so the facts and the documents see the same entities in the question."""
    rx = _RX_NAME.get(name)
    if rx is None:
        rx = _RX_NAME[name] = re.compile(r"(?<![\w-])" + re.escape(name) + (r"(?!\w)" if len(name) <= 4 else ""), re.I)
    return bool(rx.search(query))


def added_words(query: str, aliases=None, synonyms=None) -> tuple:
    """The words the expansion adds to the question, in order, once each, at most ADDED_MAX: the names of every
    entity whose name is met in the question (``aliases``: {entity: (names...)}; a string — one name) that are not
    met in it themselves, then the synonyms of every met word (``synonyms``: {word: (synonyms...)}; a string — one).
    A word already met in the question is never added."""
    out: list[str] = []
    seen: set[str] = set()

    def add(word) -> None:
        w = str(word).strip()
        if w and w.lower() not in seen and not _mentioned_in(query, w) and len(out) < ADDED_MAX:
            seen.add(w.lower())
            out.append(w)

    for names in (aliases or {}).values():
        names = [str(x).strip() for x in ([names] if isinstance(names, str) else names) if x and str(x).strip()]
        if any(_mentioned_in(query, x) for x in names):
            for x in names:
                add(x)
    for word, subs in (synonyms or {}).items():
        if _mentioned_in(query, str(word)):
            for x in ([subs] if isinstance(subs, str) else subs):
                add(x)
    return tuple(out)


def expand(query: str, aliases=None, synonyms=None) -> tuple[str, str]:
    """(expanded_query, bm25_expr). ``expanded_query`` — the question plus the added words (``added_words``): the text
    of the vector query and the second variant of the reranker. ``bm25_expr`` — the stemmed expression of
    ``candidates`` as it is today plus the added words through OR, stemmed by the same stemmer. Without additions —
    the question and the expression unchanged."""
    added = added_words(query, aliases, synonyms)
    toks = tokens(query)
    base = expression(toks) if toks else query
    if not added:
        return query, base
    return f"{query} {' '.join(added)}".strip(), f"{base} OR {' OR '.join(term(w) for w in added)}"


def candidates(cli: list, query: str, collections=None, sections=None, pool: int = POOL, *, expr=None, added=(), index=None,
               config=None, table=None, cloud=None) -> dict:
    """{path: title from the hit} in native order: the stemmed expression in every collection, then every stem alone in every
    collection of the route (qmd has no OR between terms), at most ``pool``. Without search words — the query as is.
    ``sections`` — the collections of the route of the question (``collections_for``; the priority over
    ``collections``, which keeps its meaning without sections). ``expr`` — a ready expression instead of the stemming
    of ``query`` (the BM25 expression of ``expand``); ``added`` — the added words of the expansion, each searched
    alone in every collection of the route, three hits each, as the stems are.
    A hit of a chunked collection is its ORIGINAL (``_original``): the pieces of one original collapse into one path; a document
    of a doubled directory folds onto the one outside it. ``index``, ``config`` — the qmd index and config of the caller
    (``_original``); ``table`` — the sections of the caller."""
    colls = _route(collections, sections, table)
    toks = tokens(query)
    hits: list[tuple[str, dict]] = []
    if expr is None:
        expr = expression(toks) if toks else query
    for coll in colls:
        hits += [(coll, h) for h in search(cli, expr, coll, pool, cloud)]
    if colls and toks:
        # every stem alone in every collection of the route, the first collection and the notes of the route ahead of the rest:
        # a single short word of the question often lives in a note even when the route starts elsewhere, or in a document of the
        # last section of a wide route — the common expression, all stems together, finds neither
        lead = [colls[0]]
        for c in _chunk_collections((NOTES_SECTION,), table):   # the notes of the route, wherever the caller named them
            if c in colls and c not in lead:
                lead.append(c)
        rest = [c for c in colls if c not in lead]
        for tok in toks[:6]:
            for coll in lead + rest:
                hits += [(coll, h) for h in search(cli, term(tok), coll, 3, cloud)]
    for word in list(added)[:ADDED_MAX]:
        for coll in colls:
            hits += [(coll, h) for h in search(cli, term(word), coll, 3, cloud)]
    docs: dict = {}
    for coll, h in hits:
        path = path_of(h)
        if path:
            path = _original(path, coll, index, config)
        if path and path not in docs:
            docs[path] = str(h.get("title") or "")
    return dict(list(docs.items())[:pool])


def chunk_starts(q: sqlite3.Connection, h: str) -> list[int]:
    """Where the chunks of the document ``h`` start in its body: ``pos`` of the table content_vectors by ``seq`` (qmd keeps one row
    per vector); [] when the index has no such table (a qmd before the vectors) or the document has no vectors."""
    if "pos" not in {c[1] for c in q.execute("pragma table_info(content_vectors)")}:
        return []
    return [int(r[0]) for r in q.execute("select pos from content_vectors where hash=? order by seq", (h,)) if r[0] is not None]


def full_chunk(body: str, starts: list[int], snippet: str) -> str | None:
    """The chunk of the index that holds ``snippet`` — the window the vector search printed (``chunk_of``): the cut of ``body`` from
    the position of content_vectors the window lies at to the next one (the last one — to the end of the body). The window is looked
    up by its first lines of at least 10 characters (a frontmatter «---» or a short heading is stepped over), each 120, then 60, then 30,
    then 10 characters long (qmd prints its ends with whitespace of its own; a shorter line gets its chance at the next width); None
    when the document has no positions, the window lies before the first one or is not in the body at all (the document changed
    after the hit) — the caller then gives the window itself. The window alone is too narrow for the reranker: it often lacks
    the very words that answer the question, while the chunk around it has them."""
    if not starts:
        return None
    at = -1
    for line in [x.strip() for x in snippet.splitlines() if len(x.strip()) >= 10][:3]:   # the first lines worth looking up: not «---», not a short heading
        for width in (120, 60, 30, 10):
            probe = line[:width]
            if len(probe) == width:
                at = body.find(probe)
                if at >= 0:
                    break
        if at >= 0:
            break
    if at < 0:
        return None
    i = max((k for k, p in enumerate(starts) if p <= at), default=None)
    if i is None:
        return None
    end = starts[i + 1] if i + 1 < len(starts) else len(body)
    return body[starts[i]:end] if end > starts[i] else None


def chunk_text(body: str, starts: list[int], snippet: str) -> str:
    """What the reranker reads in place of the window of the vector search: the whole chunk of the index holding it, a longer one
    cut at the end of a sentence up to CHUNK_CHARS (limgraph.textcut.cut, never a bare number of characters); the window itself
    when the index does not hold it."""
    whole = full_chunk(body, starts, snippet)
    if whole is None:
        return snippet
    return _to_chunk_chars(whole)


def _to_chunk_chars(whole: str) -> str:
    """A chunk longer than CHUNK_CHARS — cut at the end of a sentence (limgraph.textcut.cut), never at a bare number of
    characters."""
    if len(whole) > CHUNK_CHARS:
        from .textcut import cut
        whole = cut(whole, CHUNK_CHARS)
    return whole


def chunk_at(body: str, starts: list[int], i: int) -> str | None:
    """The chunk ``i`` of the document by the positions of content_vectors — from its start to the next one, the last one to
    the end of the body — cut as ``chunk_text`` cuts; None when there is no such chunk."""
    if i < 0 or i >= len(starts):
        return None
    end = starts[i + 1] if i + 1 < len(starts) else len(body)
    if end <= starts[i]:
        return None
    return _to_chunk_chars(body[starts[i]:end])


_RX_WHOLE: dict[str, re.Pattern] = {}


def stems_met(text: str, stems) -> int:
    """How many of the question's ``stems`` (core.query_tokens through core.word_stem, lowercase) stand in ``text``: a stem
    of 4+ characters as a substring (the rule of the final score of the recall: «backup» is met in «backups»), a shorter one as
    a whole word («gh» is met in «gh», not in «night»)."""
    low = (text or "").lower()
    n = 0
    for s in stems:
        if not s:
            continue
        if len(s) >= 4:
            n += s in low
        else:
            rx = _RX_WHOLE.get(s)
            if rx is None:
                rx = _RX_WHOLE[s] = re.compile(r"(?<![\w-])" + re.escape(s) + r"(?![\w-])")
            n += bool(rx.search(low))
    return int(n)


def best_chunk(body: str, starts: list[int], stems) -> tuple[int, int] | None:
    """(how many of the question's ``stems`` stand in the chunk, the number of the chunk) for the chunk of the document where
    the most of them stand — a tie: the first. None when the document has no positions or no chunk holds a stem."""
    best = None
    for i in range(len(starts)):
        piece = chunk_at(body, starts, i)
        n = stems_met(piece, stems) if piece else 0
        if n and (best is None or n > best[0]):
            best = (n, i)
    return best


def texts(docs: dict, index=None, chunks: dict | None = None, chunk_sections=None, stems=None, picked: dict | None = None,
          *, config=None, table=None) -> dict:
    """{path: title + the first DOC_CHARS characters of the body} from the qmd index (read-only).
    ``docs``: {path: title of the hit} — a document the index does not know keeps that title.
    ``chunks``: {path: the chunk of the vector search (``vcandidates``)} — a document longer than DOC_CHARS characters
    that has a chunk is given as title + the whole chunk of the index that holds the window (``full_chunk``; a chunk longer than
    CHUNK_CHARS — cut at the end of a sentence, ``chunk_text``), the window itself when the index does not hold it: the place the
    vector search found lies deeper than the window of the head. Only in the sections ``chunk_sections`` (``SECTIONS`` or
    ``table``; not given — the key ``chunk_sections`` of the filter configuration, relevance.load_config, so every caller that
    hands the chunks in honours one setting). A short document, a document without a chunk, a document of another section and a
    document the index does not know — the head as without ``chunks``.
    ``stems`` — the stems of the question (lowercase): a long document of a chunk section is read by the chunk where the most of
    them stand (``best_chunk``) when that chunk has more of them than the one already taken. A document found by words alone would
    otherwise be judged by its head, which seldom holds the answer, and a document whose vector hit fell into another chunk of it
    — by that other chunk. Without ``stems``, or when no chunk holds a stem, — by the head or the vector chunk.
    The chunked index: for a collection the manifest calls chunked (``chunk_state``) the index holds the pieces of the document,
    not the document, so the pieces are read by the range of their names (``_chunk_rows``); the head — the H1 and the body of the
    FIRST piece (the status of the document is read from it), and the text of the reranker — ``"<title> — <section>"`` and the
    body of the BEST piece without the frontmatter and without the H1 line: the piece of the vector hit (by the first lines of
    its window, ``_chunk_by_snippet``), else the piece where the most stems of the question stand, else the first piece. The
    rule holds for every chunked collection whatever ``chunk_sections`` says. ``picked`` — an optional dict that is filled with
    {path: {"chunk": "<collection>/<stem>.<NN>.md", "section": "<the trace of headings>"}} of the best piece of every chunked
    document (the ``lookup`` reports them next to the path of the original).
    The status of a document is read from the head (``relevance.doc_status``), so the caller passes the heads there and these
    texts to the reranker.
    Raises IndexUnavailable: without the texts neither the floor nor the status can be applied."""
    if (chunks or stems) and chunk_sections is None:
        from . import relevance      # lazy: the same floor as the recall and lim-docs
        chunk_sections = relevance.load_config()["chunk_sections"]
    chunk_colls = _chunk_collections(chunk_sections, table)
    chunked, _root = chunk_state(config)
    index = _index_path(index)
    try:
        q = sqlite3.connect(f"file:{index}?mode=ro", uri=True, timeout=5)
    except sqlite3.Error as e:
        raise IndexUnavailable(f"the qmd index does not open ({index}): {e}") from None
    try:
        q.execute("pragma query_only=1")
        cols = [c[1] for c in q.execute("pragma table_info(content)")]
        textcol = next((c for c in TEXT_COLS if c in cols), None)
        out: dict = {}
        for path, title in docs.items():
            coll, _, name = path.partition("/")
            if coll in chunked and name:
                pieces = _chunk_rows(q, coll, name, textcol)
                if pieces:
                    first = pieces[0]
                    head_title = first[2] or title or (name[:-3] if name.endswith(".md") else name)
                    out[path] = f"{head_title}\n{first[3]}".strip()          # the head: H1 + the body of the first piece
                    snippet = (chunks or {}).get(path)
                    piece = _chunk_by_snippet(pieces, snippet) if snippet else None
                    if stems:
                        # the piece of the vector hit is kept only while no other piece holds MORE stems of the question — the
                        # same rule as for a document without pieces below: the vector hit may name the head while the answer
                        # lies in another piece of the same document
                        best_n, best = (stems_met(piece[3], stems) if piece else 0), piece
                        for cand in pieces:
                            n = stems_met(cand[3], stems)
                            if n > best_n:
                                best_n, best = n, cand
                        piece = best or first
                    elif piece is None:
                        piece = first
                    section = piece[4].get("section") if isinstance(piece[4], dict) else ""
                    section = section if isinstance(section, str) else ""
                    header = f"{head_title} — {section}" if section else head_title
                    out[path] = f"{header}\n{piece[3]}".strip()               # the reranker: the title, the section and the body of the best piece
                    if picked is not None:
                        picked[path] = {"chunk": f"{coll}/{piece[0]}", "section": section}
                    continue
            r = q.execute("select title, hash from documents where collection=? and path=? and active=1", (coll, name)).fetchone() \
                or q.execute("select title, hash from documents where collection=? and path=?", (coll, name)).fetchone()
            if not r:
                out[path] = title or path
                continue
            body = ""
            if textcol:
                x = q.execute(f"select {textcol} from content where hash=?", (r[1],)).fetchone()
                body = x[0] if x and isinstance(x[0], str) else ""
            title = r[0] or title
            chunk = (chunks or {}).get(path) if coll in chunk_colls else None
            piece = None
            if coll in chunk_colls and len(body) > DOC_CHARS and (chunk or stems):
                starts = chunk_starts(q, r[1])
                if chunk:
                    piece = chunk_text(body, starts, chunk)       # the whole chunk of the index holding the window of the vector search
                if starts and stems:
                    have = stems_met(piece, stems) if piece else 0
                    pick = best_chunk(body, starts, stems)       # the chunk with more stems of the question than the one taken
                    if pick and pick[0] > have:
                        piece = chunk_at(body, starts, pick[1])
            out[path] = f"{title}\n{piece if piece is not None else body[:DOC_CHARS]}".strip()
        return out
    except sqlite3.Error as e:
        raise IndexUnavailable(f"the qmd index does not read: {e}") from None
    finally:
        q.close()


def _takes(f, name: str) -> bool:
    """Does the callable take the keyword ``name`` — by a parameter or by **kwargs? A callable without a signature
    is answered «yes»: the call itself will tell."""
    try:
        params = inspect.signature(f).parameters
    except (TypeError, ValueError):
        return True
    return name in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def _apply(flt, query: str, pools: dict, kind_of, text_of, caps: dict, variants: list | None = None, **kw) -> tuple[dict, bool]:
    """RelevanceFilter.apply with ``variants=[question, expanded question]`` when the revision of relevance.py takes
    them; without the parameter — or when it is refused with a TypeError about ``variants`` — as before, by the
    question alone. ``kw`` (``skip``, ``by_score``) go to ``apply`` when its revision takes them, else are left out —
    the caller then reads the result its old way. Returns (the result of apply, whether the variants were taken)."""
    extra = {k: v for k, v in kw.items() if _takes(flt.apply, k)}
    if variants and len(variants) > 1 and _takes(flt.apply, "variants"):
        try:
            return flt.apply(query, pools, kind_of, text_of, caps, variants=list(variants), **extra), True
        except TypeError as e:
            if "variants" not in str(e):
                raise
    return flt.apply(query, pools, kind_of, text_of, caps, **extra), False


def item(path: str, title: str, score) -> dict:
    """One document of the output of ``lookup`` — the shape of lim-docs."""
    return {"path": path, "collection": path.partition("/")[0], "title": title, "relevance": score}


def lookup(cli: list, query: str, collections=None, sections=None, n: int = 5, flt=None, aliases=None, synonyms=None,
           vectors: bool = True, k: int = VECTOR_K, pool: int = POOL, max_pool: int = MAX_POOL, index=None, *, config=None,
           table=None, cloud=None) -> dict:
    """The whole path over the route of the question: the pool = BM25 candidates (``candidates`` by the
    BM25 expression of ``expand``) ∪ vector candidates (``vcandidates`` by the expanded question; ``vectors`` off or
    ``k`` 0 — not asked), at most ``max_pool``, in native order, BM25 first → the texts of the pool (a long document by its best
    chunk, ``texts``, in the sections ``chunk_sections`` of the filter) → the reranker floor (``RelevanceFilter.apply``
    with the variants [question, expanded question] when they differ and the revision of relevance.py takes them) → the
    status of every document from its head (``relevance.doc_status``): a retired one leaves before the cut → the first ``n``
    survivors by the score of the reranker.
    ``synonyms`` not given — the key ``synonyms`` of the configuration of ``flt`` (relevance.json); ``table`` not given — its key
    ``sections``. ``sections`` — the route: a section without a collection in the index is skipped (``indexed``); an explicit list
    of ``collections`` is searched as it is, so that a misspelt name is an error and not an empty answer.
    A hit of a chunked collection is its ORIGINAL (``_original``): the path is always the path of the original, and the records
    of ``results`` and ``retired`` of a chunked document also carry the piece the reranker read and the trace of headings of
    that piece — ``chunk`` ("<collection>/<stem>.<NN>.md") and ``section`` (when known; ``texts`` fills them through ``picked``).
    Returns {status, floor, candidates, results: [{path, collection, title, relevance, status?, chunk?, section?}],
    retired: [...], warning, note, collections, bm25, expanded, variants (taken by the reranker), vector: {path: score},
    vector_error}.
    Raises QmdUnavailable when the word search fails: an error is not an empty result. A failed vector search over a word
    pool that answered does not raise: ``vector`` is empty, ``vector_error`` holds the note of the degradation (it is the
    ``warning`` of the output when the filter is on) and the results go out by the words alone (``vector_failure``)."""
    from . import relevance      # lazy: the same floor as the recall and lim-docs
    flt = flt if flt is not None else relevance.RelevanceFilter(cloud=cloud)
    table = table or getattr(flt, "sections", None)
    colls = _route(collections, sections, table)
    empty = {"status": None, "floor": None, "candidates": 0, "results": [], "retired": [], "warning": None, "note": None,
             "collections": list(colls), "bm25": None, "expanded": query, "variants": [], "vector": {}, "vector_error": None}
    gate = _core().not_a_question(query, getattr(flt, "own_words", ())) if getattr(flt, "gate", True) else None
    if gate:
        # the gate of the recall (core.not_a_question): a greeting, a thanks, a command, a question of the outer world, a
        # request for advice without a personal reference are not a question to the memory — the documents are not searched
        # either; the answer is empty and says so
        return {**empty, "note": f"not a question to the memory ({gate}): the document search was not started", "gate": gate}
    if sections:
        colls = indexed(colls, index)
        if not colls:
            return {**empty, "warning": f"the qmd index holds no collection of the route ({', '.join(empty['collections'])})"}
    if synonyms is None:
        own = getattr(flt, "cfg", None) or {}
        synonyms = own.get("synonyms") if isinstance(own.get("synonyms"), dict) else None
    expanded, bm25 = expand(query, aliases, synonyms)
    docs = candidates(cli, query, colls, pool=pool, expr=bm25, added=added_words(query, aliases, synonyms), index=index,
                      config=config, table=table, cloud=cloud)
    vec, vector_error = {}, None
    if vectors:
        try:
            vec = vcandidates(cli, expanded, colls, k, index=index, config=config, cloud=cloud)
        except (QmdUnavailable, OSError, subprocess.SubprocessError) as e:
            # not «unavailable»: the word pool has answered, only the vector pool is missing — a degradation, not a failure of
            # the channel. Documents without vectors (qmd update ran, qmd embed did not) make qmd answer code 1 to every
            # vsearch. Said aloud in the output.
            vector_error = vector_failure(e, index)
    for path, hit in vec.items():           # the vector channel adds what BM25 did not find, in its native order
        if path not in docs and len(docs) < max_pool:
            docs[path] = hit["title"]
    out = {"status": None, "floor": flt.floors.get("qmd"), "candidates": len(docs), "results": [], "retired": [],
           "warning": None, "note": None, "collections": list(colls), "bm25": bm25, "expanded": expanded, "variants": [],
           "vector": {p: vec[p]["score"] for p in docs if p in vec}, "vector_error": vector_error}
    try:
        bodies = texts(docs, index, config=config, table=table)       # the heads: the status of every document is read from them
        chunks = {p: h["chunk"] for p, h in vec.items() if p in docs and h.get("chunk")}
        stems = sorted({_core().word_stem(t).lower() for t in tokens(query)})   # the chunk of a long document by the stems of the question (texts)
        picked: dict = {}                                             # the piece and its section of every chunked document the reranker read (texts)
        scored = texts(docs, index, chunks=chunks, chunk_sections=flt.chunk_sections, stems=stems, picked=picked, config=config, table=table)   # what the reranker reads: a long document — by the chunk with the most stems of the question, in the sections chunk_sections; a document of a chunked collection — by its best piece
    except IndexUnavailable as e:
        out.update(status="unavailable", warning=f"filter unavailable ({e}) — output without the cut, in native order")
        out["results"] = [item(p, docs[p], None) for p in list(docs)[:n]]
        return out

    def piece_of(p: str) -> dict:
        """The piece the reranker read of a chunked document and the trace of its headings — empty for a collection not
        chunked."""
        info = picked.get(p)
        if not info:
            return {}
        extra = {"chunk": info.get("chunk")}
        if info.get("section"):
            extra["section"] = info["section"]
        return extra
    titles = {p: (t or bodies[p].partition("\n")[0]) for p, t in docs.items()}   # the title of the hit, else of the index
    variants = [query, expanded] if expanded != query else None
    # a retired record leaves before the cut (relevance.select: ``skip``) — it takes no place — and the top goes out by the score
    # of the reranker (``by_score``), as in the recall
    st_of = {p: relevance.doc_status(bodies.get(p), p, getattr(flt, "markers", None)) for p in docs}
    res, taken = _apply(flt, query, {"seeds": [], "results": list(docs)}, lambda _: "doc", scored.get,
                        {"seeds": 0, "results": n, "sessions": 0}, variants,
                        skip=lambda p: st_of.get(p) == relevance.STATUS_RETIRED, by_score=True)
    out.update(status=res["status"], warning=res["warning"], variants=list(variants) if taken else [])
    if res["status"] == relevance.STATUS_ON:                    # the floor that acted: the cloud set when the cloud answered, else the local one
        out["floor"] = (res.get("floors") or {}).get("qmd")
    out["note"] = res.get("note")                               # the note of a fallback of the reranker: as visible here as in the recall
    if res["status"] == "unavailable":                     # the native cut, nothing dropped, relevance None
        out["warning"] = "filter unavailable: " + res["warning"]
    elif vector_error:                                        # the output is filtered, by the words alone: the degradation is the warning here
        out["warning"] = vector_error
    if "skipped" in res:                                      # the retired left before the cut: reported apart, in the order of their scores
        kept, gone = res["results"], res["skipped"].get("results", [])
        statuses = {p: st_of[p] for p in kept if st_of.get(p)}
    else:                                                     # a relevance.py without ``skip``: the status is split after the cut
        kept, gone, statuses = relevance.split_status(res["results"], bodies.get, lambda p: p, getattr(flt, "markers", None))
    out["results"] = [dict(item(p, titles[p], res["relevance"].get(p)), **(piece_of(p)), **({"status": statuses[p]} if p in statuses else {})) for p in kept]
    out["retired"] = [dict(item(p, titles[p], res["relevance"].get(p)), **(piece_of(p))) for p in gone]
    return out


# ---------- the freshness of the index: documents without vectors, the refresh, the note of a degraded vector search ----------
def pending(q: sqlite3.Connection) -> int:
    """Active documents of the qmd index without a vector — ``qmd update`` hashes a changed file again, ``qmd embed`` makes its
    vectors later; between the two the document is in the index and outside the vector search, and while there is one such
    document ``qmd vsearch`` answers code 1 to every question («N documents need embeddings»). 0 when the index has no table of
    vectors (an older qmd) or does not read: the count is a hint, never a failure."""
    try:
        return int(q.execute("select count(*) from documents d where d.active=1 and not exists "
                             "(select 1 from content_vectors v where v.hash = d.hash)").fetchone()[0])
    except sqlite3.Error:
        return 0


def pending_docs(index=None) -> int:
    """``pending`` of the qmd index by path (None — the default one of core.default_paths); 0 when it does not open."""
    index = Path(index) if index is not None else _core().default_paths()["qmd_index"]
    try:
        q = sqlite3.connect(f"file:{index}?mode=ro", uri=True, timeout=5)
    except sqlite3.Error:
        return 0
    try:
        q.execute("pragma query_only=1")
        return pending(q)
    finally:
        q.close()


def vector_failure(error: BaseException, index=None) -> str:
    """The note of a failed vector search over a word pool that answered — the same text in the recall and in ``lookup``.
    Documents without vectors are not a broken channel: qmd says «N documents need embeddings» (the number is taken from its
    answer, else counted in the index) and the search goes on by the words; the note names the cause and the way out
    (``qmd embed`` after ``qmd update``). Any other failure is the same degradation with the text of the error."""
    text = str(error)
    m = PENDING_TIP.search(text)
    if m or re.search(r"need embeddings|qmd embed", text, re.I):
        return (f"vector search is off: {int(m.group(1)) if m else pending_docs(index)} documents without vectors "
                f"(qmd update must be followed by qmd embed) — word search only")
    return f"vector search failed: {text} — word search only"


def run_qmd(cli: list, verb: str, timeout: int = REFRESH_TIMEOUT, cloud=None) -> dict:
    """A maintenance step of qmd — ``update``, ``embed`` — as ``{code, output}``: the exit code (None when qmd did not run or
    did not finish in ``timeout`` seconds) and the tail of what it printed. The key of the embeddings goes to the child in its
    environment when the cloud is allowed (``qmd_env``), as to every qmd call; the output of qmd never carries it."""
    try:
        p = subprocess.run(list(cli) + [verb], capture_output=True, text=True, timeout=timeout, env=qmd_env(cloud=cloud))
    except (OSError, subprocess.SubprocessError) as e:
        return {"code": None, "output": f"qmd {verb} failed: {e}"}
    return {"code": p.returncode, "output": ((p.stderr or "") + (p.stdout or "")).strip()[-300:]}


def refresh(cli: list, index=None, timeout: int = REFRESH_TIMEOUT, cloud=None) -> dict:
    """``qmd update`` then at once ``qmd embed`` — the rule of the freshness of the index: update alone rehashes the changed
    files, and until embed makes their vectors the whole vector channel is off (``qmd vsearch`` answers code 1). Returns
    {pending_before, update, embed, pending_after}: the counts of documents without vectors (``pending_docs``) and the steps of
    ``run_qmd``; embed runs whatever update answered while qmd itself ran — the documents without vectors are there all the
    same. Nothing else is touched: the graph notices the new vectors by the fingerprint (core.Service._fingerprints).
    Before update the generator of the pieces of the chunked index runs (``limgraph.chunks.generate_all``): a switched
    collection is indexed from the pieces of its originals, so the changed originals must have their pieces written first; the
    manifest of the root says which collections they are and the generator changes nothing where nothing changed. A failure of
    the generator is a value of the result under ``chunks`` (``{"error": …}``), never an exception — the index still refreshes
    what it has; without the module ``limgraph.chunks`` the result has no ``chunks`` key."""
    before = pending_docs(index)
    chunks_result = None
    try:
        from . import chunks      # lazy: without the module of the chunks only qmd itself runs
    except ImportError:
        chunks = None
    if chunks is not None and hasattr(chunks, "generate_all"):
        try:
            chunks_result = chunks.generate_all()
        except Exception as e:      # the generator must not block the update of the index: its failure is said, not raised
            chunks_result = {"error": f"{type(e).__name__}: {e}"}
    update = run_qmd(cli, "update", timeout, cloud)
    embed = run_qmd(cli, "embed", timeout, cloud) if update["code"] is not None else None
    out = {"pending_before": before, "update": update, "embed": embed, "pending_after": pending_docs(index)}
    if chunks_result is not None:
        out["chunks"] = chunks_result
    return out
