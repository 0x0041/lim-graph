"""lim-graph — associative layer over the memory stores of a Hermes Agent assistant.

Source of truth stays where it is: facts in the holographic fact store (memory_store.db), documents in the qmd index,
transcripts in Hermes state.db. This module derives a graph from them (entities, mentions, vector neighbours, sessions)
plus a small table of explicit typed links written by the agent, and answers associative queries with personalised
PageRank. Everything except ``links`` is rebuildable; nothing here writes to the source stores.
Standard library only (numpy is used when importable).

The route of a question by its type is data: ``ROUTES`` — the type, its triggers and its sections in order — and
``UNCLEAR``; ``route_of`` reads it. ``Service._seeds`` searches the documents over the collections of the route (BM25 ∪ the
vector pool, limgraph.docs) with the expansion of the question (the other names of the entities met in it and the
synonyms), and ``Service.recall`` weighs a document by the weight of its section, diversifies the results by folder and gives
the documents of notes the floor ``qmd_short`` under a short question.

Two remote services are optional and are used only when the owner allowed them (the setting ``cloud``, off by default) and the environment holds their key: the embeddings of the questions and
of the facts, and the reranker (limgraph.relevance). They get the texts of the questions and of the memory fragments. A local
embedder and a local reranker are optional settings, unset by default. With none of them the recall works by words and says so.
"""
from __future__ import annotations

import hashlib
import http.client
import json
import logging
import math
import contextlib
import os
import re
import sqlite3
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

from . import VERSION
from . import embed_proxy
from . import relevance
from . import docs as doclib
from .secrets import api_key, cloud_allowed

LOG = logging.getLogger("lim-graph")

RELATIONS = ("used_for", "depends_on", "part_of", "alternative_to", "caused_by", "learned_from", "same_as", "related_to")
REL_LABEL = {
    "used_for": "used for", "depends_on": "depends on", "part_of": "part of",
    "alternative_to": "alternative to", "caused_by": "caused by", "learned_from": "learned from",
    "same_as": "same as", "related_to": "related", "ent": "entity", "knn": "similar in meaning", "mention": "mention",
}
ORIGIN_LABEL = {"said": "said by the owner", "confirmed": "confirmed by the owner", "inferred": "inferred by the assistant"}
KINDS = ("fact", "entity", "doc", "session")
SEEDS_SHOWN = 8      # direct hits in the output
RERANK_POOL = relevance.BATCH // 2   # candidates per list the reranker scores before the cut: the floor works on the pool, then the cut; the two lists are one request of the reranker (relevance.BATCH)
# The quotas of the pool of the seeds by the kind of the record. A fact found by one word weighs 0.80-0.73 and an entity 0.7, a
# document 0.60-0.45: by the plain cut of RERANK_POOL a crowd of short facts stands ahead of every document, and a correct
# document could sit far beyond the pool boundary, never seen by the reranker. So at most RERANK_FACT_QUOTA facts and entities
# enter while a document or a session waits, the documents and sessions take the other places, and RERANK_DOC_RESERVE documents
# more come from behind the pool. The request of the reranker stays one (RERANK_POOL + RERANK_DOC_RESERVE + RERANK_GRAPH_MIN =
# relevance.BATCH): the graph list, almost only facts by PageRank, gives the places away, but keeps RERANK_GRAPH_MIN.
# ``_quota_pool`` applies it. The quota and the reserve move together: raising the quota alone pushes documents out again.
RERANK_FACT_QUOTA = 12
RERANK_DOC_RESERVE = 14
RERANK_GRAPH_MIN = max(relevance.BATCH - RERANK_POOL - RERANK_DOC_RESERVE, 1)   # 6: the places the graph list keeps
FACTS_BY_WORDS = 8   # fact seeds by words: all stems together, then every stem alone (half as many hits per word)
FLOOR_LABEL = {"seeds": "seeds", "graph": "graph", "qmd": "documents", "qmd_short": "documents (short question)", "sessions": "sessions"}

SECTION_WEIGHTS = {      # the weight of the section of a document: the prior of the document in recall is multiplied by it
    "notes": 1.0, "tasks": 0.9, "journal": 0.8, "system": 0.8, "research": 0.7, "library": 0.6, "owner": 0.5,
    "sources": 0.4, "archive": 0.4,
}
FACT_SECTION = "facts"   # the section of the routes that is not a qmd collection: the facts store is searched as ever

# The embedders of the questions and of the facts. The cloud pair is OpenRouter, OpenAI-compatible ({model, input: [...]} →
# {data: [{embedding}]}), behind the key of ``api_key_env`` (limgraph.secrets.api_key: the environment, else the environment
# file of Hermes): Service.__init__ makes it the active pair when the cloud is allowed, the key is there and the settings did not name a pair
# themselves. A local pair is optional and unset by default: ``embedding_url`` + ``embedding_model`` — that pair alone, the
# cloud is not asked for embeddings; ``fallback_embedding_url`` + ``fallback_embedding_model`` — the pair that answers when the
# cloud does not, or when there is no key. The vectors of the facts live in the plugin's own table ``fact_vectors`` (graph.db), a
# set per model side by side, the active one is read; the facts store's ``fact_embeddings`` (holographic, one vector per fact)
# is read only: its rows of the local model stand for the local set until the plugin has its own.
CLOUD_EMBEDDING = {"url": "https://openrouter.ai/api/v1/embeddings", "model": "qwen/qwen3-embedding-8b", "dim": 4096}
CLOUD_EMBED_ATTEMPTS = 3                    # a 429 «too many concurrent requests» names its pause: the call waits and asks again
_CLOUD_EMBED_GATE = threading.BoundedSemaphore(3)   # the question vectors asked at once: with more the provider starts to answer 429


def _retry_after(error: "urllib.error.HTTPError") -> "float | None":
    """Seconds to wait before asking again after ``error``: the ``retry_after_seconds`` of a 429 or a 5xx of the cloud (1–5 s);
    None — the status is not a queue."""
    if error.code != 429 and not 500 <= error.code < 600:
        return None
    try:
        meta = (json.loads(error.read(65536)).get("error") or {}).get("metadata") or {}
        wait = float(meta.get("retry_after_seconds") or 2)
    except Exception:  # noqa: BLE001 — an unreadable body means the default pause
        wait = 2.0
    return min(max(wait, 1.0), 5.0)


EMBED_BATCH = 16        # texts per request when the vectors of the facts are made
LOCAL_TIMEOUT = 6       # seconds for a local embedder
CLOUD_TIMEOUT = 20      # seconds: the cloud is farther than the local server (6 s)
CLOUD_PAUSE = 60.0      # seconds the cloud is left alone after a failure: a dead cloud must not cost a timeout on every call

DEFAULTS = {
    # The consent: until it is true no key is read and no cloud service is called, by any path — whatever the environment holds.
    # A run outside Hermes says it by LIM_GRAPH_CLOUD=1; a value given here wins over the variable (limgraph.secrets.cloud_allowed).
    "cloud": False,
    "embedding_url": "", "embedding_model": "", "embedding_dim": 0,     # an explicit local pair: when set, the cloud is not asked for embeddings
    "fallback_embedding_url": "", "fallback_embedding_model": "", "fallback_embedding_dim": 0,   # a local pair behind the cloud
    "api_key_env": "OPENROUTER_API_KEY",            # the variable of the cloud key, read only with ``cloud`` on; absent or an empty name — no cloud embeddings
    "cloud_embedding_url": CLOUD_EMBEDDING["url"],
    "cloud_embedding_model": CLOUD_EMBEDDING["model"],
    "cloud_embedding_dim": CLOUD_EMBEDDING["dim"],
    "embed_provider_order": list(embed_proxy.PROVIDER_ORDER),   # the provider behind the router; an empty list — the choice of the router
    "embed_proxy": None,       # the loopback adapter of the embeddings for qmd: None — started when the cloud is allowed and the key is there; False — never
    "embed_proxy_port": embed_proxy.DEFAULT_PORT, "embed_proxy_concurrency": embed_proxy.MAX_INFLIGHT,
    # The cosine thresholds depend on the embedding model and on the language of the memory: these defaults are starting
    # points; calibrate on your own data (eval/calibrate_facts.py).
    "knn_top": 4, "knn_min_cos": 0.58,              # the edges of the graph
    # the paraphrase channel of the facts (Service._seeds): the best knn_para_top facts by cosine to the question from
    # knn_para_min_cos become candidates with the weight of a hit on one word. A lower floor or a larger top mostly adds
    # candidates to the questions the memory cannot answer; a higher floor starts to lose expected facts.
    "knn_para_top": 3, "knn_para_min_cos": 0.40,
    "doc_entities_top": 12, "session_entities_top": 12, "entity_doc_top": 12,
    "hub_degree": 40, "ppr_damping": 0.85, "ppr_iters": 30,
    "auto_rebuild": True, "rebuild_cooldown_sec": 300, "qmd_cli": "qmd",
    # the structure of the memory
    "sections": None,          # {section: [qmd collections]} — replaces limgraph.docs.SECTIONS; None — the key of relevance.json, else as is
    "routes": None,            # an override of ROUTES: [[type, [triggers], [sections], needs_entity?], …]; None — ROUTES
    "vector_k": 10,            # vector candidates of one qmd vsearch over the collections of the route; 0 — the vector channel is off
    "vector_routes": None,     # the types of the question with the vector channel on; None — every type
    "per_folder": 2,           # documents of one folder in the results, at most; 0 — off
    "section_weights": dict(SECTION_WEIGHTS),
    "synonyms": None,          # {term: synonym | [synonyms]} of the expanded question, over the key «synonyms» of relevance.json
    # Keys of version 0.1. ``doc_groups`` — [[collection, …], …]: when set and ``sections`` is not, the documents are searched in
    # these collections in this order whatever the route (the weights of the old format are accepted and no longer used).
    # ``note_collection`` — the collection the doctor and the ``note:<stem>`` expectations of the eval set look in.
    "doc_groups": None, "note_collection": "notes",
    # Store paths. An empty value means the default of default_paths() under HERMES_HOME; a value replaces it.
    "graph_db": "", "facts_db": "", "state_db": "", "qmd_index": "", "qmd_config": "",
}
PATH_KEYS = ("graph_db", "facts_db", "state_db", "qmd_index", "qmd_config")

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS links (
  link_id    INTEGER PRIMARY KEY AUTOINCREMENT,
  src        TEXT NOT NULL, dst TEXT NOT NULL, relation TEXT NOT NULL,
  note       TEXT NOT NULL DEFAULT '', origin TEXT NOT NULL DEFAULT 'inferred',
  created_at TEXT NOT NULL DEFAULT (datetime('now','localtime')),
  UNIQUE (src, dst, relation));
CREATE TABLE IF NOT EXISTS nodes (id TEXT PRIMARY KEY, kind TEXT NOT NULL, label TEXT NOT NULL, meta TEXT NOT NULL DEFAULT '{}');
CREATE TABLE IF NOT EXISTS edges (src TEXT NOT NULL, dst TEXT NOT NULL, rel TEXT NOT NULL, w REAL NOT NULL,
  PRIMARY KEY (src, dst, rel));
CREATE INDEX IF NOT EXISTS idx_edges_dst ON edges(dst);
"""

# The vectors of the facts of the plugin: a set per model, a row per fact with the model, the size and a hash of the text it was
# made from (a changed text is made again). The facts store's fact_embeddings is not touched: the store owns it and keeps one
# vector per fact there; here several sets stay side by side.
VECTORS_SCHEMA = """
CREATE TABLE IF NOT EXISTS fact_vectors (
  fact_id    INTEGER NOT NULL,
  model      TEXT NOT NULL,
  dim        INTEGER NOT NULL,
  text_hash  TEXT NOT NULL,
  vector     BLOB NOT NULL,
  created_at TEXT NOT NULL DEFAULT (datetime('now','localtime')),
  PRIMARY KEY (fact_id, model));
"""

# A Latin word of two letters is a search word too: the names of short commands («gh», «jq») are often the only link between a
# question and its note; a one-letter word is not.
_WORD = re.compile(r"[^\W\d_]{3,}|[A-Za-z][A-Za-z0-9_\-.]+")
# Stop words of the question — English. A stop word is not searched for.
_STOP = set("""hey the a an and or but if so of to in on for with is are was were am be been being it its this that these those
i you he she we they me him us them my your his her our their mine yours ours what which who whom whose how when where why do
does did done doing have has had having will would can could should shall may might must about into from by at as not no yes
than then there here now just only also too very much many some any all each both few more most other such same own out off
up down over under again once before after while until because during between through above below without within get got go
goes went gone let lets say said tell don doesn didn isn aren wasn weren won wouldn couldn shouldn hasn haven hadn ll ve re
please ok okay really still already yet ever never always""".split())


def default_paths() -> dict:
    home = Path(os.environ.get("HERMES_HOME") or Path.home() / ".hermes")
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    conf = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return {
        "hermes_home": home,
        "graph_db": home / "lim-graph" / "graph.db",
        "facts_db": home / "memory_store.db",
        "state_db": home / "state.db",
        "qmd_index": cache / "qmd" / "index.sqlite",
        "qmd_config": conf / "qmd" / "index.yml",
    }


def _ro(path) -> sqlite3.Connection | None:
    try:
        c = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5)
        c.execute("pragma query_only=1")
        return c
    except sqlite3.Error:
        return None


def query_tokens(text: str) -> list[str]:
    seen, out = set(), []
    for t in _WORD.findall(text):
        t = t.strip(".-")
        low = t.lower()
        if low in _STOP or len(t) < 2 or low in seen:
            continue
        seen.add(low)
        out.append(t)
    return out[:12]


# ---------- the light English stemming ----------
# (suffix, the shortest stem it may leave): the first that fits is dropped. Deliberately crude: it only has to bring the
# common forms of one word to one start, not to be linguistically right. Words of another script are searched as they are.
_SUFFIXES = (("ations", 5), ("ation", 5), ("ions", 5), ("ion", 5), ("ings", 3), ("ing", 3), ("ies", 3), ("ied", 3),
             ("ed", 3), ("ly", 4), ("es", 4), ("s", 3), ("e", 4), ("y", 4))
_PLAIN = re.compile(r"[A-Za-z]+\Z")
_VOWEL = re.compile(r"[aeiouy]", re.I)


def word_stem(word: str) -> str:
    """The common start of the forms of an English word: configured, configures, configuration → configur; batteries, battery →
    batter; planning → plan. A word of up to three letters, a name with digits, dots or hyphens and a word that is not Latin
    stay whole."""
    if len(word) < 4 or not _PLAIN.match(word):
        return word
    low = word.lower()
    for suffix, shortest in _SUFFIXES:
        if not low.endswith(suffix) or len(low) - len(suffix) < shortest:
            continue
        if suffix == "s" and low.endswith(("ss", "us", "is")):
            continue
        stem = word[:-len(suffix)]
        if suffix in ("ing", "ings", "ed"):
            if not _VOWEL.search(stem):
                continue                               # «string», «spring»: the suffix is the word itself
            if len(stem) > 3 and stem[-1].lower() == stem[-2].lower() and stem[-1].lower() not in "lsz":
                stem = stem[:-1]                       # planning → plann → plan
        return stem
    return word


def _quoted(t: str) -> str:
    return '"' + t.replace('"', '""') + '"'


def _fts_forms(t: str) -> tuple[str, ...]:
    """The search terms of a word for FTS5. A Latin word of five and more letters is a prefix (configured → configur*); a
    word on -y / -ies has two (memory → memory*, memori*), because no safe common prefix covers both spellings; a word of four
    letters, or one whose stem is that short, is matched exactly in both forms (logs → "logs", "log"); everything else — a
    short word, a name with digits or dots, a word of another script — exactly."""
    if len(t) < 4 or not _PLAIN.match(t):
        return (_quoted(t),)
    stem, low = word_stem(t), t.lower()
    if len(t) == 4 or len(stem) < 4:
        return (_quoted(t),) if stem == t else (_quoted(t), _quoted(stem))
    if stem != t and low.endswith("y") and not low.endswith("ly"):
        return (stem + "y*", stem + "i*")
    if low.endswith(("ies", "ied")):
        return (stem + "i*", stem + "y*")
    return (stem + "*",)


def _fts_term(t: str) -> str:
    """One search term with the light stemming: configured → configur*. One form: this is the term for qmd, which takes OR as
    an ordinary word and stems on its own side; the FTS5 tables of the stores get every form
    through ``_fts_any``."""
    return _fts_forms(t)[0]


def _fts_any(t: str) -> str:
    """A term for the FTS5 tables of the stores (facts, sessions): every form of the word through OR — memory →
    (memory* OR memori*); a word with one form — as ``_fts_term``."""
    forms = _fts_forms(t)
    return "(" + " OR ".join(forms) + ")" if len(forms) > 1 else forms[0]


def _fts_and(tokens: list[str]) -> str:
    return " AND ".join(_fts_term(t) for t in tokens[:5])


def _fts_or(tokens: list[str]) -> str:
    return " OR ".join(_fts_term(t) for t in tokens)


def _fts_expr(tokens: list[str]) -> str:
    """The qmd expression (limgraph.docs.expression): one form per word — qmd takes no OR."""
    return _fts_and(tokens) if len(tokens) >= 2 else _fts_or(tokens)


def _fts5_expr(tokens: list[str]) -> str:
    """The same for the FTS5 tables: a word by every one of its forms."""
    return (" AND ".join(_fts_any(t) for t in tokens[:5])) if len(tokens) >= 2 else " OR ".join(_fts_any(t) for t in tokens)


def _fts_hits(c: sqlite3.Connection, table: str, tokens: list[str], limit: int, where: str = "", join: str = "") -> list:
    """All stems must match; any stem only for a one-word query or when the strict query finds nothing
    and the query is at most two words (a longer query would otherwise match on generic words)."""
    fallback = [" OR ".join(_fts_any(t) for t in tokens)] if len(tokens) <= 2 else []
    for expr in ([_fts5_expr(tokens)] if tokens else []) + fallback:
        try:
            rows = c.execute(f"select {where or table + '.rowid'} from {table} {join} where {table} match ? "
                             f"order by bm25({table}) limit {limit}", (expr,)).fetchall()
        except sqlite3.OperationalError:
            continue
        if rows or not fallback or expr == fallback[-1]:
            return rows
    return []


# ---------- the route of the question by its type ----------
# The table is data, not code: a type, its triggers (any one met makes the type a candidate), its sections in order and
# whether the type asks besides for an entity of the facts store met in the question. The types are checked in this order;
# the first candidate wins, nothing met or MAX_ROUTE_TYPES and more met — UNCLEAR. The triggers are English starting points;
# the setting ``routes`` replaces the table.
ROUTES = (
    ("time", ("when", "what day", "what date", "which day", "since when", "date", "how long ago", "how long"),
     ("notes", "journal", "tasks", "system", FACT_SECTION), False),
    ("decision", ("decide", "decision", "agree", "what did I say", "settle on", "postpone", "put off", "come back to", "what to do with"),
     ("notes", "tasks", FACT_SECTION, "journal"), False),
    ("preference", ("prefer", "preference", "favourite", "favorite", "I like", "I love", "I hate", "annoy", "important", "what to look for"),
     ("notes", FACT_SECTION, "library"), False),
    ("documentation", ("source file", "material", "raw", "manual", "documentation", "docs", "what does say"),
     ("sources", "research", "system"), False),
    ("research", ("research", "report", "overview", "plan", "find out", "found out", "compare", "blueprint"),
     ("research", "notes", "tasks", "journal"), False),
    ("how it works", ("how does work", "how is built", "how is organised", "how is organized", "where is written", "where is described",
                      "specification", "README", "stack", "architecture"),
     ("system", "notes", "research", "tasks"), False),
    ("environment", ("where does live", "where is installed", "how is started", "how to install", "how do install", "how to enable",
                     "how do enable", "which version", "what version", "do you have", "your"),
     ("system", "notes", "tasks", "journal", FACT_SECTION), False),
    ("fact", ("what", "which", "who", "why", "can I", "what do you know about"),
     (FACT_SECTION, "notes", "library", "owner"), True),
)
# sources, library and archive are not searched by the unclear route. It is wide on purpose: a question no trigger is met in
# still has to reach the tasks, the system documents and the research, and a narrow route loses such records without a word.
# The notes stand in almost every route right behind its main section: a short note often holds the outcome of a long
# document, and the single stems are searched in the first collection and in the notes first (limgraph.docs.candidates).
# ``owner`` — the owner's own notes — is the last section of the routes that may need it.
UNCLEAR = ("unclear", ("notes", FACT_SECTION, "system", "tasks", "journal", "research", "owner"))
MAX_ROUTE_TYPES = 3

_RX_TOKEN = re.compile(r"\w+(?:-\w+)*")     # a word; a hyphen keeps its compound whole: «when-issued» is not «when»


def _words(text: str) -> list[str]:
    """The words of the question, lowercase."""
    return _RX_TOKEN.findall(text.lower())


def _word_match(token: str, trigger: str) -> bool:
    """Is the token a form of the trigger word? The same word, or a word with the same stem (``word_stem``): «decided» is met
    by «decide», «plans» by «plan»; «planet» is not, and a hyphen compound is another word."""
    trig = trigger.lower()
    return token == trig or ("-" not in token and word_stem(token) == word_stem(trig))


def _phrase_match(tokens: list[str], phrase: str) -> bool:
    """The words of the trigger stand in the question in this order, not necessarily side by side:
    «how does work» is met in «how does the backup work»."""
    i = 0
    for w in phrase.lower().split():
        while i < len(tokens) and not _word_match(tokens[i], w):
            i += 1
        if i >= len(tokens):
            return False
        i += 1
    return True


# The gate of the recall: a text that is not a question to the memory at all does not start the search — no qmd, no cloud, no
# reranker — and the answer is empty with a note. Five rules: a greeting whole, a thanks / a farewell / an acknowledgement whole,
# a command whole, a question of a closed list of topics of the outer world without a personal reference, a request for advice
# without one. The rules are narrow on purpose: a gate that closes one right question costs more than a floor that has to drop
# one false hit. What is not a rule: «no I/you/our in the text» — many right questions have no personal pronoun; a personal
# question differs from an outer one by its topic alone, so the outer ones are caught by the list of the topics. The English
# lexicons are starting points; ``own_words`` of relevance.json names the words of your own
# installation (projects, machines, people), ``gate`` turns the rule off.
GREET = frozenset("""hello hi hey hiya howdy yo greetings good morning afternoon evening day there again everyone all team friend
assistant how are you doing is it going things today and""".split())
GREET_HEAD = frozenset("hello hi hey hiya howdy yo greetings morning afternoon evening".split())
_GREET_PHRASE = re.compile(r"(?:good day|how are (?:you|things)(?: doing)?(?: today)?|how is it going|how s it going|what s (?:up|new))\Z")
THANKS = frozenset("""thanks thank you thx ty cheers bye goodbye see later take care good night ok okay fine got it understood great
perfect nice well done excellent awesome cool noted agreed that and for your help the answer all so much very a lot
everything""".split())
THANKS_HEAD = frozenset("""thanks thank thx ty cheers bye goodbye later care night ok okay fine got understood great perfect nice
excellent awesome cool noted agreed""".split())
COMMAND = frozenset("""stop enough cancel cancelled abort quiet silence hush halt continue proceed go on ahead next pause wait hold
resume start begin skip reset clear new topic exit quit finish done that s is it ok okay yes no yep yeah nope sure please now""".split())
_GATE_TOKEN = re.compile(r"[a-z0-9]+")                     # the words of the gate: letters and digits, a hyphen splits
_GATE_DEIXIS = re.compile(r"\b(?:i|me|my|mine|myself|we|us|our|ours|you|your|yours|remember\w*|remind\w*|memory|memories|assistant)\b",
                          re.I)   # a personal reference: the owner, the assistant, the memory
_GATE_SYSTEM = re.compile(r"\b(?:config|configuration|setting|key|index|rerank|reranker|floor|threshold|measurement|plugin|gate|vault|draft|"
                          r"check|mode|timer|model|embedding|vector|graph|note|diary|journal|task|board|obsidian|hermes|telegram|qmd|docker|"
                          r"container|mcp|code|repo|repository|server|stack|layer|backup|snapshot|disk|agent|subagent|session|log|script|"
                          r"skill|github|git|branch|commit|prompt|secret|token|password|permission|storage|folder|directory|file|"
                          r"path|macos|linux|database|project|plan|decision|research|report)(?:s|es|ing|ed)?\b",
                          re.I)   # the words of an assistant's own system: a question with them is ours even without a pronoun
# the closed list of the topics of the outer world. A bare «who is X» or «where is X» is not in it: X may be a person or a
# place the memory knows.
_GATE_WORLD = re.compile(r"\b(?:weather|forecast|president|prime minister|capital (?:city )?of|recipe|soup|salad|"
                         r"exchange rate|dollar|euro|elections?|championship|football|(?:latest|today'?s|world) news|"
                         r"population|kilomet(?:er|re)s?|how (?:far|tall|deep|high|heavy) is|what (?:day|date) is (?:it|today)|"
                         r"what time is it|current time|speed of (?:light|sound)|molecule|chemical formula|theorem|equation|"
                         r"translate|translation of)\b", re.I)
_GATE_ADVICE = re.compile(r"\b(?:what(?:'?s| is| are)(?: the| a| an)? (?:best|good)|(?:recommend|suggest) (?:a|an|some)|"
                          r"worth (?:buying|getting)|what to (?:choose|pick|buy)|which (?:one )?to (?:choose|pick|buy))\b", re.I)   # a request for advice


def not_a_question(query: str, own_words=()) -> str | None:
    """Why ``query`` is not a question to the memory — «greeting», «thanks», «command», «outside world» or «advice request» —
    or None when it is a question. The first three: every word of the text is a greeting, a thanks or a command (a thanks — at
    most six words, a command — at most three, both without a question mark). The last two: a topic of the outer world, a pattern
    of advice — and no personal reference (``_GATE_DEIXIS``: I, we, you, my, our, the memory), no word of an assistant's own
    system (``_GATE_SYSTEM``) and none of ``own_words`` (the names of the installation, whole words, case-insensitive). The
    recall and the document search (limgraph.docs.lookup) start with it: nothing is asked for such a text."""
    text = query or ""
    words = _GATE_TOKEN.findall(text.lower())
    if words and ((all(w in GREET for w in words) and any(w in GREET_HEAD for w in words)) or _GREET_PHRASE.match(" ".join(words))):
        return "greeting"
    if words and len(words) <= 6 and "?" not in text and all(w in THANKS for w in words) and any(w in THANKS_HEAD for w in words):
        return "thanks"
    if words and len(words) <= 3 and "?" not in text and all(w in COMMAND for w in words):
        return "command"
    if _GATE_DEIXIS.search(text) or _GATE_SYSTEM.search(text):
        return None
    if any(str(w).strip() and re.search(r"(?<!\w)" + re.escape(str(w).strip()) + r"(?!\w)", text, re.I) for w in own_words or ()):
        return None
    if _GATE_WORLD.search(text):
        return "outside world"
    if _GATE_ADVICE.search(text):
        return "advice request"
    return None


def _entity_names(c: sqlite3.Connection) -> dict:
    """{entity_id: [name, aliases…]} of the facts store — the same names the entity seeds of ``Service._seeds`` go by."""
    names = {eid: [name] for eid, name in c.execute("select entity_id, name from entities")}
    for eid, alias in c.execute("select entity_id, alias from entity_aliases"):
        names.setdefault(eid, []).append(alias)
    return names


def _entity_met(question: str, aliases) -> bool:
    """Is a name of an entity met in the question? By the rule of limgraph.docs._mentioned_in — the rule of the entity
    seeds, so the facts, the documents and the route see the same entities in the question."""
    for names in (aliases or {}).values():
        for name in ([names] if isinstance(names, str) else names):
            name = str(name).strip()
            if name and doclib._mentioned_in(question, name):
                return True
    return False


def _routes(routes=None) -> tuple:
    """The table of routes in one shape: (type, triggers, sections, needs_entity). ``routes`` — an override from the
    settings, a list of [type, triggers, sections, needs_entity?]; None — ROUTES."""
    out = []
    for r in (ROUTES if routes is None else routes):
        out.append((str(r[0]), tuple(str(x) for x in r[1]), tuple(str(x) for x in r[2]), bool(r[3]) if len(r) > 3 else False))
    return tuple(out)


def _route_of(question: str, aliases, routes=None) -> tuple:
    """The route of the question over a ready list of entities (``aliases``: {entity: (names…)}, {} when the store is
    not at hand) — the rules are those of ``route_of``. ``Service._seeds`` calls this one: it has read the entities
    of the store already."""
    table = _routes(routes)
    tokens = _words(question)
    entity = _entity_met(question, aliases) if any(r[3] for r in table) else False
    met = [(rtype, sections) for rtype, triggers, sections, needs_entity in table
           if (not needs_entity or entity) and any(_phrase_match(tokens, t) for t in triggers)]
    if not met or len(met) >= MAX_ROUTE_TYPES:
        return UNCLEAR
    return met[0][0], met[0][1]


def route_of(question: str, aliases=None, routes=None) -> tuple:
    """(type, sections in order) of the question by the table ``ROUTES`` (``routes`` overrides it).

    Every type whose trigger is met in the question is a candidate, in the order of the table: a trigger is a word or a
    phrase; a word is met by its stem; the words of a phrase stand in the question in this order, not necessarily side by
    side; a hyphen compound is another word. The type «fact» asks besides for an entity of the facts store met in the
    question (``aliases``: {entity: (names…)}; None — the entities of the facts store, read-only). The first candidate wins;
    nothing met or three and more met — ``UNCLEAR``: the question is unclear and sources are not searched for it."""
    if aliases is None and any(r[3] for r in (ROUTES if routes is None else routes)):
        f = _ro(default_paths()["facts_db"])
        try:
            aliases = _entity_names(f) if f else {}
        finally:
            if f:
                f.close()
    return _route_of(question, aliases or {}, routes)


def _synonyms(setting, rel) -> dict:
    """{term: [synonyms]} of the expansion: the built-ins (``relevance.DEFAULT_SYNONYMS``), the key ``synonyms`` of
    relevance.json (``rel.synonyms``: the same merged dictionary limgraph.docs.lookup reads) and a term of the plugin setting
    ``synonyms`` ({term: synonym | [synonyms]}) — every source replaces the same term of the one before it, an empty list
    removes the term. The expansion reaches the facts, the documents and the sessions alike."""
    out = {k: list(v) for k, v in relevance.DEFAULT_SYNONYMS.items()}
    for source in (getattr(rel, "synonyms", None), setting):
        if isinstance(source, dict):
            for k, v in source.items():
                if isinstance(k, str) and k.strip() and (isinstance(v, str) or (
                        isinstance(v, (list, tuple)) and all(isinstance(x, str) for x in v))):
                    out[k] = [v] if isinstance(v, str) else list(v)
    return out


def _vector_on(setting, rtype: str) -> bool:
    """Is the vector channel on for the type of the question? None or an empty list — for every type; a type or a list
    of types — for them."""
    if not setting:
        return True
    return rtype in ((setting,) if isinstance(setting, str) else tuple(setting))


def _vec(blob):
    n = len(blob) // 4
    try:
        import numpy as np  # optional
        return np.frombuffer(blob[: n * 4], dtype="<f4").astype("float32")
    except Exception:  # noqa: BLE001
        return list(struct.unpack(f"<{n}f", blob[: n * 4]))


def _cos(a, b) -> float:
    if hasattr(a, "__array__") and hasattr(b, "__array__"):
        return float((a * b).sum()) / (float((a * a).sum()) ** 0.5 * float((b * b).sum()) ** 0.5 + 1e-9)
    return sum(x * y for x, y in zip(a, b)) / ((sum(x * x for x in a) ** 0.5) * (sum(x * x for x in b) ** 0.5) + 1e-9)


def _blob(vector: list) -> bytes:
    """A vector as the stores keep it: float32, little-endian."""
    return struct.pack(f"<{len(vector)}f", *vector)


class QuestionVectors(dict):
    """The vectors of the questions of one process: (model, text) → vector, made once (Service._embed). ``locked(key)``
    holds the threads asking one and the same text at one moment: they make one vector, not two — two answers of the cloud
    to one question differ a little, and a second vector would give the same question another pool in one run."""

    def __init__(self) -> None:
        super().__init__()
        self._guard = threading.Lock()
        self._locks: dict = {}

    @contextlib.contextmanager
    def locked(self, key):
        with self._guard:
            lock = self._locks.get(key)
            if lock is None:
                lock = self._locks[key] = threading.Lock()
        with lock:
            yield


def _quota_pool(order: list, kind_of, places: int = RERANK_POOL, fact_quota: int = RERANK_FACT_QUOTA,
                doc_reserve: int = RERANK_DOC_RESERVE) -> list:
    """The candidates of the seeds the reranker scores — ``order`` in its native order (by the weight of the seed) under the
    quotas by the kind of the record (RERANK_FACT_QUOTA, RERANK_DOC_RESERVE; the reason is said there). Facts and entities take
    at most ``fact_quota`` places while a document or a session is waiting; the documents and sessions, in their order, take
    the other places of ``places``; then ``doc_reserve`` documents more come from behind the pool; when the documents are few,
    the facts beyond the quota fill the free places — the pool is never smaller than the plain cut, and the native order is
    kept (the floor of the reranker works on it)."""
    facts, overflow, others = [], [], []
    for n in order:
        if kind_of(n) in ("fact", "entity"):
            (facts if len(facts) < fact_quota else overflow).append(n)
        else:
            others.append(n)
    room = max(places - len(facts), 0)
    taken = facts + others[:room]
    taken += overflow[:max(places - len(taken), 0)]
    taken += [n for n in others[room:] if kind_of(n) == "doc"][:doc_reserve]
    keep = set(taken)
    return [n for n in order if n in keep]


def _graph_places(seed_pool: int, places: int = RERANK_POOL, batch: int = relevance.BATCH) -> int:
    """The places of the graph list for ``seed_pool`` candidates of the seeds: what is left of the request of the reranker
    (``batch``), at most ``places`` and never less than RERANK_GRAPH_MIN — one request of the reranker as before, whatever
    the documents took (RERANK_POOL + RERANK_DOC_RESERVE + RERANK_GRAPH_MIN = batch)."""
    return max(min(RERANK_GRAPH_MIN, places), min(places, batch - seed_pool))


def _text_hash(text: str) -> str:
    """What a vector was made from — the hash of the facts store (holographic embeddings.text_hash): a changed text is another hash."""
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()[:32]


def _model_name(space: str) -> str:
    """The model of a row of the facts store's fact_embeddings: holographic writes «<url>/<model>» there (and «@<dim>» of a
    shortened vector) — the name alone is left."""
    return str(space or "").rsplit("/", 1)[-1].split("@", 1)[0]


def _one_size(vectors: dict[int, list]) -> dict[int, list]:
    """The vectors of the size most of the set has: a set is compared within one size only."""
    by_size: dict[int, list] = {}
    for fid, v in vectors.items():
        by_size.setdefault(len(v), []).append(fid)
    if len(by_size) <= 1:
        return vectors
    size = max(by_size, key=lambda n: len(by_size[n]))
    return {fid: vectors[fid] for fid in by_size[size]}


def env_settings() -> dict:
    """The settings of a hand run (the CLI, the doctor): the plugin settings of Hermes reach the plugin alone, so a command takes
    the JSON object named by the environment variable LIM_GRAPH_SETTINGS — the same keys as ``DEFAULTS``; {} without it.
    OSError or ValueError when the file cannot be read or is not an object."""
    path = os.environ.get("LIM_GRAPH_SETTINGS", "").strip()
    if not path:
        return {}
    data = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("not a JSON object")
    return data


def _is_off(value) -> bool:
    """A switch of the settings that says «no», as a bool or as the text a command line leaves."""
    return value is False or str(value).strip().lower() in ("false", "off", "no", "0")


class Service:
    """One in-memory graph per process. ``_lock`` guards the swap of graph state and link writes."""

    def __init__(self, settings: dict | None = None, paths: dict | None = None, init_db: bool = True):
        given = {k: v for k, v in (settings or {}).items() if v is not None}
        self.s = dict(DEFAULTS)
        self.s.update(given)
        # the active pair of the embeddings: the pair the settings name (a decision to stay on it), else the cloud when it is
        # allowed and its key is there, else the fallback pair — which may be unset: then the facts are searched by words alone
        self.s["cloud"] = cloud_allowed(given.get("cloud"))      # not given — the variable LIM_GRAPH_CLOUD; one answer for the life of the Service
        if not str(self.s["embedding_url"]).strip():
            source = "cloud_embedding_" if api_key(str(self.s["api_key_env"]), self.s["cloud"]).strip() else "fallback_embedding_"
            for part in ("url", "model", "dim"):
                self.s["embedding_" + part] = self.s[source + part]
        weights = self.s.get("section_weights")
        self.s["section_weights"] = {**SECTION_WEIGHTS, **(weights if isinstance(weights, dict) else {})}   # a part of the table: the rest stays
        self.p = dict(paths) if paths else default_paths()
        for key in PATH_KEYS:                              # a configured path replaces the default of default_paths()
            if self.s.get(key):
                self.p[key] = Path(str(self.s[key])).expanduser()
        self.p["graph_db"].parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._adj: dict[str, list[tuple[str, str, float]]] = {}
        self._nodes: dict[str, dict] = {}
        self._links: list[dict] = []
        self._meta: dict = {}
        self._rebuilding = False
        self._rel: relevance.RelevanceFilter | None = None
        self._last_embed: tuple[str, int] | None = None     # (model, dim) of the last vector made: the set the facts are read from
        self._qvec = QuestionVectors()    # the vectors of the questions of this process: (model, text) → vector, made once
        self._embed_switched: str | None = None             # the model that answered for the active pair (the cloud failed): said in the notes
        self._cloud_pause_until = 0.0
        if init_db:                                        # False — a reader (a calibration): the schema is not made, nothing is written
            c = sqlite3.connect(self.p["graph_db"], timeout=10)
            c.executescript(SCHEMA)
            c.commit()
            c.close()
        self._load()

    # ---------- persistence ----------
    def _load(self) -> None:
        c = sqlite3.connect(self.p["graph_db"], timeout=10)
        c.row_factory = sqlite3.Row
        try:
            self._links = [dict(r) for r in c.execute("select * from links order by link_id")]
            self._meta = {r["key"]: json.loads(r["value"]) for r in c.execute("select key, value from meta")}
            self._nodes = {r["id"]: {"kind": r["kind"], "label": r["label"], **json.loads(r["meta"])}
                           for r in c.execute("select * from nodes")}
            adj: dict[str, list] = {}
            for r in c.execute("select src, dst, rel, w from edges order by w desc"):
                adj.setdefault(r["src"], []).append((r["dst"], r["rel"], r["w"]))
            self._adj = adj
        finally:
            c.close()

    # ---------- fingerprints ----------
    def _fingerprints(self) -> list:
        """[current facts, active documents, documents without vectors, messages, sessions, explicit links] — the graph is
        stale when any of them moves. The documents without vectors are counted because the number of active documents does not
        show them: ``qmd update`` hashes a changed file again and ``qmd embed`` makes its vectors later; a document between the
        two is in the index but outside the vector search (``qmd vsearch`` answers code 1 while there are such documents —
        limgraph.docs.pending)."""
        out = [0, 0, 0, 0, 0]
        f = _ro(self.p["facts_db"])
        if f:
            out[0] = f.execute("select count(*) from fact_versions where status='current'").fetchone()[0]
            f.close()
        q = _ro(self.p["qmd_index"])
        if q:
            out[1] = q.execute("select count(*) from documents where active=1").fetchone()[0]
            out[2] = doclib.pending(q)
            q.close()
        s = _ro(self.p["state_db"])
        if s:
            out[3] = s.execute("select count(*) from messages").fetchone()[0]
            out[4] = s.execute("select count(*) from sessions").fetchone()[0]
            s.close()
        return out + [len(self._links)]

    def stale(self) -> bool:
        try:
            return (self._meta.get("info") or {}).get("fingerprint") != self._fingerprints()
        except sqlite3.Error:
            return False

    # ---------- helpers ----------
    def _local_pair(self) -> dict | None:
        """The local embedder of the settings — {url, model, dim}: the pair they name (``embedding_url``), else the fallback one;
        None — neither is set, and nothing local is ever called."""
        for prefix in ("", "fallback_"):
            url, model = str(self._cfg(prefix + "embedding_url") or "").strip(), str(self._cfg(prefix + "embedding_model") or "").strip()
            if url and model and url != self._cfg("cloud_embedding_url"):
                return {"url": url, "model": model, "dim": self._number(prefix + "embedding_dim", 0, None, whole=True)}
        return None

    def _embedders(self, paused: bool = True) -> list[dict]:
        """The embedders to ask, in order: the cloud when it is the active pair, then the local one when it is set; an empty list
        when there is neither. An embedder: {kind, url, model, dim, headers, timeout}. The cloud is the active pair only while it
        is allowed (the setting ``cloud``), is ``cloud_embedding_url`` and the key of ``api_key_env`` is found by limgraph.secrets.api_key — the key goes to that
        address alone, as the header of the bearer, and is never kept anywhere else; an address that is not https (or this
        machine over http) does not get it; without the key the cloud is not an embedder at all. A cloud that failed a moment
        ago is left alone (CLOUD_PAUSE) unless ``paused`` is False."""
        url = str(self._cfg("embedding_url") or "")
        pair = self._local_pair()
        local = [{"kind": "local", **pair, "headers": {}, "timeout": LOCAL_TIMEOUT}] if pair else []
        key = api_key(str(self._cfg("api_key_env") or ""), bool(self._cfg("cloud")))
        cloud = bool(url) and url == self._cfg("cloud_embedding_url") and relevance._key_address_ok(url) and bool(key.strip())
        if not cloud or (paused and time.time() < getattr(self, "_cloud_pause_until", 0.0)):
            return local
        return [{"kind": "cloud", "url": url, "model": str(self._cfg("embedding_model") or ""),
                 "dim": self._number("cloud_embedding_dim", CLOUD_EMBEDDING["dim"], None, whole=True),
                 "headers": {"Authorization": "Bearer " + key.strip()}, "timeout": CLOUD_TIMEOUT}] + local

    def _embed_with(self, emb: dict, texts: list[str]) -> list[list[float]] | None:
        """Vectors of ``texts`` from one embedder, in the order of the input; None when it did not answer a vector for every
        text — an error, a redirect, HTTP 200 without the list of vectors («data: null»), a vector of another size in the
        batch. A failure of the cloud pauses it."""
        payload: dict = {"model": emb["model"], "input": list(texts)}
        provider = list(self._cfg("embed_provider_order") or ())[:1]
        if emb["kind"] == "cloud" and provider:
            # One provider, no fallback — the same as the adapter of qmd: another provider gives a slightly different vector for
            # the same text. Without the setting the router picks one by itself.
            payload["provider"] = {"order": provider, "allow_fallbacks": False}
        body = json.dumps(payload).encode()
        req = urllib.request.Request(emb["url"], data=body, headers={"Content-Type": "application/json", **emb["headers"]})
        opener = urllib.request.build_opener(relevance._NoRedirect) if emb["kind"] == "cloud" else urllib.request.build_opener()
        gate = _CLOUD_EMBED_GATE if emb["kind"] == "cloud" else contextlib.nullcontext()
        attempts = CLOUD_EMBED_ATTEMPTS if emb["kind"] == "cloud" else 1
        for attempt in range(attempts):
            try:
                with gate, opener.open(req, timeout=emb["timeout"]) as r:
                    data = json.loads(r.read())["data"]
                if not isinstance(data, list):
                    # HTTP 200 without the list of vectors («data: null», an object, a string): a failure of the cloud like any
                    # other — it must not leave this method as a TypeError of the loop below, and the cloud must be paused
                    raise ValueError("the embedder answered 200 without a list of vectors")
                break
            except urllib.error.HTTPError as e:
                wait = _retry_after(e) if emb["kind"] == "cloud" else None
                e.close()                                # the error holds an open socket file
                if wait is None or attempt == attempts - 1:
                    if emb["kind"] == "cloud":
                        self._cloud_pause_until = time.time() + CLOUD_PAUSE
                    return None
                time.sleep(wait)                         # a full queue of the provider: a pause, then once more
            except (urllib.error.URLError, OSError, http.client.HTTPException, KeyError, IndexError, TypeError, ValueError):
                # HTTPException is neither OSError nor ValueError: IncompleteRead of a cut answer, BadStatusLine — a failure of the
                # cloud like any other: the next embedder answers, the cloud is paused
                if emb["kind"] == "cloud":
                    self._cloud_pause_until = time.time() + CLOUD_PAUSE
                return None
        out: list = [None] * len(texts)
        for item in data:
            vec = item.get("embedding") if isinstance(item, dict) else None
            if not isinstance(vec, list) or not vec or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in vec):
                return None
            idx = item.get("index", 0)
            if not isinstance(idx, int) or not 0 <= idx < len(texts) or out[idx] is not None:
                return None
            out[idx] = [float(x) for x in vec]
        if any(v is None for v in out) or len({len(v) for v in out}) != 1:
            return None
        return out

    def _embed(self, text: str) -> list[float] | None:
        """The vector of one text from the first embedder that answers; None when none did or none is configured.
        ``_last_embed`` remembers (model, dim) of it: the facts are compared with the vectors of that model and that size alone.

        Determinism of the semantic channels. The vector of a text is made once per process: a question asked again takes the
        vector of its first answer for the same model (``_qvec``), whatever the cloud answers at that moment. The cloud is asked
        twice before the question goes to another scale: otherwise a single blip sends that question — and every question of the
        next CLOUD_PAUSE seconds — to the local model, the paraphrase channel reads another set of vectors with another ranking,
        and a fact only that channel reaches is lost for a minute and found again after it. The switch is kept for a cloud that
        is really down, but it is said: ``_embed_switched`` — Service._seeds names the model in the notes and marks the answer
        degraded."""
        embs = self._embedders(paused=False)
        cache = getattr(self, "_qvec", None)
        if cache is None:
            cache = self._qvec = {}
        paused = time.time() < getattr(self, "_cloud_pause_until", 0.0)
        for i, emb in enumerate(embs):
            key = (emb["model"], text)
            with cache.locked(key) if hasattr(cache, "locked") else contextlib.nullcontext():   # one text — one vector, whatever many threads ask it now
                hit = cache.get(key)
                if hit is not None:
                    self._last_embed = (emb["model"], len(hit))
                    if i:                   # the vector kept from a switch: the answer stays on that scale, and says so again
                        self._embed_switched = emb["model"]
                    return list(hit)
                if i == 0 and emb["kind"] == "cloud" and paused:
                    continue                # the cloud failed a moment ago: not asked again in this minute, the next embedder answers
                made = self._embed_with(emb, [text])
                if not made and i == 0 and emb["kind"] == "cloud" and not paused:
                    made = self._embed_with(emb, [text])      # once more: one failure is not an outage
                if made:
                    self._last_embed = (emb["model"], len(made[0]))
                    cache[key] = list(made[0])
                    if i:
                        self._embed_switched = emb["model"]
                    return made[0]
        return None

    # ---------- the vectors of the facts ----------
    def _vec_db(self, write: bool = False):
        """A connection to graph.db for ``fact_vectors``: ``write`` — read-write and the table is made when absent; else read-only,
        None when the table is not there (a database the Service has not initialised)."""
        if write:
            c = sqlite3.connect(self.p["graph_db"], timeout=10)
            c.executescript(VECTORS_SCHEMA)
            return c
        c = _ro(self.p["graph_db"])
        if c is None:
            return None
        try:
            c.execute("select 1 from fact_vectors limit 1")
        except sqlite3.Error:
            c.close()
            return None
        return c

    def _fact_vectors(self, facts: sqlite3.Connection | None, model: str | None, dim: int | None = None) -> dict[int, list]:
        """{fact_id: vector} of the set ``model``; ``dim`` — only the vectors of that size. The plugin's table is the source; the
        local set also takes the rows of the facts store's fact_embeddings made by the same model (the store writes them: one
        per fact, the model as «<url>/<model>»), read-only, the plugin's own row winning. A vector of another size than ``dim``
        is never returned: two sets, or two sizes, are never compared."""
        out: dict[int, list] = {}
        if not model:
            return out
        c = self._vec_db()
        if c is not None:
            try:
                rows = c.execute("select fact_id, dim, vector from fact_vectors where model=?", (model,)).fetchall()
            except sqlite3.Error:
                rows = []
            finally:
                c.close()
            for fid, size, blob in rows:
                if (dim is None or size == dim) and len(blob) == 4 * size:
                    out[fid] = _vec(blob)
        if facts is not None and model == (self._local_pair() or {}).get("model"):
            for fid, (_model, vec) in self._store_vectors(facts, model).items():
                if fid not in out and (dim is None or len(vec) == dim):
                    out[fid] = vec
        return out

    @staticmethod
    def _store_vectors(facts: sqlite3.Connection, model: str | None = None) -> dict[int, tuple[str, list]]:
        """{fact_id: (model, vector)} of the facts store's own fact_embeddings: the current facts alone, and the hash of the text
        the row was made from must be the hash of the fact as it is now — a vector of an ended fact, or of an older text, is not
        a vector of a node of the graph. ``model`` — only the rows of that model."""
        try:
            rows = facts.execute(
                "select e.fact_id, e.model, e.text_hash, e.vector, f.content from fact_embeddings e "
                "join facts f on f.fact_id = e.fact_id join fact_versions v on v.fact_id = e.fact_id and v.status = 'current'").fetchall()
        except sqlite3.Error:
            return {}
        return {fid: (_model_name(space), _vec(blob)) for fid, space, h, blob, content in rows
                if blob and len(blob) % 4 == 0 and h == _text_hash(content) and (model is None or _model_name(space) == _model_name(model))}

    def _current_facts(self) -> dict[int, str]:
        """{fact_id: content} of the current facts of the facts store, read-only; {} without the store or its tables."""
        out: dict[int, str] = {}
        f = _ro(self.p["facts_db"])
        if f:
            try:
                current = {r[0] for r in f.execute("select fact_id from fact_versions where status='current'")}
                for fid, content in f.execute("select fact_id, content from facts"):
                    if fid in current:
                        out[fid] = content
            except sqlite3.Error:
                return {}
            finally:
                f.close()
        return out

    def _embedder_for(self, model: str) -> dict | None:
        """The embedder that makes the vectors of ``model`` — the active one or the local one; the pause of the cloud does
        not count here: who asks for a set by name wants it tried now."""
        return next((e for e in self._embedders(paused=False) if e["model"] == model), None)

    def _embed_facts(self, texts: dict[int, str], model: str, force: bool = False) -> dict:
        """The vectors of ``texts`` under ``model`` into fact_vectors: a fact without a row, or whose text changed since
        (text_hash), is embedded in batches of EMBED_BATCH; ``force`` — every fact again. The local set takes first what the
        facts store already holds for a fact (the same model, the same hash): a copy, no call. The embedder of that model alone
        is asked — no fallback: a failure stops and is reported; a vector of another size than the rows of the model throws the
        old rows away (a set is of one size); the rows of facts that are no longer current go too."""
        out = {"model": model, "made": 0, "adopted": 0, "kept": 0, "failed": 0, "dim": None, "error": None}
        emb = self._embedder_for(model)
        c = self._vec_db(write=True)
        try:
            have = {fid: (size, h) for fid, size, h in c.execute("select fact_id, dim, text_hash from fact_vectors where model=?", (model,))}
            todo = [fid for fid, text in texts.items() if force or fid not in have or have[fid][1] != _text_hash(text)]
            out["kept"] = len(texts) - len(todo)
            if model == (self._local_pair() or {}).get("model") and not force:
                f = _ro(self.p["facts_db"])
                if f:
                    try:
                        for fid, hmodel, h, blob in f.execute("select fact_id, model, text_hash, vector from fact_embeddings"):
                            name = _model_name(hmodel)
                            if fid in todo and name == _model_name(model) and h == _text_hash(texts[fid]) and len(blob) > 0 and len(blob) % 4 == 0:
                                c.execute("insert or replace into fact_vectors (fact_id, model, dim, text_hash, vector) values (?,?,?,?,?)",
                                          (fid, model, len(blob) // 4, h, blob))
                                todo.remove(fid)
                                have[fid] = (len(blob) // 4, h)
                                out["adopted"] += 1
                    except sqlite3.Error:
                        pass
                    finally:
                        f.close()
            if todo and emb is None:
                out["failed"] = len(todo)
                out["error"] = (f"no embedder is configured for {model}" if model else "no embedder is configured") if model != self._cfg("cloud_embedding_model") \
                    else "embedder unavailable: no key for the cloud pair"
            for i in range(0, len(todo) if emb else 0, EMBED_BATCH):
                batch = todo[i:i + EMBED_BATCH]
                made = self._embed_with(emb, [texts[fid] for fid in batch])
                if not made:
                    out["failed"] += len(todo) - i
                    out["error"] = out["error"] or f"{emb['kind']} did not answer ({emb['model']})"
                    break
                size = len(made[0])
                out["dim"] = size
                stale = [fid for fid, (d, _h) in have.items() if d != size]
                if stale:
                    c.execute("delete from fact_vectors where model=? and dim<>?", (model, size))
                    todo.extend(fid for fid in stale if fid in texts)       # their size is not the model's any more: made again
                    have = {fid: x for fid, x in have.items() if x[0] == size}
                c.executemany("insert or replace into fact_vectors (fact_id, model, dim, text_hash, vector) values (?,?,?,?,?)",
                              [(fid, model, size, _text_hash(texts[fid]), _blob(v)) for fid, v in zip(batch, made)])
                for fid, v in zip(batch, made):
                    have[fid] = (size, _text_hash(texts[fid]))
                out["made"] += len(batch)
            gone = [fid for fid in have if fid not in texts]
            if gone:
                c.execute(f"delete from fact_vectors where model=? and fact_id in ({','.join('?' * len(gone))})", (model, *gone))
            c.commit()
        except sqlite3.Error as e:
            c.rollback()
            out["error"] = f"graph.db: {e}"
        finally:
            c.close()
        return out

    def reembed(self, force: bool = False, model: str | None = None) -> dict:
        """The vectors of the current facts under ``model`` (default — the active pair) in the plugin's table: the set is started
        or brought up to date; ``force`` — every fact again (a changed model or server). Nothing is asked from the other set and
        nothing is written to the facts store. Under the cloud pair this sends the text of every current fact to the remote
        service, so the owner starts it (``limgraph/__main__.py reembed``): a rebuild maintains a started set but never starts one."""
        texts = self._current_facts()
        model = model or str(self._cfg("embedding_model"))
        return {"facts": len(texts), "active_model": str(self._cfg("embedding_model")), **self._embed_facts(texts, model, force)}

    def _sync_fact_vectors(self, texts: dict[int, str]) -> tuple[dict[int, list], str | None]:
        """The active set of the facts' vectors for the graph. A set that has started is brought up to date — the local one has
        started as soon as the facts store holds vectors of its model, the cloud one — by the owner's reembed: a rebuild does not
        start it (the facts to the cloud are a decision, not a side effect of a recall). Every started set is maintained; the
        graph takes the active model's set, else the local one, else — with no embedder to maintain a set — the vectors the
        facts store itself holds: the edges between the facts need no call. ({fact_id: vector}, model)."""
        active = str(self._cfg("embedding_model") or "")
        local = (self._local_pair() or {}).get("model") or ""
        models = list(dict.fromkeys(m for m in (active, local) if m))
        sets: dict[str, dict[int, list]] = {}
        f = _ro(self.p["facts_db"])
        own: dict[int, tuple[str, list]] = {}
        try:
            for model in models:
                if not self._fact_vectors(f, model):
                    continue
                if texts:
                    self._embed_facts(texts, model)
                sets[model] = self._fact_vectors(f, model)
            if f and not any(sets.values()):
                own = self._store_vectors(f)
        finally:
            if f:
                f.close()
        for model in models:
            if sets.get(model):
                return _one_size(sets[model]), model
        if own:
            model = Counter(m for m, _ in own.values()).most_common(1)[0][0]
            return _one_size({fid: v for fid, (m, v) in own.items() if m == model}), model
        return {}, None


    @staticmethod
    def _mentions_regex(entities: dict[int, list[str]]):
        """One combined regex with named groups; longer alternatives first. Names of 4 characters or
        fewer must match a whole word (AWS, iOS); longer names match as a prefix (Docker, Postgres)."""
        alts = []
        for eid, names in entities.items():
            for n in sorted({x.strip() for x in names if x and len(x.strip()) >= 3}):   # a set is walked in the order of the hashes: sorted, the regex is one and the same under any PYTHONHASHSEED
                if len(n) <= 4:
                    pat = r"(?<![\w-])" + re.escape(n) + r"(?!\w)"
                else:
                    pat = r"(?<![\w-])" + re.escape(n)
                alts.append((pat, eid))
        if not alts:
            return None, {}
        alts.sort(key=lambda x: (-len(x[0]), x[0], x[1]))      # longer alternatives first, then by the pattern and the entity: no tie left to the hashes
        group_of, parts = {}, []
        for i, (pat, eid) in enumerate(alts):
            g = f"g{i}"
            group_of[g] = eid
            parts.append(f"(?P<{g}>{pat})")
        return re.compile("|".join(parts), re.I), group_of

    @staticmethod
    def _mentions(text: str | None, rx, group_of) -> dict[int, int]:
        counts: dict[int, int] = {}
        if not text or rx is None:
            return counts
        for m in rx.finditer(text):
            eid = group_of.get(m.lastgroup)
            if eid is not None:
                counts[eid] = counts.get(eid, 0) + 1
        return counts

    def _knn(self, vectors: dict[int, list]) -> dict[tuple[int, int], float]:
        top, mn = int(self.s["knn_top"]), float(self.s["knn_min_cos"])
        ids = list(vectors)
        sims: dict[tuple[int, int], float] = {}
        try:
            import numpy as np  # optional
            V = np.stack([vectors[i] for i in ids]).astype("float32")
            V /= (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9)
            S = V @ V.T
            for row, a in enumerate(ids):
                order = np.argsort(-S[row])
                kept = 0
                for j in order:
                    if j == row:
                        continue
                    if S[row, j] < mn or kept >= top:
                        break
                    b = ids[int(j)]
                    key = (min(a, b), max(a, b))
                    sims[key] = max(sims.get(key, 0.0), float(S[row, j]))
                    kept += 1
            return sims
        except Exception:  # noqa: BLE001 — pure python fallback
            best = {a: [] for a in ids}
            for i, a in enumerate(ids):
                for b in ids[i + 1:]:
                    c = _cos(vectors[a], vectors[b])
                    if c >= mn:
                        best[a].append((c, b))
                        best[b].append((c, a))
            for a, lst in best.items():
                for c, b in sorted(lst, reverse=True)[:top]:
                    key = (min(a, b), max(a, b))
                    sims[key] = max(sims.get(key, 0.0), c)
            return sims

    # ---------- build ----------
    def rebuild(self) -> dict:
        """Rebuild the derived graph. Builds outside the lock; swaps under it."""
        t0 = time.time()
        with self._lock:
            links = list(self._links)
            self._rebuilding = True
        try:
            nodes: dict[str, dict] = {}
            edges: dict[tuple, float] = {}

            def add_edge(a: str, b: str, rel: str, w: float) -> None:
                if a == b or w <= 0:
                    return
                for key in ((a, b, rel), (b, a, rel)):
                    edges[key] = max(edges.get(key, 0.0), w)

            fact_ids, vectors, entities, texts = [], {}, {}, {}
            f = _ro(self.p["facts_db"])
            if f:
                current = {r[0] for r in f.execute("select fact_id from fact_versions where status='current'")}
                for fid, content, created in f.execute("select fact_id, content, created_at from facts"):
                    if fid not in current:
                        continue  # ended or replaced: history, not something to recall as true
                    r = f.execute("select src_origin, valid_from from fact_versions where fact_id=? and status='current'", (fid,)).fetchone()
                    origin, vfrom = (r[0], r[1]) if r else (None, None)
                    nodes[f"fact:{fid}"] = {"kind": "fact", "label": content, "date": vfrom or (created or "")[:10],
                                            "origin": origin or "unknown"}
                    fact_ids.append(fid)
                    texts[fid] = content
                for eid, name in f.execute("select entity_id, name from entities"):
                    entities[eid] = [name]
                for eid, alias in f.execute("select entity_id, alias from entity_aliases"):
                    entities.setdefault(eid, []).append(alias)
                for eid, names in entities.items():
                    nodes[f"ent:{eid}"] = {"kind": "entity", "label": names[0], "name": names[0]}
                for fid, eid in f.execute("select fact_id, entity_id from fact_entities"):
                    if f"fact:{fid}" in nodes:
                        add_edge(f"fact:{fid}", f"ent:{eid}", "ent", 1.0)
                f.close()
            vectors, vector_model = self._sync_fact_vectors(texts)   # the plugin's active set; a started set is completed (may ask the embedder)
            for (a, b), cos in self._knn(vectors).items():
                add_edge(f"fact:{a}", f"fact:{b}", "knn", 0.2 + 0.5 * cos)

            rx, group_of = self._mentions_regex(entities)

            doc_count = 0
            q = _ro(self.p["qmd_index"])
            if q:
                cols = [r[1] for r in q.execute("pragma table_info(content)")]
                textcol = next((c for c in ("content", "text", "doc", "body", "data") if c in cols), None)
                topn = int(self.s["doc_entities_top"])
                chunked, _root = doclib.chunk_state(self.p["qmd_config"])
                chunked_mod = None
                if chunked:
                    from . import chunks as chunked_mod      # lazy: only when the qmd config names chunked collections
                # One node per ORIGINAL: the index of a chunked collection holds the pieces of the documents (limgraph.chunks),
                # and the graph knows the original alone — the pieces are counted together: the mention counters are summed over
                # all pieces of one original, the weight formula is the same.
                order: list[str] = []
                grouped: dict[str, dict] = {}
                for coll, path, title, h in q.execute("select collection, path, title, hash from documents where active=1").fetchall():
                    number, original_path = None, path
                    if chunked_mod is not None and coll in chunked and chunked_mod.is_chunk_path(path):
                        full = f"{coll}/{path}"
                        original_path = chunked_mod.original_of(full).partition("/")[2] or path
                        number = chunked_mod.chunk_number(full)
                    content = None
                    if textcol and (rx is not None or (number is not None and not title)):
                        r = q.execute(f"select {textcol} from content where hash=?", (h,)).fetchone()
                        content = r[0] if r else None
                    if number is not None and not title and content:
                        title = doclib._chunk_head(content)[0] or None    # the H1 of the piece is the title of the original (qmd keeps it as the title too)
                    nid = f"doc:{coll}/{original_path}"
                    g = grouped.get(nid)
                    if g is None:
                        g = grouped[nid] = {"label": title or original_path, "collection": coll, "path": original_path,
                                            "counts": {}, "number": number}
                        order.append(nid)
                    elif number is not None and title and (g["number"] is None or number < g["number"]):
                        g["number"], g["label"] = number, title      # the title of the first piece is the H1 of the original
                    if rx is not None and content is not None:
                        # The mentions of a PIECE are counted over its body alone — not over the head of the piece: its own
                        # frontmatter (source:, section:, the lines of the frontmatter of the original) and the H1 of the
                        # document are repeated in every piece, so an entity named in the title would reach the cap of the
                        # weight by the number of pieces alone. A document that is not a piece is counted whole.
                        body = doclib._chunk_head(content)[1] if number is not None else content
                        for eid, n in self._mentions(body, rx, group_of).items():
                            g["counts"][eid] = g["counts"].get(eid, 0) + n
                for nid in order:
                    g = grouped[nid]
                    nodes[nid] = {"kind": "doc", "label": g["label"], "collection": g["collection"], "path": g["path"]}
                    doc_count += 1
                    for eid, n in sorted(g["counts"].items(), key=lambda x: -x[1])[:topn]:
                        add_edge(nid, f"ent:{eid}", "mention", min(0.9, 0.25 + 0.12 * n))
                q.close()

            ses_count = 0
            s = _ro(self.p["state_db"])
            if s:
                topn = int(self.s["session_entities_top"])
                for sid, source, title, started in s.execute("select id, source, title, started_at from sessions").fetchall():
                    counts: dict[int, int] = {}
                    first_user = None
                    for role, content in s.execute(
                            "select role, content from messages where session_id=? and role in ('user','assistant') and content is not null", (sid,)):
                        c2 = self._mentions(content[:20000], rx, group_of)
                        if role == "user":
                            first_user = first_user or content.strip().split("\n")[0][:80]
                            for k, v in c2.items():
                                counts[k] = counts.get(k, 0) + 2 * v
                        else:
                            for k, v in c2.items():
                                counts[k] = counts.get(k, 0) + v
                    nodes[f"ses:{sid}"] = {"kind": "session", "label": (title or "").strip() or first_user or sid[:24],
                                           "source": source,
                                           "date": time.strftime("%Y-%m-%d", time.localtime(started)) if started else ""}
                    ses_count += 1
                    for eid, n in sorted(counts.items(), key=lambda x: -x[1])[:topn]:
                        add_edge(f"ses:{sid}", f"ent:{eid}", "mention", min(0.9, 0.25 + 0.12 * n))
                s.close()

            # hub-side cap: an entity keeps only its strongest documents and sessions, otherwise
            # every long journal that mentions a frequent entity once becomes a neighbour of everything
            per_kind = int(self.s["entity_doc_top"])
            by_key: dict[tuple, list] = {}
            for (a, b, rel), w in edges.items():
                if rel != "mention":
                    continue
                ent, other, fwd = (a, b, True) if a.startswith("ent:") else (b, a, False)
                by_key.setdefault((ent, "doc" if other.startswith("doc:") else "ses"), []).append((w, other, fwd))
            for (ent, _kind), lst in by_key.items():
                if len(lst) <= per_kind:
                    continue
                keep = {o for _, o, _ in sorted(lst, reverse=True)[:per_kind]}
                for w, other, fwd in lst:
                    if other not in keep:
                        edges.pop((ent, other, "mention") if fwd else (other, ent, "mention"), None)

            dangling = 0
            for l in links:
                if l["src"] in nodes and l["dst"] in nodes:
                    add_edge(l["src"], l["dst"], l["relation"], 1.0)
                else:
                    dangling += 1

            degree: dict[str, int] = {}
            for a, b, _ in edges:
                degree[a] = degree.get(a, 0) + 1
                degree[b] = degree.get(b, 0) + 1
            hub = float(self.s["hub_degree"])
            scale = {n: (hub / d) ** 1.5 for n, d in degree.items() if d > hub}
            adj: dict[str, list] = {}
            for (a, b, rel), w in edges.items():
                adj.setdefault(a, []).append((b, rel, w * scale.get(a, 1.0) * scale.get(b, 1.0)))

            info = {"built_at": time.strftime("%Y-%m-%d %H:%M:%S"), "facts": len(fact_ids), "entities": len(entities),
                    "docs": doc_count, "sessions": ses_count, "edges": len(edges) // 2, "links": len(links),
                    "dangling_links": dangling, "hubs": len(scale), "build_seconds": round(time.time() - t0, 1),
                    "embedding_model": vector_model, "fact_vectors": len(vectors), "version": VERSION}
            with self._lock:
                info["fingerprint"] = self._fingerprints()
                c = sqlite3.connect(self.p["graph_db"], timeout=10)
                try:
                    c.execute("begin")
                    c.execute("delete from nodes")
                    c.execute("delete from edges")
                    c.executemany("insert or replace into nodes values (?,?,?,?)",
                                  [(nid, n["kind"], n["label"],
                                    json.dumps({k: v for k, v in n.items() if k not in ("kind", "label")}, ensure_ascii=False))
                                   for nid, n in nodes.items()])
                    c.executemany("insert or replace into edges values (?,?,?,?)", [(a, b, rel, w) for (a, b, rel), w in edges.items()])
                    c.execute("insert or replace into meta values ('info', ?)", (json.dumps(info, ensure_ascii=False),))
                    c.commit()
                except sqlite3.Error:
                    c.rollback()
                    raise
                finally:
                    c.close()
                self._nodes, self._adj, self._meta = nodes, adj, {"info": info}
            return info
        finally:
            with self._lock:
                self._rebuilding = False

    def ensure_fresh(self) -> bool:
        """True when the graph was rebuilt before answering; False when it was fresh or a rebuild runs in background."""
        with self._lock:
            if self._nodes and not self.stale():
                return False
            first = not self._nodes
        if first or not self.s.get("auto_rebuild", True):
            self.rebuild()
            self._last_rebuild_at = time.time()
            return True
        # a live session changes its message count every turn: do not start a rebuild of many seconds on every call
        due = time.time() - getattr(self, "_last_rebuild_at", 0.0) >= float(self.s.get("rebuild_cooldown_sec", 300))
        if not self._rebuilding and due:
            self._last_rebuild_at = time.time()
            threading.Thread(target=self.rebuild, daemon=True, name="lim-graph-rebuild").start()
        return False

    # ---------- query ----------
    _weights = {"facts_fts": (1.0, 0.8), "messages_fts": (0.5, 0.4)}

    def _one_word_weight(self, table: str, rank: int, limit: int) -> float:
        """The weight of a hit on one word alone: the lower weight of the table less 35 % of it by the rank — for the facts
        0.80 → 0.695 over four hits. ``_lexical`` and the paraphrase channel of the embeddings (``_seeds``) share it."""
        lo = self._weights[table][1]
        return lo - lo * 0.35 * rank / max(limit, 1)

    def _cfg(self, key: str, default=None):
        """A setting of the Service; ``default`` when the key is not set (a Service built without ``__init__`` — the
        tests give the graph directly — has the defaults)."""
        s = getattr(self, "s", None)
        return (s if isinstance(s, dict) else DEFAULTS).get(key, default)

    def _sections(self) -> dict:
        """{section: qmd collections} of the memory: the setting ``sections`` when it is a dictionary, else the key of
        relevance.json, else limgraph.docs.SECTIONS."""
        own = self._cfg("sections")
        if isinstance(own, dict) and own:
            return own
        shared = getattr(self._relevance(), "sections", None)
        return shared if isinstance(shared, dict) and shared else doclib.SECTIONS

    def _collections(self, sections) -> tuple:
        """The qmd collections of the route in its order, a collection once; the section ``facts`` is outside qmd. An explicit
        ``doc_groups`` (the key of version 0.1) without ``sections`` names the collections itself, whatever the route."""
        groups = self._cfg("doc_groups")
        if isinstance(groups, (list, tuple)) and groups and not self._cfg("sections"):
            return tuple(dict.fromkeys(str(g[0]) if isinstance(g, (list, tuple)) and g else str(g) for g in groups))
        known = self._sections()
        return doclib.collections_for(tuple(s for s in sections if s in known), known)

    def _number(self, key: str, default, notes: list | None = None, whole: bool = False):
        """A numeric setting or its default — as ``_section_weight`` keeps 1.0 for a weight that is not a number: an empty
        value, a bool or a non-number gives the default, so a crooked value never breaks the recall nor silently turns a
        channel off; with ``notes`` the recall gets one line about it. ``whole`` — an integer setting."""
        value = self._cfg(key, default)
        try:
            if isinstance(value, bool) or not str(value).strip() or str(value).lower() in ("none", "nan", "inf"):
                raise ValueError(value)
            return int(value) if whole else float(value)
        except (TypeError, ValueError):
            if notes is not None:
                notes.append(f"setting {key} is not a number ({value!r}) — {default} acts")
            return default

    def _section_weight(self, collection: str) -> float:
        """The weight of the section a qmd collection belongs to (notes 1.0 … sources 0.4); 1.0 for a
        collection outside the sections and for a value that is not a number."""
        section = next((name for name, colls in self._sections().items()
                        if collection in (colls if isinstance(colls, (list, tuple)) else [colls])), None)
        try:
            return float((self._cfg("section_weights") or SECTION_WEIGHTS).get(section, 1.0))
        except (TypeError, ValueError):
            return 1.0

    def _lexical(self, c: sqlite3.Connection, table: str, id_of, tokens: list[str], limit: int, put, join: str = "", where: str = "",
                 extra=()) -> tuple:
        """Seeds from words: all stems together weigh 0.8-1.0 by rank; a hit on one stem alone 0.3-0.45,
        so that a long question still reaches the facts that share its key word without generic matches leading.
        ``extra`` — the added words of the expansion (the other names of the entities met in the question, the
        synonyms): each is searched alone after the stems, as they are."""
        if not tokens and not extra:
            return 0, 0
        strict = _fts_hits(c, table, tokens, limit, where=where, join=join)
        hi, lo = self._weights[table]
        for rank, row in enumerate(strict):
            put(id_of(row), hi - (hi - lo) * rank / max(limit, 1))
        seen = {id_of(r) for r in strict}
        loose = 0
        lows = [t.lower() for t in tokens]
        for tok in list(tokens[:6]) + [w for w in extra if str(w).lower() not in lows]:
            try:
                rows = c.execute(f"select {where or table + '.rowid'} from {table} {join} where {table} match ? "
                                 f"order by bm25({table}) limit {max(3, limit // 2)}", (_fts_any(tok),)).fetchall()
            except sqlite3.OperationalError:
                continue
            for rank, row in enumerate(rows):
                nid = id_of(row)
                if nid in seen:
                    continue
                seen.add(nid)
                loose += 1
                put(nid, self._one_word_weight(table, rank, limit))
        return len(strict), loose

    def _seeds(self, query: str) -> tuple[dict[str, float], list[str]]:
        seeds: dict[str, float] = {}
        notes: list[str] = []
        tokens = query_tokens(query)
        stems = {word_stem(t).lower() for t in tokens}
        rel = self._relevance()
        synonyms = _synonyms(self._cfg("synonyms"), rel)
        self._expanded = (query, query)
        self._degraded: list[str] = []          # the channels that answered partly on this call (the vector search off: documents without vectors)
        self._embed_switched = None             # set by _embed when the active pair did not answer and the other scale did

        def put(nid: str, w: float) -> None:
            if nid in self._nodes:
                seeds[nid] = max(seeds.get(nid, 0.0), w)

        # the expansion of the question: the other names of the entities met in it and the synonyms (limgraph.docs) —
        # in the facts, the documents and the sessions
        aliases: dict = {}
        added: tuple = ()
        f = _ro(self.p["facts_db"])
        if f:
            try:
                aliases = _entity_names(f)
                added = doclib.added_words(query, aliases, synonyms)
                n_strict, n_loose = self._lexical(f, "facts_fts", lambda r: f"fact:{r[0]}", tokens, FACTS_BY_WORDS, put, extra=added)
                if n_strict or n_loose:
                    notes.append(f"words: {n_strict} exact, {n_loose} on a single word")
                for eid, names in aliases.items():
                    hit = next((x for x in names if x and len(x) >= 3 and re.search(
                        r"(?<![\w-])" + re.escape(x) + (r"(?!\w)" if len(x) <= 4 else ""), query, re.I)), None)
                    if hit:
                        put(f"ent:{eid}", 0.7)
            finally:
                f.close()

        qv = self._embed(query)
        f = _ro(self.p["facts_db"])
        # the set of the facts' vectors is the one of the model that made the question's vector, and only its size: two sets
        # are never compared (Service._fact_vectors)
        model, _size = getattr(self, "_last_embed", None) or (None, 0)
        if getattr(self, "_embed_switched", None):
            # the scale of the semantic channels changed with the model that answered: the candidates of the paraphrase channel
            # are those of the local set now, not those of the cloud one — said aloud and marked, never a silent difference between two runs
            switched = (f"meaning seeds: the vector of the question was made by the local model {self._embed_switched} — the cloud of the "
                        f"embeddings did not answer, the paraphrases are on the local scale")
            notes.append(switched)
            self._degraded.append(switched)
            LOG.warning("lim-graph: %s", switched)
        vectors = self._fact_vectors(f, model, len(qv)) if qv is not None else {}
        if qv is not None:
            # one pass over the embeddings, two channels. The near one: cos ≥ 0.6, the best 5, 3·(cos − 0.55). The paraphrase one:
            # a question retold in other words shares no stem with its fact and reaches it by a middling cosine only, so the best
            # knn_para_top facts from knn_para_min_cos become candidates with the weight of a hit on one word — level with the
            # facts found by a single stem — and the reranker keeps or drops them in recall by the common floor of the seeds.
            # put() keeps the greater weight: a near fact of the triple is never lowered.
            para_top = max(0, self._number("knn_para_top", DEFAULTS["knn_para_top"], notes, whole=True))
            para_min = self._number("knn_para_min_cos", DEFAULTS["knn_para_min_cos"], notes)
            best = []
            for fid, vec in vectors.items():
                c = _cos(qv, vec)
                if c >= (min(para_min, 0.6) if para_top else 0.6):
                    best.append((c, fid))
            best.sort(reverse=True)
            if not vectors:
                notes.append(f"fact vectors ({model}) are not built: run reembed")
            near = [x for x in best if x[0] >= 0.6]
            for c, fid in near[:5]:
                put(f"fact:{fid}", 3 * (c - 0.55))
            if near:
                notes.append(f"meaning: {min(len(near), 5)} facts, best {near[0][0]:.2f}")
            for rank, (c, fid) in enumerate(best[:para_top]):
                put(f"fact:{fid}", self._one_word_weight("facts_fts", rank, FACTS_BY_WORDS))
            para = [x for x in best[:para_top] if x[0] < 0.6]       # what the paraphrase channel adds beyond the near one
            if para:
                notes.append(f"meaning by paraphrase: {len(para)} facts, best {para[0][0]:.2f}")
        else:
            asked = ", ".join(e["model"] for e in self._embedders(paused=False))
            silent = "meaning search unavailable: " + (f"no answer from {asked}" if asked else "no embedder is configured") + " — word search only"
            notes.append(silent)
            self._degraded.append(silent)       # the facts are reached by words alone: a partial answer, said aloud
        if f:
            f.close()

        # documents: the route of the question by its type — BM25 over the collections of its sections ∪ the vector pool, the
        # expansion in the expression and in the vector query (and, in recall, in the reranker); every section is searched in its
        # own collections, so that short notes are not buried under long journals. A failure of qmd is a note, not an empty result.
        rtype, sections = _route_of(query, aliases, self._cfg("routes"))
        notes.append(f"route: {rtype} — {' → '.join(sections)}")
        wanted = self._collections(sections)
        colls = doclib.indexed(wanted, self.p["qmd_index"])     # a section without a collection in the index is not an error of qmd
        if wanted and not colls:
            notes.append(f"documents: the qmd index holds no collection of the route ({', '.join(wanted)})")
        expanded, bm25 = doclib.expand(query, aliases, synonyms)
        self._expanded = (query, expanded)
        cli = [str(self._cfg("qmd_cli", "qmd"))]
        k = max(0, int(self._cfg("vector_k") or 0))
        vectors_on = bool(k) and _vector_on(self._cfg("vector_routes"), rtype)
        pool: dict = {}
        chunks: dict[str, str] = {}     # the chunk of the vector search by path: a long document is scored by it (_recall_texts)
        failed = False
        if colls:
            try:
                pool = doclib.candidates(cli, query, colls, pool=doclib.POOL, expr=bm25, added=added, cloud=self._cfg("cloud"), index=self.p["qmd_index"],
                                         config=self.p["qmd_config"], table=self._sections())
            except (doclib.QmdUnavailable, OSError, ValueError, subprocess.SubprocessError):
                failed = True
                notes.append("documents: qmd unavailable")
        if vectors_on and colls:
            try:
                for path, hit in doclib.vcandidates(cli, expanded, colls, k, index=self.p["qmd_index"], config=self.p["qmd_config"], cloud=self._cfg("cloud")).items():   # what BM25 did not find, in the native order
                    if path not in pool and len(pool) < doclib.MAX_POOL:
                        pool[path] = hit["title"]
                    if hit.get("chunk"):
                        chunks[path] = hit["chunk"]     # kept for a document BM25 found as well: the place of the vector hit is the same
            except (doclib.QmdUnavailable, OSError, ValueError, subprocess.SubprocessError) as e:
                # not «unavailable»: that word is kept for a channel that did not run at all; here BM25 has answered, only the
                # vector pool is missing. Documents without vectors (qmd update ran, qmd embed did not) turn the vector search
                # off for every question: a degradation to the word pool, said in the notes and marked in the answer
                # (Service.recall: "degraded"), never a broken channel
                self._degraded.append("documents: " + doclib.vector_failure(e, self.p["qmd_index"]))
                notes.append(self._degraded[-1])
        if (pool or not failed) and (colls or not wanted):
            for rank, path in enumerate(pool):          # the native order: BM25 first, then the vector additions
                put(f"doc:{path}", 0.6 - 0.15 * rank / max(len(pool) - 1, 1))
            notes.append(f"documents: qmd by collections, {len(pool)} hits" if pool else "documents: qmd — 0 hits")
        self._chunks = {p: c for p, c in chunks.items() if p in pool}    # what the vector search found, for the texts of the reranker

        s = _ro(self.p["state_db"])
        if s and (tokens or added):
            try:
                n_strict, n_loose = self._lexical(s, "messages_fts", lambda r: f"ses:{r[0]}", tokens, 6, put,
                                                  join="join messages m on m.id = messages_fts.rowid and m.role <> 'tool'", where="distinct m.session_id",
                                                  extra=added)
                if n_strict or n_loose:
                    notes.append(f"sessions: {n_strict} exact, {n_loose} on a word")
            except sqlite3.OperationalError:
                pass
            s.close()
        self._stems = stems
        return seeds, notes

    def _ppr(self, seeds: dict[str, float]) -> dict[str, float]:
        damping, iters = float(self.s["ppr_damping"]), int(self.s["ppr_iters"])
        total = sum(seeds.values()) or 1.0
        tele = {n: v / total for n, v in seeds.items()}
        out_norm: dict[str, list[tuple[str, float]]] = {}
        for n in self._nodes:
            outs = self._adj.get(n)
            if outs:
                # squared weights sharpen the walk: a strong edge (entity, explicit link) carries far more
                # of a node's outflow than the many weak mention and similarity edges around it
                sq = [(d, w * w) for d, _, w in outs]
                ssum = sum(x for _, x in sq) or 1.0
                out_norm[n] = [(d, x / ssum) for d, x in sq]
        rank = {n: tele.get(n, 0.0) for n in self._nodes}
        for _ in range(iters):
            new = {n: (1 - damping) * tele.get(n, 0.0) for n in self._nodes}
            dsum = sum(rank[n] for n in self._nodes if n not in out_norm)
            if dsum:
                share = damping * dsum
                for n, t in tele.items():
                    new[n] += share * t
            for n, outs in out_norm.items():
                r = damping * rank.get(n, 0.0)
                if r <= 1e-12:
                    continue
                for d, w in outs:
                    new[d] += r * w
            rank = new
        return rank

    def _paths(self, seeds: dict[str, float], targets: list[str], max_depth: int) -> dict[str, list[tuple[str, str]]]:
        parent: dict[str, tuple[str, str]] = {n: ("", "") for n in seeds}
        frontier = list(seeds)
        for _ in range(max_depth):
            nxt = []
            for n in frontier:
                for d, rel, _w in self._adj.get(n, ()):
                    if d in parent:
                        continue
                    parent[d] = (n, rel)
                    nxt.append(d)
            frontier = nxt
            if not frontier:
                break
        out = {}
        for t in targets:
            if t not in parent:
                continue
            path, cur = [], t
            while cur:
                prev, rel = parent[cur]
                path.append((cur, rel))
                cur = prev
            path.reverse()
            out[t] = path
        return out

    def _doc_root(self, collection: str) -> str:
        """The directory of the documents of ``collection`` as the graph shows them: a collection whose qmd index is chunked
        shows the directory of its ORIGINALS (``limgraph.chunks.origin_of`` under the manifest of its own root —
        ``doclib.collection_root``; the pieces are derived data and never the place of a document), else the path of the
        collection in the qmd config. An unreadable config or an unknown collection — an empty string."""
        root = doclib.collection_root(collection, self.p["qmd_config"])
        if root:
            try:
                from . import chunks
                origin = chunks.origin_of(collection, root)
            except Exception:
                origin = None
            if origin:
                return str(origin)
        try:
            text = self.p["qmd_config"].read_text()
        except OSError:
            return ""
        m = re.search(r"^\s{2}" + re.escape(collection) + r":\s*\n((?:\s{4}.*\n?)+)", text, re.M)
        if not m:
            return ""
        p = re.search(r"^\s{4}path:\s*(.+?)\s*$", m.group(1), re.M)
        return p.group(1).strip().strip("'\"") if p else ""

    def describe(self, nid: str) -> str:
        n = self._nodes.get(nid)
        if not n:
            return nid
        k = n["kind"]
        if k == "fact":
            return f"fact #{nid.split(':')[1]} «{n['label'][:150]}» — {n.get('date') or 'date unknown'}, {ORIGIN_LABEL.get(n.get('origin'), 'origin unknown')}"
        if k == "entity":
            return f"entity «{n['label']}» — connections: {len(self._adj.get(nid, ()))}"
        if k == "doc":
            root = self._doc_root(n.get("collection", ""))
            where = f"{root.rstrip('/')}/{n.get('path')}" if root else f"{n.get('collection')}/{n.get('path')}"
            return f"document {where} — «{n['label'][:90]}»"
        if k == "session":
            return f"session {n.get('date')} ({n.get('source')}) — «{n['label'][:90]}»"
        return nid

    def short(self, nid: str) -> str:
        n = self._nodes.get(nid)
        if not n:
            return nid
        k = n["kind"]
        if k == "fact":
            return f"fact #{nid.split(':')[1]}"
        if k == "entity":
            return f"«{n['label']}»"
        if k == "doc":
            return f"document {n.get('collection')}/{Path(n.get('path', '')).name}"
        if k == "session":
            return f"session {n.get('date')}"
        return nid

    # ---------- relevance floor ----------
    def _relevance(self) -> relevance.RelevanceFilter:
        if getattr(self, "_rel", None) is None:
            self._rel = relevance.RelevanceFilter(cloud=bool(self._cfg("cloud")))
        return self._rel

    def _recall_texts(self, nodes: list[str]) -> dict[str, str]:
        """The text the reranker scores: a fact — its content; a document — title + the first 600 characters of the body
        (limgraph.docs.texts — the same code as lim-docs and the measurement), and a longer document — title + the whole chunk of
        the index that holds the window of the vector search or the most stems of the question, in the sections
        ``chunk_sections`` of the relevance filter (the place the search hit lies deeper than the head); a session — title + the
        first user message. The head of every document is kept in ``self._heads``: the status is read from it, never from the
        chunk. Sources are opened read-only. When the qmd index does not open or read, the documents keep their titles and the
        error is left in ``self._texts_error`` for a note of the recall: the relevance and the status are then by the title alone."""
        texts = {n: (self._nodes.get(n) or {}).get("label") or n for n in nodes}
        self._texts_error = None
        self._heads: dict[str, str] = {}
        doc_nodes = [n for n in nodes if (self._nodes.get(n) or {}).get("kind") == "doc"]
        if doc_nodes:
            docs = {n[4:]: (self._nodes.get(n) or {}).get("label") or n for n in doc_nodes}
            try:
                paths = {"config": self.p["qmd_config"], "table": self._sections()}
                bodies = doclib.texts(docs, self.p["qmd_index"], **paths)            # the heads: the status of every document is read from them
                chunks = {p: c for p, c in (getattr(self, "_chunks", None) or {}).items() if p in docs and c}
                chunk_sections = self._relevance().chunk_sections       # the sections whose long documents the reranker reads by the chunk: the key of the filter, as in limgraph.docs.lookup
                stems = sorted(getattr(self, "_stems", None) or ())    # the stems of the question: a long document — by the chunk where the most of them stand
                scored = doclib.texts(docs, self.p["qmd_index"], chunks=chunks, chunk_sections=chunk_sections, stems=stems, **paths)   # what the reranker reads: the chunk of the vector search, a better one by the stems, else the head
            except doclib.IndexUnavailable as e:
                bodies, scored = {}, {}
                self._texts_error = str(e)
            self._heads = {n: bodies[n[4:]] for n in doc_nodes if n[4:] in bodies}
            texts.update({n: scored[n[4:]] for n in doc_nodes if n[4:] in scored})
        if any((self._nodes.get(n) or {}).get("kind") == "session" for n in nodes):
            s = _ro(self.p["state_db"])
            if s:
                try:
                    for n in nodes:
                        if (self._nodes.get(n) or {}).get("kind") != "session":
                            continue
                        sid = n.split(":", 1)[1]
                        t = s.execute("select title from sessions where id=?", (sid,)).fetchone()
                        m = s.execute("select content from messages where session_id=? and role='user' and content is not null "
                                      "order by id limit 1", (sid,)).fetchone()
                        texts[n] = f"{(t[0] if t and t[0] else '').strip()}\n{(m[0] if m else '').strip()[:600]}".strip() or texts[n]
                except sqlite3.Error:
                    pass
                finally:
                    s.close()
        return texts

    def recall(self, query: str, limit: int = 8, depth: int = 3, kinds: list[str] | None = None) -> dict:
        built = self.ensure_fresh()
        with self._lock:
            if not self._nodes:
                return {"error": "the graph is empty: check the sources (memory_store.db, qmd, state.db) and call assoc_rebuild"}
            rel = self._relevance()
            gate = not_a_question(query, getattr(rel, "own_words", ())) if getattr(rel, "gate", True) else None
            if gate:
                # the gate before any search: a text that is not a question to the memory — nothing is asked (no qmd, no cloud,
                # no reranker), the answer is empty and says so, here and in the log
                note = f"not a question to the memory ({gate}): the recall was not started"
                LOG.info("lim-graph: %s", note)
                return {"query": query, "seeds": [], "results": [], "sessions": [], "retired": [], "statuses": {}, "relevance": {},
                        "nothing_found": True, "gate": note, "relevance_filter": None, "floors": {}, "notes": [note], "degraded": []}
            seeds, notes = self._seeds(query)
            if not seeds:
                on = rel.cfg.get("enabled", True)
                return {"query": query, "seeds": [], "results": [], "sessions": [], "retired": [], "statuses": {}, "relevance": {},
                        "nothing_found": True,
                        "relevance_filter": relevance.STATUS_ON if on else relevance.STATUS_OFF, "floors": rel.floors if on else {},
                        "notes": notes + ["no seeds found: try other words or narrow the question"],
                        "degraded": list(getattr(self, "_degraded", None) or [])}
            rank = self._ppr(seeds)
            wanted = [k for k in (kinds or ["fact", "doc", "session"]) if k in KINDS]
            prior = {"fact": 1.3, "session": 1.0, "doc": 0.8, "entity": 0.5}
            stems = getattr(self, "_stems", set())

            def prior_of(n: str) -> float:
                # the prior of a document is multiplied by the weight of its section (notes 1.0 … sources 0.4)
                p = prior.get(self._nodes[n]["kind"], 1.0)
                if self._nodes[n]["kind"] == "doc":
                    p *= self._section_weight(self._nodes[n].get("collection", ""))
                return p

            def final(n: str) -> float:
                text = self._nodes[n]["label"].lower()
                overlap = sum(1 for st in stems if st in text) / len(stems) if stems else 0.0
                return rank.get(n, 0.0) * prior_of(n) * (1.0 + overlap)

            scored = {n: final(n) for n, a in rank.items() if n not in seeds and a > 0 and self._nodes[n]["kind"] in wanted}
            # native order of both lists before any cut: the relevance floor works on the pool, then the cut
            # takes the survivors in this order (the next survivor takes a freed place). The keys are explicit — the weight
            # descending, then the identifier: equal weights never keep the order of a set or of a dict (determinism)
            seed_order = [n for n, _ in sorted(seeds.items(), key=lambda x: (-x[1], x[0]))]
            result_order = [n for _, n in sorted(((v, n) for n, v in scored.items()), reverse=True)]      # the score descending, then the identifier descending
            # the pool of the seeds under the quotas by kind (RERANK_FACT_QUOTA, RERANK_DOC_RESERVE): short facts found by one
            # word do not push the documents out of it; the graph list takes what is left of the request of the reranker
            seed_pool = _quota_pool(seed_order, lambda n: self._nodes[n]["kind"])
            pools = {"seeds": seed_pool, "results": result_order[:_graph_places(len(seed_pool))]}
            kinds = Counter(self._nodes[n]["kind"] for n in seed_pool)
            notes.append(f"reranker candidates: seeds {len(seed_pool)} (facts {kinds['fact']}, entities {kinds['entity']}, "
                         f"documents {kinds['doc']}, sessions {kinds['session']}), graph {len(pools['results'])}")
            texts = self._recall_texts([n for pool in pools.values() for n in pool if self._nodes[n]["kind"] != "entity"])
            if self._texts_error:      # the documents fell back to their titles: said aloud, the relevance and the status are by the title alone
                notes.append(f"document texts unavailable ({self._texts_error}) — relevance and status by the title alone")
            section_of = {c: name for name, colls in self._sections().items() for c in (colls if isinstance(colls, (list, tuple)) else [colls])}

            def section_of_node(n: str) -> str | None:
                # the section of a document: under a short question the documents of notes have the floor qmd_short
                return section_of.get(self._nodes[n].get("collection", "")) if self._nodes[n]["kind"] == "doc" else None

            # the status of a document is not its relevance (relevance.doc_status): a retired record leaves before the cut — it
            # takes no place, the next survivor takes the freed one — and the seeds and the results go out by the score of the
            # reranker, not in native order: otherwise the best score of the pool can fall behind the cap. The status is read
            # from the head of the document even when the reranker scored its chunk; a candidate stays with a mark.
            def node_path(n: str):
                return (self._nodes.get(n) or {}).get("path")

            def head_of(n: str) -> str:
                return (getattr(self, "_heads", None) or {}).get(n) or texts[n]

            st_of = {n: relevance.doc_status(head_of(n), node_path(n), getattr(rel, "markers", None))
                     for pool in pools.values() for n in pool if self._nodes[n]["kind"] == "doc"}

            expanded = (getattr(self, "_expanded", None) or (query, query))[1]
            sel = rel.apply(query, pools, lambda n: self._nodes[n]["kind"], lambda n: texts[n],
                            {"seeds": SEEDS_SHOWN, "results": limit, "sessions": limit if "session" in wanted else 0},
                            variants=[query, expanded] if expanded != query else None,   # the question and its expansion: the maximum
                            per_folder=self._cfg("per_folder"), path_of=lambda n: n,        # at most so many documents of one folder (doc:<collection>/<path>)
                            n_tokens=relevance.count_tokens(query), section=section_of_node,
                            skip=lambda n: st_of.get(n) == relevance.STATUS_RETIRED, by_score=True)
            note = sel.get("note") if isinstance(sel, dict) else None      # the note of a fallback of the reranker: among the notes of the recall, once
            if isinstance(note, str) and note and note not in notes:
                notes.append(note)
                if getattr(self, "_degraded", None) is None:
                    self._degraded = []
                self._degraded.append("relevance: " + note)              # another scale of scores and other floors: marked as a partial answer too
            top_all, ses_nodes, rel_scores = sel["results"], sel["sessions"], sel["relevance"]
            left = sel.get("skipped") or {}                                 # the retired records that would have passed the floor: their own list
            paths = self._paths(seeds, top_all + list(left.get("seeds", [])) + list(left.get("results", []))
                               + [n for n in ses_nodes if n not in seeds], max_depth=max(1, min(depth + 1, 5)))
            themes = [n for a, n in sorted(((a, n) for n, a in rank.items() if n.startswith("ent:")), reverse=True)[:6]]
            info = self._meta.get("info", {})

            seeds_kept, top = sel["seeds"], top_all                          # no retired record inside: they left before the cut
            statuses = {n: st_of[n] for n in seeds_kept + top + ses_nodes
                        if st_of.get(n) and st_of[n] != relevance.STATUS_RETIRED}
            retired = ([{"node": n, "score": round(seeds[n], 3), "kind": "doc", "via": "seeds", "path": paths.get(n, []),
                         "relevance": rel_scores.get(n)} for n in left.get("seeds", [])]
                       + [{"node": n, "score": round(scored[n], 4), "kind": "doc", "via": "graph", "path": paths.get(n, []),
                           "relevance": rel_scores.get(n)} for n in left.get("results", [])])
            found = any(self._nodes[n]["kind"] in ("fact", "doc") for n in seeds_kept + top)
            out = {
                "query": query, "rebuilt_now": built, "notes": notes,
                "nothing_found": not found, "relevance_filter": sel["status"], "floors": sel["floors"],
                "seeds": [(round(seeds[n], 3), n) for n in seeds_kept],
                "themes": [(round(rank[n], 4), n) for n in themes],
                "results": [{"node": n, "score": round(scored[n], 4), "kind": self._nodes[n]["kind"], "path": paths.get(n, []),
                             "relevance": rel_scores.get(n), **({"status": statuses[n]} if n in statuses else {})} for n in top],
                "retired": retired, "statuses": statuses,
                "sessions": [{"node": n, "score": round(seeds[n], 4) if n in seeds else round(scored[n], 4), "kind": "session",
                              "via": "seeds" if n in seeds else "graph", "path": paths.get(n, []),
                              "relevance": rel_scores.get(n)} for n in ses_nodes],
                "relevance": {n: rel_scores[n] for n in sel["seeds"] + list(left.get("seeds", [])) if n in rel_scores},
                "graph": {k: info.get(k) for k in ("facts", "entities", "docs", "sessions", "edges", "links", "built_at")},
                "degraded": list(getattr(self, "_degraded", None) or []),      # the channels that answered partly: the vector search off (documents without vectors)
            }
            if sel.get("warning"):
                out["warning"] = sel["warning"]
            return out

    def resolve(self, ref: str) -> str | None:
        """A node reference → a node id. Besides the ids themselves (fact:12, ent:<id>, doc:<coll>/<path>, ses:<id>)
        the short forms are accepted: ``fact 12`` / ``fact#12``, ``entity:Name`` / ``ent:Name`` (by label), ``session:<id>``, a path."""
        r = (ref or "").strip()
        cands = [r]
        m = re.fullmatch(r"(?i)fact\s*#?\s*(\d+)", r)
        if m:
            cands.append(f"fact:{m.group(1)}")
        m = re.fullmatch(r"(?i)session\s*:\s*(.+)", r)
        if m:
            cands.append(f"ses:{m.group(1)}")
        m = re.fullmatch(r"(?i)(?:ent|entity)\s*:\s*(.+)", r)
        if m:
            cands += [n for n in self._nodes if n.startswith("ent:") and self._nodes[n]["label"].lower() == m.group(1).lower()]
        if r:
            low = r.lower()
            cands += [n for n in self._nodes if n.lower() == low]
            if "/" in low:
                cands += [n for n in self._nodes if n.lower().startswith(low) or n.lower().endswith("/" + low)]
        return next((c for c in cands if c in self._nodes), None)

    def neighbors(self, node: str, limit: int = 20, relation: str | None = None) -> dict:
        self.ensure_fresh()
        with self._lock:
            nid = self.resolve(node)
            if not nid:
                return {"error": f"node not found: {node}"}
            rows = sorted(((d, rel, w) for d, rel, w in self._adj.get(nid, ()) if not relation or rel == relation), key=lambda x: -x[2])
            return {"node": nid, "description": self.describe(nid), "count": len(rows),
                    "neighbors": [{"node": d, "relation": rel, "weight": round(w, 3), "description": self.describe(d)} for d, rel, w in rows[:limit]]}

    def link(self, src: str, dst: str, relation: str, note: str = "", origin: str = "inferred") -> dict:
        self.ensure_fresh()
        relation = (relation or "").strip().lower()
        if relation not in RELATIONS:
            return {"error": f"relation must be one of: {', '.join(RELATIONS)}"}
        with self._lock:
            a, b = self.resolve(src), self.resolve(dst)
            if not a:
                return {"error": f"node not found: {src}"}
            if not b:
                return {"error": f"node not found: {dst}"}
            if a == b:
                return {"error": "a node cannot be linked to itself"}
            c = sqlite3.connect(self.p["graph_db"], timeout=10)
            try:
                cur = c.execute("insert or ignore into links (src, dst, relation, note, origin) values (?,?,?,?,?)",
                                (a, b, relation, note or "", origin if origin in ("said", "confirmed", "inferred") else "inferred"))
                c.commit()
                row = c.execute("select * from links where src=? and dst=? and relation=?", (a, b, relation)).fetchone()
            finally:
                c.close()
            self._load()
            return {"ok": True, "link_id": row[0], "src": a, "dst": b, "relation": relation, "duplicate": cur.rowcount == 0,
                    "src_description": self.describe(a), "dst_description": self.describe(b)}

    def unlink(self, link_id: int | None = None, src: str = "", dst: str = "", relation: str = "") -> dict:
        with self._lock:
            c = sqlite3.connect(self.p["graph_db"], timeout=10)
            try:
                if link_id is not None:
                    cur = c.execute("delete from links where link_id=?", (int(link_id),))
                else:
                    a, b = self.resolve(src), self.resolve(dst)
                    if not a or not b or not relation:
                        return {"error": "link_id or src, dst and relation are required"}
                    cur = c.execute("delete from links where src=? and dst=? and relation=?", (a, b, relation))
                c.commit()
                removed = cur.rowcount
            finally:
                c.close()
            self._load()
            return {"ok": True, "removed": removed}

    def stats(self) -> dict:
        with self._lock:
            info = dict(self._meta.get("info", {}))
            by_kind: dict[str, int] = {}
            rels: dict[str, int] = {}
            for n in self._nodes.values():
                by_kind[n["kind"]] = by_kind.get(n["kind"], 0) + 1
            for outs in self._adj.values():
                for _, rel, _w in outs:
                    rels[rel] = rels.get(rel, 0) + 1
            hubs = sorted(((len(v), n) for n, v in self._adj.items() if n.startswith("ent:")), reverse=True)[:8]
            pending = doclib.pending_docs(self.p["qmd_index"])    # read here, not from the stored info: qmd embed runs outside the graph
            return {**info, "stale": self.stale(), "rebuilding": self._rebuilding, "in_memory": by_kind,
                    "directed_edge_rows": rels, "explicit_links": self._links,
                    "docs_without_vectors": pending,     # qmd update without qmd embed: the vector search is off until it runs (refresh_index)
                    "top_entities": [(self._nodes[n]["label"], d // 2) for d, n in hubs if n in self._nodes], "version": VERSION}

    def refresh_index(self, timeout: int = doclib.REFRESH_TIMEOUT) -> dict:
        """``qmd update`` then at once ``qmd embed`` (limgraph.docs.refresh): after update alone the changed documents have no
        vectors and ``qmd vsearch`` answers code 1 to every question until embed runs. The job that updates the index calls it
        (``limgraph/__main__.py refresh``; the key of the embeddings goes to the qmd subprocesses as to every qmd call,
        limgraph.secrets.qmd_env). Before update the generator of the pieces of the chunked index runs
        (``limgraph.chunks.generate_all`` within ``doclib.refresh``): a switched collection is indexed from the pieces of its
        originals, so the changed originals get their pieces first; a failure of the generator is a value under ``chunks``, not
        an exception. The graph itself is not rebuilt here: the documents without vectors are in its fingerprint
        (``_fingerprints``), so the next recall finds it stale and rebuilds. Returns the result of limgraph.docs.refresh."""
        return doclib.refresh([str(self._cfg("qmd_cli", "qmd"))], self.p["qmd_index"], timeout, cloud=self._cfg("cloud"))


# ---------- text rendering ----------
def render_recall(r: dict, svc: Service) -> str:
    if r.get("error"):
        return f"Error: {r['error']}"
    lines = [f"Associative search: «{r['query']}»" + (" — the graph was rebuilt before the answer" if r.get("rebuilt_now") else "")]
    g = r.get("graph") or {}
    if g:
        lines.append(f"Graph: facts {g.get('facts')}, entities {g.get('entities')}, documents {g.get('docs')}, "
                     f"sessions {g.get('sessions')}; edges {g.get('edges')}, explicit links {g.get('links')}; built {g.get('built_at')}")
    status = r.get("relevance_filter")
    if status == relevance.STATUS_ON:
        floors = ", ".join(f"{FLOOR_LABEL.get(k, k)} {float(v):.2f}" for k, v in (r.get("floors") or {}).items())
        lines.append("Relevance floor (reranker): on" + (f"; floors: {floors}" if floors else ""))
    elif status == relevance.STATUS_UNAVAILABLE:
        lines.append(f"Relevance floor (reranker): UNAVAILABLE — output unfiltered. {r.get('warning') or ''}".rstrip())
    elif status == relevance.STATUS_OFF:
        lines.append("Relevance floor (reranker): off (relevance.json: enabled=false)")
    for mark in r.get("degraded") or []:      # a channel that answered partly (the vector search off, no embedder) — said aloud
        lines.append(f"WARNING (the search works partially): {mark}")
    if r.get("gate"):
        lines.append("\nNOT A QUESTION TO THE MEMORY: " + r["gate"])
    elif r.get("nothing_found"):
        lines.append("\nNOTHING FOUND: " + ("no fact or document passed the relevance floor." if status == relevance.STATUS_ON
                                            else "there is no fact or document on the question."))
    rel = r.get("relevance") or {}
    statuses = r.get("statuses") or {}
    lines.append(f"\nDirect hits ({len(r['seeds'])}):")
    if not r["seeds"]:
        lines.append("  none")
    for i, (s, n) in enumerate(r["seeds"], 1):
        v = rel.get(n)
        lines.append(f"  {i}. [{s:.2f}] {svc.describe(n)}" + (f" — relevance {v:.3f}" if v is not None else "")
                     + (" — candidate, unconfirmed" if n in statuses else ""))
    lines.append(f"\nRelated through the graph ({len(r['results'])}):")
    if not r["results"]:
        lines.append("  not found")
    for i, item in enumerate(r["results"], 1):
        v = item.get("relevance")
        lines.append(f"{i}. [{item['score']:.3f}] {svc.describe(item['node'])}" + (f" — relevance {v:.3f}" if v is not None else "")
                     + (" — candidate, unconfirmed" if item["node"] in statuses else ""))
        path = item.get("path") or []
        if len(path) > 1:
            hops = [svc.short(path[0][0])]
            for node, rel_name in path[1:]:
                if node.startswith("ent:") and node in svc._nodes:
                    hops.append(f"—[{svc._nodes[node]['label']}]→")
                else:
                    hops.append(f"—{REL_LABEL.get(rel_name, rel_name)}→")
            lines.append("   path: " + " ".join(hops))
    retired = r.get("retired") or []
    if retired:
        lines.append(f"\nRetired records ({len(retired)}) — not counted as a find:")
        for i, item in enumerate(retired, 1):
            v = item.get("relevance")
            lines.append(f"{i}. {svc.describe(item['node'])}" + (f" — relevance {v:.3f}" if v is not None else ""))
    sessions = r.get("sessions") or []
    if sessions:
        lines.append(f"\nSessions ({len(sessions)}) — for reference, not counted as a find:")
        for i, item in enumerate(sessions, 1):
            v = item.get("relevance")
            lines.append(f"{i}. [{item['score']:.3f}] {svc.describe(item['node'])}" + (f" — relevance {v:.3f}" if v is not None else ""))
    if r.get("themes"):
        lines.append("\nThemes: " + ", ".join(f"{svc._nodes[n]['label']} ({s:.3f})" for s, n in r["themes"]))
    if r.get("notes"):
        lines.append("Searched: " + ", ".join(r["notes"]))
    return "\n".join(lines)
