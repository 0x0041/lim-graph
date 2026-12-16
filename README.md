# lim-graph — associative memory

A Hermes Agent plugin (`kind: standalone`), tools `assoc_*`. Over three stores — facts, documents and session
transcripts — it builds a derived graph and answers "what is connected with X and why" with personalised PageRank.
The only part that is not rebuilt by itself is the table of explicit typed links `links`.

Standard library only (numpy is used when importable). Nothing here writes to the source stores.

## Where the graph comes from

| Node | Source (read-only) | How it is derived |
|---|---|---|
| `fact:<id>` | `memory_store.db` of the holographic fact store | text, date and origin from `facts` / `fact_versions` |
| `ent:<id>` | the same store | `entities` + `entity_aliases` (names and aliases) |
| `doc:<collection>/<path>` | the qmd index (`$XDG_CACHE_HOME/qmd/index.sqlite` by default) | the active documents of every collection |
| `ses:<id>` | `state.db` of Hermes | all sessions, text of the `user` / `assistant` messages only |

| Edge | Weight | Meaning |
|---|---|---|
| fact — entity | 1.0 | `fact_entities` |
| fact — fact `knn` | 0.2 + 0.5·cos | the top-4 neighbours by the `fact_embeddings` vectors, cos ≥ 0.58 |
| document / session — entity `mention` | 0.25 + 0.12·n ≤ 0.9 | up to 12 entities per node by the number of mentions (in sessions the user's words weigh twice); every entity keeps only its 12 strongest documents and 12 sessions |
| explicit link | 1.0 | the `links` table (see below) |

Nodes of degree > 40 are hubs: their edges are multiplied by (40 / degree)^1.5, so that a frequent entity or a
long journal does not flood the result. During the walk the weight of an edge is squared: a strong connection (an
entity, an explicit link) carries noticeably more flow than the dozens of weak mentions around it.

## How `assoc_recall` searches

1. Seeds: words (FTS5, exact terms; all words together weigh 0.8–1.0, one word 0.3–0.45), meaning (the
   query vector through the embeddings endpoint against the fact vectors, cos ≥ 0.6), entities named in the query
   (by names and aliases, 0.7), documents (`qmd search` per collection group of `doc_groups` — short notes before
   long journals; BM25: exact 0.6–0.45, by one word 0.25–0.15), sessions (FTS5 of the transcripts).
2. Personalised PageRank (damping 0.85, 30 iterations) from the seeds.
3. The result: a priority by kind (fact 1.3, session 1.0, document 0.8) × (1 + the share of the query words in the
   text of the node). Every result carries the shortest path from a seed with the edges labelled.

Answer: **Direct hits** (the content ones, with date and origin) → **Related through the graph** (with a path) →
Themes → how it searched. About 0.3 s per answer on a fresh graph; a rebuild takes 10–20 s.

**The status of a record is a property apart from its relevance** (`limgraph/relevance.py`: `doc_status`, applied
after the floor by one piece of code in every document path — `assoc_recall` and the qmd channel of the
measurement). A retired record — a retired marker in the title and the first 600 characters (case-insensitive) or
a path under a `removed/` directory — never enters the direct hits or the results and never makes a "found": it is
shown apart in "Retired records (not counted as a find)" with its relevance (the `retired` field in JSON). A
candidate stays in the results with the mark "candidate, unconfirmed" (`status: "candidate"`). The default
markers are English status lines, read case-insensitively: `Status:` followed by *retired*, *no longer
valid/applies/holds*, *removed*, *canceled/cancelled*, *withdrawn* or *revoked* marks a retired record; by
*candidate*, *unconfirmed*, *not confirmed* or *provisional* — a candidate. They are unverified defaults, not
measured on a corpus (the floors were measured on notes whose status lines followed another convention). The
marker lists are overridden in the same `relevance.json` of the `lim-graph` directory (keys `retired` and
`candidate` — lists of regular expressions; see `examples/relevance.json`).

The extraction of the document text (title + the first 600 characters from the qmd index, read-only) and the qmd
query are one module, `limgraph/docs.py`, shared by `assoc_recall` and the measurement.

## Explicit links — the only manual part

`assoc_link {src, dst, relation, note, origin}`; relation ∈ `used_for, depends_on, part_of, alternative_to,
caused_by, learned_from, same_as, related_to`. Set one when the user stated a relation or the assistant verified
one. Removal — `assoc_unlink`. They are kept in `<home>/lim-graph/graph.db` (`links`) and should reach the backup.

## Rebuild and staleness

On every call the fingerprint of the sources is compared (the number of facts, documents, messages, sessions and
links). Changed — a rebuild in the background, the answer goes by the previous graph; the first start or
`assoc_rebuild` — synchronously. In a live session the number of messages changes every turn, so the background
rebuild starts not more often than once in `rebuild_cooldown_sec` (300 s by default). Links to nodes that
disappeared are shown by `assoc_stats` as `dangling_links`.

## Installation

```
hermes plugins install 0x0041/lim-graph
```

Expected beside the plugin, by name, as separate software (not part of this repository):

- the **holographic** fact store — the Hermes memory provider whose `memory_store.db` (tables `facts`,
  `fact_versions`, `entities`, `entity_aliases`, `fact_entities`, `fact_embeddings`, `facts_fts`) is read;
- **qmd** — the local document index and search CLI (`qmd search … --format json`, `qmd status`), with its
  SQLite index and `index.yml`;
- optionally an OpenAI-compatible embeddings endpoint (Ollama with `embeddinggemma` on `127.0.0.1:11434` by
  default) — without it the meaning seeds are switched off, everything else works;
- optionally a reranker in the Cohere format (`127.0.0.1:8188/v1/rerank` by default) — without it the recall
  answers unfiltered with the status `unavailable` and a warning.

## Settings

`hermes config set plugins.entries.lim-graph.settings.<key> <value>`; the defaults are in `limgraph/core.py`
(`DEFAULTS`), a stub example of every key is in `examples/settings.yaml`.

| Key | Default | Meaning |
|---|---|---|
| `embedding_url`, `embedding_model` | `http://127.0.0.1:11434/v1/embeddings`, `embeddinggemma` | the meaning seeds |
| `knn_top`, `knn_min_cos` | 4, 0.58 | the vector neighbours of a fact |
| `doc_entities_top`, `session_entities_top`, `entity_doc_top` | 12, 12, 12 | mentions per node and the hub-side cap |
| `hub_degree`, `ppr_damping`, `ppr_iters` | 40, 0.85, 30 | the walk |
| `auto_rebuild`, `rebuild_cooldown_sec` | true, 300 | the background rebuild |
| `qmd_cli` | `qmd` | the qmd command |
| `doc_groups` | `[[notes, 0.6, 0.45, 5]]` | the document channel: `[collection, weight of the first hit, weight of the last hit, hits to ask for]`, in the order of priority |
| `doc_collections` | `["notes"]` | the collections of the qmd channel of the measurement |
| `note_collection` | `notes` | the collection where the `note:<stem>` expectations of the eval set live |
| `graph_db`, `facts_db`, `state_db`, `qmd_index`, `qmd_config` | empty | the store paths; empty means the default under `HERMES_HOME` (and `XDG_CACHE_HOME` / `XDG_CONFIG_HOME` for qmd) |

The relevance floor is configured apart, in `~/.hermes/lim-graph/relevance.json` (optional; a missing file means
the defaults, a wrong value is reported and the default kept): `seeds`, `graph`, `qmd`, `sessions` (floors 0..1),
`endpoint`, `enabled`, `retired` and `candidate` (marker lists).

Node references accepted by the tools and the CLI: `fact:12`, `fact#12`, `ent:<id>`, `entity:Name` (by label),
`doc:<collection>/<path>`, `session:<id>`, a path.

## What fails how

- No fact store, no qmd index, no `state.db`: the graph is built from what opens; an empty graph answers
  `the graph is empty: check the sources … and call assoc_rebuild`. A store that does not open is read as absent,
  nothing is written anywhere.
- qmd did not answer: the documents are left out of the seeds, the note `documents: qmd unavailable` is in the
  answer; in the measurement it is a broken run (exit code 2), not an empty result.
- The embeddings endpoint did not answer: the note `meaning search unavailable …`; in the measurement — exit code 2.
- The reranker did not answer: the candidates go out unfiltered in native order, `relevance_filter: unavailable`,
  `relevance: null`, a warning in the output and in the log; the measurement — exit code 2.
- The qmd index does not read during a recall: the documents fall back to their titles, the relevance and the
  status are by the title alone, said so in the notes.

Limitations, honestly:

- Edges are deterministic or explicit; there is no LLM extraction — on purpose, automatic extraction was the main
  source of garbage in a previous memory.
- Stemming and Russian morphology are not part of this edition: words are matched exactly (FTS5 terms in quotes),
  the stop-word list is English only, and the default status markers are English `Status:` lines — unverified
  defaults, not measured on a corpus. A collection that writes its status lines in another wording sets its own
  markers in `relevance.json`.
- The doctor's `services`, `integrity` and `backup` layers check companion scripts of the stack this plugin grew
  in (`JOBS_SCRIPT`, `INTEGRITY_SCRIPT`, the backup log); when a script is absent the layer reports it — «not
  checked» with an explicit `--home`, a FAIL in a default run. A stack without them runs the doctor with
  `--layers` without these three.
- The review gate's core list is a list in code (`CORE_DIRS`, `CORE_FILES` of `limgraph/review.py`): a companion
  stack adds its directories and entry points there.

## Maintenance CLI

```
python3 limgraph/__main__.py recall  "<query>" --limit 6
python3 limgraph/__main__.py neighbors entity:Name
python3 limgraph/__main__.py stats
python3 limgraph/__main__.py rebuild
```

Document search with the same floor — `scripts/lim-docs "<query>" [-c <collection>] [-n 5] [--json]`: qmd candidates (BM25) scored by the local reranker, everything below the document floor dropped, retired notes shown separately and never counted as a hit. The script loads `limgraph` from the plugin root, so keep it at `scripts/` of the plugin; the search tool is `qmd` (`LIM_QMD_CLI` overrides the command).

## Review gate

`python3 limgraph/review.py <command>` — the registry "which file, with which sha256, seen by whom" in
`<home>/lim-graph/reviewed.json`; the core is `CORE_DIRS` + `CORE_FILES`.

| Command | What it does |
|---|---|
| `begin` | takes the baseline (copies and hashes) into `<home>/lim-graph/baseline/<time>/`; a repeated `begin` switches the current baseline |
| `diff [--out <file>]` | for the reviewer: a diff of the changed files only and the sha256 of each; configs — by hash only; `eval/baseline.json` — as data: only the changes of the sets `misses` / `false_positives` / `replay_misses` and the number of questions |
| `done --expect <sha256>[,…] --reviewer <id>` | accepts the edit: the hashes are compared with the disk now; a difference — a refusal, the registry is not written |
| `adopt --expect <sha256>[,…] --reviewer <id>` | loads a state: only the files whose hash on disk equals a claimed one enter the registry |
| `adopt --note <text>` | the same without a review (reviewer `bootstrap`, "loading without a review") — only while the registry is empty |
| `status [--json]` | unreviewed edits: changed after the review, without a record; a changed measurement reference — a warning; a core file that disappeared from the disk outside `begin → diff` — «deleted» and code 1 (registry records outside the core list are a separate line, the code is not changed) |

Both forms of `adopt` refuse with an active baseline that has an unaccepted diff, print the accepted files with
their hashes and save the act of loading `<home>/lim-graph/reviewed-bootstrap-<time>.txt`. Exit codes: `0` — done;
`1` — refused or (for `status`) there are unreviewed edits; `2` — the tool cannot work. The registry does not
replace an integrity manifest and has to reach the backup.

## Doctor

`python3 limgraph/doctor.py [--quick] [--layers db,vectors,…] [--json]` — the memory stack in one run: databases,
vectors, services, qmd, the graph, the measurement, provenance, the review, integrity, backup, negative probes,
the task board → a report in `<home>/logs/doctor/<time>.md` and a line in `<home>/logs/doctor.log`. Exit code:
`0` — green, `1` — there is a FAIL, `2` — the doctor itself could not pass. What the doctor cannot see from a
foreign process (the live `session_search`, the state of the gateway) is marked «not checked». In `--quick` the
graph is not opened at all (`core.Service()` would open `graph.db` for writing) — the `graph` layer is «not
checked», it is checked in the full run only. A difference between the measurement report and `baseline.json`
(the code or the time of the run) is a FAIL: the measurement was cut short or the report was edited, repeat
`eval.sh`.

The `board` layer (works in `--quick` as well): the base of the embedded kanban is in place — the path is counted
as Hermes itself does: the root from `HERMES_KANBAN_HOME`, else the root of the home (for a profile
`<root>/profiles/<name>` that is `<root>` — the board is shared by the profiles), else `~/.hermes`; the file —
`HERMES_KANBAN_DB`, else `<root>/kanban.db`; it opens read-only (`quick_check`, the `tasks` table) and enters the
last snapshot `<home>/state-snapshots/` (the file under the same name as the base; the snapshots are collected by
`hermes backup --quick`); for reference — the cards in total and by status. No snapshots — «not checked». For a
profile (`--home <root>/profiles/<name>`) the base is the root's one, while the snapshot is looked up in the
`state-snapshots/` of the profile itself, so `board_backup` shows FAIL — run the doctor on the root home.

## Measurement

`sh eval/eval.sh [--replay N] [--json]` — the question set (`questions.tsv`: id, question, expectation, comment,
type), the negative questions (`negatives.tsv`: about what the memory does not hold, and greetings; the norm —
0 false) and, with `--replay N`, a replay of the real user turns (`replay.py`, `state.db` read-only). The set is
the data of the memory it measures: the shipped `questions.tsv` and `negatives.tsv` hold only the column comments,
write your own (`build_questions.py` builds a set from an older one and a notes directory). When you change
weights, thresholds or logic — run it before and after.

| Exit code | Meaning |
|---|---|
| `0` | passed |
| `1` | regression: a new miss, a false positive, a replay failure, an added known miss |
| `2` | broken measurement: a channel fell, qmd returned an error or nothing, the reranker did not answer (also only on the batch of the recall — "recall without the floor"), a base did not open, fewer questions than in `baseline.json`, known misses above a third |

- A question with `known miss` in the comment is not counted; a share above a third — code 2, the set has burned
  out. A qmd error is not an empty result but code 2.
- `baseline.json` — the reference: the miss and false-positive sets of the previous run (rewritten only by a
  passing run — a regression does not dissolve by re-running), the known misses, the history of runs. The report is
  always `eval/eval-report.md`.
- `--json` prints the result machine-readable. The `recall` layer of the doctor reads the time and the code of the
  last run from the report.
- `LIM_PY` — another interpreter (the one of the Hermes environment has numpy), `LIM_QMD_CLI` — another qmd command.

## Tests

Standard library only, on temporary homes — the real `~/.hermes` is neither read nor written. Two sets, each from
its own directory (`test_eval.py` lives in `eval/`, not in `tests/`):

```sh
cd tests && python3 -m unittest test_relevance test_review test_doctor
cd eval && python3 -m unittest test_eval
```

## What is not here

LLM extraction of edges — on purpose: automatic extraction was the main source of garbage in a previous memory.
Connections are either deterministic or set explicitly.
