# lim-graph — associative memory

A Hermes Agent plugin (`kind: standalone`), tools `assoc_*`. Over three stores — facts, documents and session
transcripts — it builds a derived graph and answers "what is connected with X and why" with personalised PageRank.
Around the graph there is a retrieval path of its own: routing of the question by its type, word and vector search, a
reranker with a relevance floor, and the status of every record.

Standard library only (numpy is used when importable), Python 3.9+, macOS or Linux. The source stores are only read. The
only part that is not rebuilt by itself is the table of explicit links.

> **The cloud is off until you turn it on.** With the setting `cloud: true` and a key, the texts of your questions, facts,
> document fragments and session messages go to a third party: OpenRouter and the provider behind it. Until then no key is
> read and no cloud service is called, even when Hermes already holds `OPENROUTER_API_KEY`. See
> [Cloud and privacy](#cloud-and-privacy) for what is sent.

## Where the graph comes from

| Node | Source (read-only) | How it is derived |
|---|---|---|
| `fact:<id>` | `memory_store.db` of the holographic fact store | text, date and origin from `facts` / `fact_versions`; current versions only |
| `ent:<id>` | the same store | `entities` + `entity_aliases` (names and aliases) |
| `doc:<collection>/<path>` | the qmd index (`$XDG_CACHE_HOME/qmd/index.sqlite` by default) | the active documents of every collection; one node per original when the index is [cut into pieces](#cutting-documents-before-indexing) |
| `ses:<id>` | `state.db` of Hermes | all sessions, text of the `user` / `assistant` messages only |

| Edge | Weight | Meaning |
|---|---|---|
| fact — entity | 1.0 | `fact_entities` |
| fact — fact `knn` | 0.2 + 0.5·cos | the nearest `knn_top` neighbours by the vectors of the facts, cos ≥ `knn_min_cos` |
| document / session — entity `mention` | 0.25 + 0.12·n ≤ 0.9 | up to 12 entities per node by the number of mentions (in sessions the user's words weigh twice); every entity keeps only its 12 strongest documents and 12 sessions |
| explicit link | 1.0 | the `links` table |

Nodes of degree > 40 are hubs: their edges are multiplied by (40 / degree)^1.5, so that a frequent entity or a long
journal does not flood the result. During the walk the weight of an edge is squared: a strong connection carries
noticeably more flow than the dozens of weak mentions around it.

## How a question is answered

1. **The gate.** A text that is not a question to the memory starts no search at all: a greeting, thanks, a command, a
   question about the outside world (weather, a recipe, an exchange rate…) or a request for advice, the last two only
   when nothing in it refers to you, to the assistant or to its own system. The answer is empty with the note
   `not a question to the memory (<reason>)`. The English word lists are starting points.
   `own_words` names the words of your installation that always make a text a question; `gate: false` turns the rule off.
2. **The route.** The question gets one of eight types by its trigger words, checked in this order; the type decides
   which sections of the memory are searched. No type, or three and more — `unclear`, a wide route on purpose.

   | Type | Sections, in order |
   |---|---|
   | `time` | notes, journal, tasks, system, facts |
   | `decision` | notes, tasks, facts, journal |
   | `preference` | notes, facts, library |
   | `documentation` | sources, research, system |
   | `research` | research, notes, tasks, journal |
   | `how it works` | system, notes, research, tasks |
   | `environment` | system, notes, tasks, journal, facts |
   | `fact` (needs a known entity in the question) | facts, notes, library, owner |
   | `unclear` | notes, facts, system, tasks, journal, research, owner |

   The table is data: the setting `routes` replaces it. `archive` is in no route.
3. **The expanded question.** Aliases of the entities met in the question and the `synonyms` are added: they are searched
   as words, go into the vector query, and the reranker scores both variants of the question. The built-in dictionary is
   two neutral examples; add your own.
4. **Candidates.** Facts: words (FTS5 with a light English stemming), near meaning (cos ≥ 0.6) and a paraphrase channel
   (the best `knn_para_top` facts from `knn_para_min_cos`). Documents: `qmd search` with the whole expression and with
   every word alone in every collection of the route, joined with `qmd vsearch`. Sessions: FTS5 of the transcripts. Then
   personalised PageRank from these seeds.
5. **The pool.** The reranker gets one request of at most 40 texts per variant of the question (long texts are split into
   more requests). Short facts score high by words and would crowd the documents out, so the pool has quotas: 12 facts and
   entities, 20 places in all, up to 14 more documents from behind the cut, and at least 6 places for what the graph
   brought.
6. **The floor.** Everything the reranker scores under the floor of its kind is dropped. A long document is judged by the
   chunk that holds the hit, not by its head. What survives goes out by the score.
7. **The status.** See below.

The output: **Direct hits** (with date and origin) → **Related through the graph** (each with the path that led to it) →
Themes → Retired records and Sessions, both for reference → how it searched.

### Status of a record

The status is a property apart from the relevance, and one piece of code applies it on every document path. A retired
record — a retired marker in the title or the first 600 characters, or a path under a `removed/` directory — never enters
the hits and never makes a "found": it is shown apart. A candidate stays with the mark "candidate, unconfirmed".

The default markers are English status lines, read case-insensitively: `Status:` followed by *retired*, *no longer
valid/applies/holds/in force*, *removed*, *canceled/cancelled*, *withdrawn* or *revoked*; and by *candidate*,
*unconfirmed*, *not confirmed* or *provisional*. Set your own with the keys `retired`
and `candidate` (lists of regular expressions).

## Sections of the memory

A section is a name of the route; a collection is a qmd collection. By default the names are the same: `notes`, `tasks`,
`system`, `journal`, `research`, `library`, `owner` (the owner's own notes), `archive`, `sources` (raw documents of other
people). You need not have all of them: a collection the index does not hold is skipped, and when none of the route is
there the answer says so. Map your own layout in `relevance.json`:

```json
{ "sections": { "notes": ["decisions", "minutes"], "system": "wiki" } }
```

This replaces the whole table, for the recall, the measurement and the document lookup alike.

## Cloud and privacy

The cloud is a consent, not a side effect of a key. One setting decides, and it is `false` by default:

```sh
hermes config set plugins.entries.lim-graph.settings.cloud true     # in Hermes
LIM_GRAPH_CLOUD=1 python3 limgraph/__main__.py recall "<question>"  # a command outside Hermes
```

While it is off, the plugin reads no key, calls no cloud service and does not start the adapter for qmd; the key is also
removed from the environment of every `qmd` command it runs. This holds for the recall, the rebuild, `reembed`, `refresh`,
`lim-docs`, the doctor, the measurement and the calibrations. A command outside Hermes takes the setting from the file of
`LIM_GRAPH_SETTINGS`, else from the variable; the scripts of `eval/` know the variable only.

Embeddings and reranking are decided apart:

| | Embeddings (search by meaning) | Reranker (relevance floor) |
|---|---|---|
| **Cloud** — `cloud` is on and a key is found | `qwen/qwen3-embedding-8b` through OpenRouter | `mongodb/rerank-3` through OpenRouter |
| **Local** — you name a service | `embedding_url` / `fallback_embedding_url`, OpenAI-compatible | `endpoint` / `rerank.fallback_endpoint`, Cohere format |
| **Neither** | word search only, said in the notes | output unfiltered, marked `unavailable` |

No local service is set by default, and none is called until you name it. An address you name yourself is called whatever
`cloud` says: name only services you trust. With `cloud` on and no key nothing is sent, and the warning of the reranker names the missing key.

**What leaves the machine when the cloud is on:**

- on every recall and document lookup — the question with its expansion, and the text of every candidate: facts, document
  fragments of up to 8 000 characters, the title of a session with the beginning of its first message;
- on `reembed` — the text of **every** current fact. You start it by hand; a rebuild never starts it, but once it has run,
  every rebuild sends the new and changed facts;
- on `qmd embed` through the embeddings adapter — the text of **every** document qmd indexes. This happens only if you
  point qmd at the adapter;
- on a measurement or a calibration — the questions of your set and the candidate texts.

What the provider keeps is a matter of its policy, not of this plugin. If your memory holds something that must not leave
the machine, leave `cloud` off.

**One half only.** With `cloud` on, an empty `api_key_env` turns off the cloud embeddings and the adapter, and
`{"rerank": {"model": ""}}` in `relevance.json` turns off the cloud reranker.

**Outside this switch** are two things you set up yourself: `scripts/rerank-proxy.py`, which sends what it is given as long
as it runs, and a remote embedder in the config of qmd under a key of another name.

**The key** is read from the environment, else from the environment file of Hermes. It is sent only to an https address, or
over plain http to this machine and to a private network; a redirect is never followed, and the key is never logged or
written.

## When something does not answer

An output nobody checked is never presented as a checked one.

| What failed | What you get |
|---|---|
| no embedder is configured, or none answers | word search; the note `meaning search unavailable: …`; the field `degraded` and the line `WARNING (the search works partially)` |
| the cloud embedder fails, a local one is set | one more try, then the local vectors with a note: the two scales are never mixed; the cloud is left alone for a minute |
| no reranker is configured, or none answers | candidates unfiltered in native order, `relevance_filter: unavailable`, `relevance: null`, a warning |
| the cloud reranker fails, a local one is set | the local one filters by its own floors; a note, and `degraded` |
| documents have no vectors yet | `vector search is off: N documents without vectors …`; word search goes on |
| `qmd` does not answer | documents are left out, the note `documents: qmd unavailable` |
| the qmd index does not read | relevance and status by the title alone, said in the notes |
| a store is absent | the graph is built from what opens; an empty graph says which sources to check |

## Floors and thresholds: calibrate them

The defaults are starting points; calibrate on your own data. The scale of a reranker or of an embedder depends on the model
and on the language of your memory, so a value that suits one memory may drop the right answers of another or let noise through.
Collect questions with known answers, and questions the memory cannot answer, then take the lowest floor that lets nothing
through on the second set. The two rerankers score differently, so there are two sets of floors: the top-level keys for
the local one and `floors_cloud` for the cloud one. The active set belongs to the reranker that actually answered.
`eval/calibrate_rerank.py` and `eval/calibrate_facts.py` help with it.

## Cutting documents before indexing

Optional. qmd cuts a document by a number of characters, often in the middle of a sentence. `limgraph/chunks.py` cuts it
where a thought ends: at sentences, paragraphs, headings, list items, rows of a table and whole code blocks, into pieces of
800–1 800 characters. The limit is soft: a whole element longer than that is kept together.

The pieces are copies under `~/.hermes/lim-graph/chunks/` (or `$LIM_CHUNKS_ROOT`); your documents are not touched. qmd
indexes the pieces, and every search still answers with the original: the pieces of one document fold into one hit, the
reranker reads the best piece, the graph has one node per original. Sections titled `Turn log` give no pieces: automatic
verbatim excerpts would answer questions by quoting them.

```sh
python3 bin/qmd-chunks.py init notes tasks   # the manifest of the originals, from your index.yml
python3 bin/qmd-chunks.py switch             # points these collections at the pieces; a copy of index.yml is kept
python3 bin/qmd-chunks.py generate           # the first cut; later qmd update runs it by a hook
python3 limgraph/__main__.py refresh         # qmd update, then qmd embed
```

`switch` edits the config of qmd: read the difference before the refresh. Raw logs without sentences gain nothing from it;
leave such collections out.

**The rule of a fresh index: `qmd update` is always followed by `qmd embed`.** `qmd update` rehashes a changed file, and
until `qmd embed` runs a single document without a vector makes qmd refuse every vector query.

## Adapters

Two loopback adapters for programs that cannot call the cloud themselves. Both listen on 127.0.0.1 only and have no
authorization of their own: **any local process may use them at the cost of your key**, and the texts they forward leave
the machine.

**Embeddings for qmd** — `limgraph/embed_proxy.py`, started by the plugin on port 8199 when `cloud` is on and the key is
there (setting `embed_proxy: false` — never). qmd compares the `model` field of an answer with the id in its config, while the router
answers with the name its provider uses; the adapter puts the asked id back. It also splits big batches so that an answer
fits the 30 seconds qmd waits.

The router behind the key picks a provider for every call. Providers may serve the same model with another precision, so
one text gets slightly different vectors, and a question is then compared with an index made elsewhere. Name one provider in
`embed_provider_order` for stable vectors: only the first name is used, without a fallback, for the adapter and the recall
alike. The price is that a failure of that provider is a failure of the embeddings. The default is empty: the router
chooses. Set it before the first `reembed` and `qmd embed`, or make the vectors again after a change.

In `index.yml` of qmd:

```yaml
models:
  embed: "http://127.0.0.1:8199/v1#qwen/qwen3-embedding-8b"
  embedOptions: { dimensions: 4096, revision: "cloud-1" }
```

**Rerank for keyless clients** — `scripts/rerank-proxy.py`, a separate process that you start. The plugin itself does not
need it. It gives any client of the Cohere format an address without a key:

```sh
python3 scripts/rerank-proxy.py            # http://127.0.0.1:8189/v1/rerank, GET /health
```

| Option | Variable | Default |
|---|---|---|
| `--port` | `RERANK_PROXY_PORT` | `8189` |
| `--upstream` | `RERANK_PROXY_UPSTREAM` | `https://openrouter.ai/api/v1/rerank` |
| `--model` | `RERANK_PROXY_MODEL` | `mongodb/rerank-3` |
| `--key-env` — the *name* of the variable | `RERANK_PROXY_KEY_ENV` | `OPENROUTER_API_KEY` |
| `--env-file` — read when the environment has no such variable | `RERANK_PROXY_ENV_FILE` | `$HERMES_HOME/.env` |

It refuses a request with an `Origin` header or a foreign `Host` (a web page must not spend your key), a body over 1 MiB,
an upstream that is neither https nor loopback, and redirects. Neither the key nor the texts reach its log or its errors.

## Installation

```sh
hermes plugins install 0x0041/lim-graph
```

Expected beside the plugin, as separate software:

- the **holographic** fact store — the Hermes memory provider whose `memory_store.db` is read;
- **qmd** — the local document index and search CLI, with its SQLite index and `index.yml`; written against the behaviour
  of qmd 2.9;
- an embedder and a reranker, cloud or local, both optional.

With `cloud` on and the key in place, run `python3 limgraph/__main__.py reembed` once: until then the facts have no cloud vectors
and the notes say `fact vectors (<model>) are not built: run reembed`.

## Settings

`hermes config set plugins.entries.lim-graph.settings.<key> <value>`. The defaults are `DEFAULTS` in `limgraph/core.py`;
every key with a stub value is in `examples/settings.yaml`.

| Key | Default | Meaning |
|---|---|---|
| `cloud` | false | the consent to send texts to the cloud; while it is off no key is read. `LIM_GRAPH_CLOUD=1` outside Hermes |
| `api_key_env` | `OPENROUTER_API_KEY` | the variable of the cloud key; empty — no cloud embeddings |
| `cloud_embedding_url`, `cloud_embedding_model`, `cloud_embedding_dim` | OpenRouter, `qwen/qwen3-embedding-8b`, 4096 | the cloud embedder |
| `embedding_url`, `embedding_model`, `embedding_dim` | empty | an explicit local embedder: when set, the cloud is not asked for embeddings |
| `fallback_embedding_url`, `fallback_embedding_model`, `fallback_embedding_dim` | empty | a local embedder behind the cloud, or instead of it when the cloud is off or has no key |
| `embed_proxy`, `embed_proxy_port`, `embed_proxy_concurrency` | on with `cloud` and a key, 8199, 24 | the adapter for qmd |
| `embed_provider_order` | `[]` | the router chooses the provider; one name pins it for stable vectors ([Adapters](#adapters)) |
| `knn_top`, `knn_min_cos` | 4, 0.58 | the vector neighbours of a fact |
| `knn_para_top`, `knn_para_min_cos` | 3, 0.40 | the paraphrase channel; a top of 0 turns it off |
| `sections`, `routes` | empty | your own layout (for the recall only; `relevance.json` serves every path) and your own routes |
| `section_weights` | notes 1.0 … archive 0.4 | the weight of a document in the graph results by its section |
| `synonyms` | empty | `{term: [spellings]}` over those of `relevance.json`, for the recall only |
| `vector_k`, `vector_routes` | 10, all | documents of the vector search (0 — off) and the types that use it |
| `per_folder` | 2 | documents of one folder in the results; 0 — no limit |
| `doc_entities_top`, `session_entities_top`, `entity_doc_top` | 12, 12, 12 | mentions per node and the hub-side cap |
| `hub_degree`, `ppr_damping`, `ppr_iters` | 40, 0.85, 30 | the walk |
| `auto_rebuild`, `rebuild_cooldown_sec` | true, 300 | the background rebuild |
| `qmd_cli` | `qmd` | the qmd command |
| `doc_groups` | empty | the key of version 0.1: its collections are searched in its order whatever the route, unless `sections` is set; the weights are accepted and no longer used |
| `note_collection` | `notes` | where the doctor and the `note:<stem>` expectations of a question set look |
| `graph_db`, `facts_db`, `state_db`, `qmd_index`, `qmd_config` | empty | the store paths; empty — the default under `HERMES_HOME`, `XDG_CACHE_HOME`, `XDG_CONFIG_HOME` |

The filter is configured apart, in `~/.hermes/lim-graph/relevance.json` (optional, see `examples/relevance.json`). A wrong
value is reported and its default kept.

| Key | Default | Meaning |
|---|---|---|
| `seeds`, `graph`, `qmd`, `sessions`, `qmd_short` | 0.02, 0.03, 0.30, 0.30, 0.25 | the floors: facts, graph neighbours, documents, sessions, notes under a short question |
| `floors_cloud` | the same values | the floors of the cloud reranker |
| `rerank` | OpenRouter, `mongodb/rerank-3` | `endpoint`, `model` (empty — no cloud), `api_key_env`, `timeout`, `fallback_endpoint` |
| `endpoint` | empty | a local reranker in the Cohere format |
| `enabled` | true | the whole filter |
| `short_max_tokens`, `per_folder` | 3, 2 | the length of a short question; documents of one folder |
| `sections`, `chunk_sections`, `synonyms` | see above | the layout; the sections whose long documents are read by the chunk; the dictionary |
| `gate`, `own_words` | true, `[]` | the gate |
| `retired`, `candidate` | English status lines | the markers |

**Changed since 0.1.** The cloud needs `cloud: true`. `embedding_url` no longer points at a local service by default, and neither does `endpoint`: if you
relied on those defaults, name the services yourself. The setting `doc_collections` is gone.

## Command line

```sh
python3 limgraph/__main__.py recall "<question>" --limit 6
python3 limgraph/__main__.py neighbors entity:Name
python3 limgraph/__main__.py rebuild            # or reembed, refresh, stats, link, unlink
scripts/lim-docs "<query>" [-c <collection>] [-n 5] [--json]
```

A command line does not see the plugin settings of Hermes. Name a JSON file with the same keys in `LIM_GRAPH_SETTINGS`.

`lim-docs` searches documents by words with the same floor and the same statuses. Its exit codes: `0` — done, "nothing
found" included; `2` — qmd failed; `3` — nobody filtered the output. `LIM_QMD_CLI` names another qmd command.

Node references: `fact:12`, `fact#12`, `ent:<id>`, `entity:Name`, `doc:<collection>/<path>`, `session:<id>`.

## Explicit links

`assoc_link {src, dst, relation, note, origin}`; relation ∈ `used_for, depends_on, part_of, alternative_to, caused_by,
learned_from, same_as, related_to`. Set one when the user stated a relation or the assistant verified one; remove it with
`assoc_unlink`. They live in `~/.hermes/lim-graph/graph.db` (`links`) and cannot be derived again: back this file up.

## Rebuild and staleness

Every call compares the fingerprint of the sources: the number of facts, documents, documents without vectors, messages,
sessions and links. When it changed, the graph is rebuilt in the background and the answer comes from the previous one; the
first start and `assoc_rebuild` are synchronous. The background rebuild runs at most once in `rebuild_cooldown_sec`. Links
to nodes that disappeared are shown by `assoc_stats` as `dangling_links`.

The same question gives the same pool and the same order under the same answers of the services. The answers of a cloud
model themselves may differ slightly between two runs, so a candidate right at a threshold may come and go.

## Review gate

`python3 limgraph/review.py <command>` — the registry "which file, with which sha256, seen by whom" in
`<home>/lim-graph/reviewed.json`; the core is `CORE_DIRS` + `CORE_FILES`, lists in the code: a companion stack adds its
directories and entry points there.

| Command | What it does |
|---|---|
| `begin` | takes the baseline (copies and hashes) into `<home>/lim-graph/baseline/<time>/`; a repeated `begin` switches the current baseline |
| `diff [--out <file>]` | for the reviewer: a diff of the changed files and the sha256 of each; configs by hash only; `eval/baseline.json` as data |
| `done --expect <sha256>[,…] --reviewer <id>` | accepts the edit when the hashes still match the disk; a difference — a refusal, the registry is not written |
| `adopt --expect <sha256>[,…] --reviewer <id>` | loads a state: only the files whose hash equals a claimed one |
| `adopt --note <text>` | the same without a review, only while the registry is empty |
| `status [--json]` | unreviewed edits: changed after the review, without a record; a core file deleted outside `begin → diff` |

Both forms of `adopt` refuse with an active baseline that has an unaccepted diff. Exit codes: `0` — done; `1` — refused, or
there are unreviewed edits; `2` — the tool cannot work. The registry does not replace an integrity manifest; back it up.

## Doctor

`python3 limgraph/doctor.py [--quick] [--layers db,vectors,…] [--json]` checks the memory stack in one run and writes a
report to `<home>/logs/doctor/`. Exit code: `0` — green, `1` — there is a FAIL, `2` — the doctor itself could not pass.
What cannot be seen from a foreign process is marked «not checked», never «ok».

- `services`: a local service that is configured is asked; a cloud one is only named, without a paid call; none at all is a
  WARN.
- The full mode runs three probe questions through the working recall, so with the cloud on it does call the cloud.
- `--quick` does not open the graph.
- `board` reads the database of the embedded kanban and looks for it in the last state snapshot. For a profile the board is
  the one of the root home: run the doctor there.
- `services`, `integrity` and `backup` also check companion scripts that are not in this repository. Without them, run the
  doctor with `--layers` and leave these three out.

## Measurement

A memory that always returns something looks fine until you ask it questions with known answers. `eval/` does that:
a set of questions with the records that must come back, a set of questions the memory cannot answer, one report and
an exit code. Run it before and after every change of weights, thresholds, models or logic.

### Try it first: the demonstration

```sh
python3 eval/demo/run.py
```

One command, no network, no keys, a minute or two. It builds a temporary Hermes home for a lighthouse crew that never
existed (20 current facts, 15 short notes, 3 sessions), asks 30 questions and 12 questions without an answer, prints
the report and removes everything. Your own Hermes home and your own qmd index are neither read nor written.

**It is not evidence of quality.** It shows that the mechanism runs and how to read its report. The questions were
made up together with the notes, the set is small, and the services are stand-ins, named in the output:

- the embeddings and the reranker are stubs on `127.0.0.1` that compare words, not meaning (`eval/demo/stubs.py`);
- the word search is your installed qmd over a temporary index; without qmd, or with `--stub-qmd`, it is a stub too;
- the vector search of qmd is always a stub: the real one would download models.

| Option | What it adds |
|---|---|
| `--calibrate` | both calibrations (below) on the same memory |
| `--show-regression` | removes one note and measures again: a new miss, exit code `1` |
| `--report FILE` | keeps the full report with a row for every question |

The demonstration has misses, and they are left in on purpose. The output says why each of them happened: a right fact
below the floor, a document in a section the route did not search, a paraphrase without a shared word.

### Your own memory

`eval/questions.tsv` and `eval/negatives.tsv` ship empty, with the column names only: a set describes the memory it
measures, so nobody else can write yours. `eval/demo/*.tsv` are examples of both. Tab-separated columns:

| File | Columns |
|---|---|
| `questions.tsv` | id, question, expectation, comment, type (`fact`, `temporal`, `updated`, `preference`, `decision`, `environment`) |
| `negatives.tsv` | id, question, forbidden records (may be empty), comment, `no-answer` |

An expectation is `fact:<id>`, `note:<file name without .md>` (a document of the section `notes`) or
`doc:<collection>/<path>`; several are separated by `;`. Write the questions the way you would really ask them, not in
the words of the record. A negative with a forbidden list is false only when one of those records comes back (a
retired note must stay retired); without a list, any fact or document is false.

```sh
export LIM_EVAL_EMBEDDING_URL=http://127.0.0.1:11434/v1/embeddings   # your local embedder and its model;
export LIM_EVAL_EMBEDDING_MODEL=<model>                              # leave both out and set LIM_GRAPH_CLOUD=1 for the cloud pair
sh eval/eval.sh [--replay N] [--json]
```

The measurement runs in its own process and does not read the plugin settings, hence the two variables. The reranker,
the floors, the sections and the synonyms come from `~/.hermes/lim-graph/relevance.json`, as in the recall. An embedder
and a reranker are required: without either the run is broken (code `2`), because an unfiltered recall is not the thing
being measured.

| Variable | Meaning |
|---|---|
| `LIM_EVAL_WORKERS` | questions measured at once: 6 by default, `1` — one after another. The results are the same |
| `LIM_PY` | another interpreter for `eval.sh` |
| `LIM_QMD_CLI` | another qmd command |

On macOS the system Python (`/usr/bin/python3`) may fail with `unable to open database file` on a real qmd index: its
SQLite does not open a WAL database read-only while no other process has it open. Use another Python through `LIM_PY`.

`--replay N` also replays up to N real turns: for a fact recorded in a session, what the user had said before the
recording is the query, and the fact must come back. The report holds ids and counts, never the text of a turn.

### Reading the report

| Line | What it is |
|---|---|
| `assoc_seeds` | direct hits of `assoc_recall` |
| `assoc_all` | direct hits and what the graph added |
| `qmd` | the document search over all questions — also those about facts, which no document can answer |
| `the document channel over the documentary questions` | the same channel over the questions that expect a document: the fair number |
| `bm25` | the word search alone, without vectors and the reranker: what the rest of the pipeline has to beat. For reference, never a regression |

- `hit@5` — at least one expected record is in the top five; `recall_all@5` — all of them are.
- `±X pp` — half of the 95% interval of a share. With 30 questions it is often above 10 points: a smaller change is
  not an improvement and not a loss. At 0% and 100% the formula gives 0, which is not certainty.
- **Known misses** — questions with `known miss` in the comment are counted apart. More than a third of the set is
  code `2`: such a set no longer measures anything.
- **Degraded** — questions on which a channel answered only partly (the vector search was off, a fallback model
  answered). The run is valid, but its numbers do not compare with a run without them.
- **Misses by section** (full report) — where a missed question was searched and what came back instead.

The full report is `eval/eval-report.md`; the doctor reads the time and the code of the last run from it.

### Exit codes

| Code | Meaning |
|---|---|
| `0` | passed |
| `1` | regression: a new miss, a false positive (the norm is zero), a replay failure, an added known miss |
| `2` | broken measurement, the numbers mean nothing: a channel or the reranker did not answer, qmd failed or found nothing at all, a database did not open, questions disappeared from the set, the reference was edited by hand, too many known misses |

The first run writes the reference, `eval/baseline.json`: which questions miss today. Later runs are compared with it,
and only a passing run rewrites its result sets, so a regression does not go away by running again. A checksum over the
reference shows a hand edit. After code `2` nothing is saved.

### Calibration

The floors belong to your models and your language. The defaults are starting points; calibrate on your own data.
Both calibrations read the same two sets, change no setting and only propose values:

```sh
python3 eval/calibrate_facts.py                # knn_para_min_cos: from which cosine a paraphrase becomes a candidate
python3 eval/calibrate_rerank.py --dry-run     # gathers the candidates, no call to the cloud
python3 eval/calibrate_rerank.py               # floors_cloud: the floors of a cloud reranker
```

Both look for the smallest floor at which no negative question brings a record, and print how many hits each floor
costs. `calibrate_rerank.py` works for a cloud reranker (the block `rerank` of `relevance.json`), needs `LIM_GRAPH_CLOUD=1` and its key, and
sends the questions and the candidate texts there; it saves the scores after every row, so an interrupted run continues.
It leaves a small margin above the strongest negative, because the score of one pair may differ between calls. The
floors of a local reranker have no script of their own: change them in `relevance.json` and run the measurement. The
fewer negatives you have, the less a proposed floor means.

`python3 eval/chunk_audit.py --index <copy of index.sqlite> --out report.json` compares the chunks qmd makes with those
of `limgraph.chunks` on your documents: cuts inside a sentence, a link, a table row or a code block, and the lengths.
It needs node and an installed qmd.

### What not to publish

Questions, negatives, reports, references and calibration files describe your memory. `eval/.gitignore` covers what the
tools generate, but **not** `questions.tsv` and `negatives.tsv`, which are tracked here as empty templates. Keep your
sets out of a public fork, for example outside the repository with `--questions` and `--negatives`.

### Tests of the measurement

```sh
python3 eval/test_eval.py
python3 eval/demo/test_demo.py                      # a few minutes
cd tests && python3 -m unittest test_calibrate
```

## Tests

Standard library only, on temporary homes, with local stubs instead of the services: the real `~/.hermes` is neither read
nor written, and nothing goes to the network.

```sh
cd tests && python3 -m unittest
cd eval && python3 -m unittest test_eval      # and python3 eval/demo/test_demo.py
```

## Limitations

- The language is English: the stop words, the stemming, the triggers of the routes, the gate and the status markers. For a
  memory in another language `routes`, `synonyms`, `retired` and `candidate` are settings; the stemming and the stop words
  are code.
- The stemming is light and by suffixes: irregular forms (*went*, *bought*) are not met. Meaning search covers part of that.
- One search of the documents makes many `qmd` calls, up to a few dozen on the `unclear` route: expect seconds, not tenths.
- The gate is a list of words and will be wrong sometimes. It is narrow on purpose; `own_words` and `gate` are the way out.
- There is no LLM extraction of edges — on purpose: automatic extraction brings wrong connections in along with right ones.
  Connections are either deterministic or set explicitly.
