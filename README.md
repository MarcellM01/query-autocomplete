# query-autocomplete

[![Release to PyPI](https://github.com/MarcellM01/query-autocomplete/actions/workflows/release.yml/badge.svg)](https://github.com/MarcellM01/query-autocomplete/actions/workflows/release.yml)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://github.com/MarcellM01/query-autocomplete)
[![License](https://img.shields.io/github/license/MarcellM01/query-autocomplete.svg)](https://github.com/MarcellM01/query-autocomplete/blob/main/LICENSE)

Local, typo-tolerant autocomplete for Python apps.

It learns completions from the text you already have (docs, help articles, product names, transcripts): a compact prefix index, typo-tolerant prefix matching, and a small local language model that predicts how a query continues. The only dependency is `marisa-trie`.

```python
from query_autocomplete import Autocomplete

index = Autocomplete.create(["how to build a deck", "how to build a desk", "how to bake bread"])
index.suggest("how to biuld")   # typo-tolerant: ['how to build', 'how to build a deck', ...]
```

Use it when you want autocomplete without running Elasticsearch, Meilisearch, Algolia, Typesense, or another search service.

Full documentation: https://query-autocomplete.readthedocs.io/en/latest/

## Benchmark

`query-autocomplete` runs in single-process Python and still returns
steady-state suggestions in under 10 ms on this benchmark, without
Elasticsearch, Meilisearch, Redis, a vector database, or an LLM in the serving
path.

What is being measured here:

- local in-memory index build
- first suggestion after a fresh build
- steady-state suggestion latency from the local prefix/scoring runtime
- typo-tolerant autocomplete with no external service

The benchmark uses `Salesforce/wikitext` with the `wikitext-2-raw-v1` config
from Hugging Face. It merges the train, validation, and test splits, then builds
deterministic corpus slices by word count.

Results below use 5 fresh runs per tier, 128 prompts generated from the same
WikiText slice, and 5 steady-state passes per run.

**Hardware**
Apple M4 MacBook, 16 GB RAM  
macOS  
Python 3.11  
Single-process, CPU-only benchmark with no GPU acceleration.

| Corpus | Words | Lines | Build mean (s) | First suggestion mean (ms) | Suggest mean (ms) | Suggest p50 (ms) | Suggest p95 (ms) | Prompts | Runs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| S | 10,019 | 299 | 0.210 | 1.247 | 1.533 | 0.589 | 5.574 | 128 | 5 |
| M | 50,079 | 1,132 | 1.116 | 2.388 | 3.147 | 1.149 | 11.751 | 128 | 5 |
| L | 250,008 | 5,664 | 5.606 | 4.296 | 6.304 | 2.306 | 17.750 | 128 | 5 |
| XL | 1,000,073 | 21,765 | 27.118 | 5.370 | 9.049 | 6.744 | 22.713 | 128 | 5 |

Corpus tiers target these approximate sizes:

- `S`: 10,000 words
- `M`: 50,000 words
- `L`: 250,000 words
- `XL`: 1,000,000 words

The useful takeaway: for local app autocomplete, you get fast suggestions from
your own text without standing up search infrastructure.

Ranking quality is measured separately by `benchmarks/quality.py`: it indexes 90% of
the articles and simulates typing sentences from the other 10%. On 925k words of
WikiText the word being typed is the top suggestion 38.9% of the time and in the top
10 for 56.9% (partially typed words: 86%). On Python standard-library docstrings the
top suggestion is right 71.2% of the time.

The easiest way to understand it is:

1. start with one text string in memory
2. move to the document model when you want stable document IDs
3. move to a persisted document store when your data needs to live in a database

## Why This Exists

Most autocomplete setups eventually turn into infrastructure work: a search server, a hosted index, background sync, operational tuning, and another moving part in your stack.

`query-autocomplete` is for the cases where you already have the text and want useful suggestions directly inside Python. It builds a local prefix index, handles partial words and common typos, and can keep working from an in-memory index, saved artifact, or SQLite-backed document store.

Use it when you want:

- fast local suggestions from your own text
- typo-tolerant prefix autocomplete without a search service
- a small Python-native autocomplete layer for apps, docs, internal tools, or prototypes
- an upgrade path from simple in-memory usage to persisted SQLite storage

It is probably not the right tool when you need:

- distributed search across many machines
- complex boolean filtering, faceting, or full-text ranking
- hosted multi-tenant search infrastructure
- semantic/vector search as the primary retrieval model

Text in any script works (accented Latin, Cyrillic, Greek, CJK, Devanagari, Thai, ...). Words are split on whitespace and punctuation, so for languages written without spaces, such as Chinese, Japanese or Thai, a "word" is a whole unspaced run of text rather than a dictionary word.

## Install

```bash
pip install query-autocomplete
```

The only runtime dependency is `marisa-trie`. Optional sentence chunking support is available through pysbd:

```bash
pip install "query-autocomplete[chunking]"
```

## Basic Usage

Start with one text object and get suggestions back.

The text can be short or very long. A `Document` can be a phrase, a page, a transcript, or something closer to book length. The tiny examples here are just for readability.

```python
from query_autocomplete import Autocomplete, Document

index = Autocomplete.create([
    Document(text="how to build a deck"),
])

print(index.suggest("how to bui", topk=5))
print(index.suggest("how to biuld", topk=5))
```

That is the core experience: give it text, create an in-memory autocomplete, ask for suggestions.

Plain strings work too, and so does any iterable, including a generator, so a large corpus can be streamed in:

```python
from query_autocomplete import Autocomplete

with open("faq.txt", encoding="utf-8") as f:
    index = Autocomplete.create(line for line in f)

print(index.suggest("install", topk=5))
```

`pathlib.Path` objects pointing at plain-text files (`.txt`, `.md`, `.rst`, `.csv`, ...) are read directly. The library does not parse PDFs or Word files: extract the text with the tool you already use and pass it in as strings. For example, with `pypdf`:

```python
from pypdf import PdfReader

pages = [page.extract_text() or "" for page in PdfReader("handbook.pdf").pages]
index = Autocomplete.create(pages)
```

## Slightly Bigger In-Memory Example

Once you want better results, just add more text or bigger documents.

```python
from query_autocomplete import Autocomplete, Document

index = Autocomplete.create([
    Document(text="how to build a deck"),
    Document(text="how to build a desk"),
    Document(text="how to build with python"),
])

print(index.suggest("how to bui", topk=5))
print(index.suggest("how to build ", topk=5))
```

This is still the simplest mode and the best place to begin.

## Use It In An App

Build or load the autocomplete once when your app starts. Do not rebuild it inside every request handler.

```python
from fastapi import FastAPI
from query_autocomplete import Autocomplete

app = FastAPI()
index = Autocomplete.load("my-index")

# Warm before serving traffic so the first user query is not the loader.
index.warm()

@app.get("/autocomplete")
def autocomplete(q: str):
    return {"suggestions": index.suggest(q, topk=5)}
```

Cold starts are normal for local indexes: a new process has to load the compiled index into memory once. After that, suggestions are served from the in-process engine.

## Realistic Examples

### Search Box Suggestions

```python
from query_autocomplete import Autocomplete, Document

index = Autocomplete.create([
    Document(text="wireless mechanical keyboard"),
    Document(text="wireless mouse for laptop"),
    Document(text="usb c docking station"),
    Document(text="noise cancelling headphones"),
])

def suggest_products(user_input: str) -> list[str]:
    return index.suggest(user_input, topk=5)
```

### Documentation Autocomplete

```python
from query_autocomplete import Autocomplete, Document

index = Autocomplete.create([
    Document(text="install query-autocomplete with pip"),
    Document(text="create an in-memory autocomplete index"),
    Document(text="save and load compiled autocomplete artifacts"),
    Document(text="use AdaptiveStore with SQLite persistence"),
])

print(index.suggest("use adap", topk=5))
```

### Command Palette Suggestions

```python
from query_autocomplete import Autocomplete, Document

commands = [
    Document(text="open settings"),
    Document(text="open keyboard shortcuts"),
    Document(text="create new project"),
    Document(text="clear recent files"),
    Document(text="toggle dark mode"),
]

palette = Autocomplete.create(commands, quality_profile="code_or_logs")
print(palette.suggest("open key", topk=3))
```

## The Document Model

The real unit in the library is a `Document`.

```python
from query_autocomplete import Document

doc = Document(
    text="how to build with python",
    doc_id="doc-123",
    metadata={"source": "docs"},
)
```

Fields:

- `text`
  The raw text used for learning suggestions.

- `doc_id`
  Optional stable identifier for the document.

- `metadata`
  Optional JSON-like metadata kept on in-memory document objects.

For the basic in-memory flow, you usually do not need `doc_id`.

For persisted mutable stores, `doc_id` becomes important because it is the public document identity used for document management.

`Document.text` does not need to be short. It can be a single query-like phrase, a paragraph, a full article, a long transcript, or very large source text. The system is designed to adapt to mixed short and long documents in the same store.

One document can contain multiple lines. Internally, the library may split those lines for training.

## Quality Profiles

The default profile is `balanced`. It turns on conservative production-quality behavior such as context-aware scoring, typo-tolerant prefix lookup, and prefix-ladder collapse.

```python
from query_autocomplete import Autocomplete, Document

index = Autocomplete.create(
    [
        Document(text="how to build a deck"),
        Document(text="how to build a desk"),
        Document(text="how to build with python"),
    ],
    quality_profile="precision",
    max_generated_words=4,
    phrase_min_count=3,
)
```

Available profiles:

- `balanced`
  The default. A conservative mix of fuzzy recall, quality filtering, and clean top results.

- `precision`
  Stricter phrase mining and stronger runtime penalties for cleaner top results.

- `recall`
  Keeps more candidates and disables prefix-ladder collapse by default. Fuzzy prefix lookup remains enabled.

- `code_or_logs`
  Keeps structured tokens and code/log-like continuations more readily.

- `natural_language`
  Uses stricter phrase and diversity behavior for prose-like document collections.

Explicit `BuildConfig` and `SuggestConfig` objects override profile defaults.

Use `inspect()` when debugging ranking. For partial-token queries, diagnostics include `prefix_match`, which reports the typed fragment, the matched indexed prefix, edit distance, and whether fuzzy recovery was used.

## Inspecting Rankings

Use `inspect(...)` when you want to understand why suggestions ranked the way they did.

```python
diagnostics = index.inspect("how to bui", topk=3)

for item in diagnostics:
    print(item.text, item.score)
    print(item.breakdown)
    print(item.expansion_trace)
```

Each diagnostic includes:

- final score
- prior score from prefix/context evidence
- local scorer score
- structural noise penalty
- context support ratio and penalty
- length adjustment
- diversity group key
- token or phrase expansion trace

`suggest(...)` still returns plain `list[str]`; diagnostics are only returned by `inspect(...)`.

## Adding And Removing Documents

An index can keep growing after it is built. New documents are searchable as soon as `add_documents` returns:

```python
index = Autocomplete.create([
    Document(text="how to build a deck", doc_id="deck"),
    Document(text="how to build a desk", doc_id="desk"),
])

index.add_documents([Document(text="how to bake sourdough bread", doc_id="bread")])
index.suggest("how to ba")      # ['how to bake']

index.remove_document("bread")             # gone from suggestions shortly
index.remove_document("deck", wait=True)   # gone when this returns
```

Removal is by `doc_id`, so give documents an id if you will want to remove them.

How it works: the index is a large *base* plus a small *live* segment for documents added since the base was built. An add recompiles only the live segment, so it costs milliseconds no matter how big the base is (about 65 ms for 20 documents on a 270k-word base). Once the live segment passes `BuildConfig.live_segment_max_words` (20k by default) it is frozen, and a background thread folds it into a new base. Queries never wait for any of this and are safe to run from many threads during adds.

Rankings from base + live closely match a full rebuild (the full rebuild's top suggestion is in the merged top 5 about 98% of the time), and queries are a little slower while a live segment exists (p50 about 6 ms instead of 4.6 ms on the corpus above). Call `index.compact()` to fold everything into one base right away.

Removing a document that is still in the live segment takes effect immediately. If it is already in the base, it disappears once the background compaction rebuilds the base; pass `wait=True` to block until then, for example when deleting personal data. `save()` never writes the content of removed documents.

## Persistence Helpers

If you want to keep a compiled autocomplete index around and load it later, you can save it as an artifact. This is a persistence helper, not the main `Autocomplete` mental model.

```python
from query_autocomplete import Autocomplete, Document

index = Autocomplete.create([
    Document(text="how to build a deck"),
    Document(text="how to build a desk"),
])

index.save("my-index")

loaded = Autocomplete.load("my-index")
loaded.warm()
print(loaded.suggest("how to bui", topk=5))
```

You can also create and save in one step:

```python
from query_autocomplete import Autocomplete, Document

Autocomplete.create(
    [
        Document(text="how to build a deck"),
        Document(text="how to build a desk"),
    ],
).save("my-index")
```

Path rules:

- `index.save()`
  Auto-creates a managed folder under `.query_autocomplete_artifacts/` and returns its path

- `index.save("docs-v1")`
  Saves to `.query_autocomplete_artifacts/docs-v1/`

- `index.save("artifacts/docs-v1")`
  Saves to that explicit relative path

- `Autocomplete.load("docs-v1")`
  Loads from the managed artifact folder

A saved index stores its source documents next to the compiled files (`documents.jsonl`), so a loaded index can keep growing with `add_documents` / `remove_document` and be imported into an `AdaptiveStore`.

## Collections And Aliases

`Collections` keeps several saved indexes in one directory and lets you point aliases at them. Build a new version under a new name, switch the alias, and roll back by switching it again:

```python
from query_autocomplete import Collections

catalog = Collections("./search")
catalog.create("docs-2026-11", ["how to build a deck", "how to build a desk"])
catalog.set_alias("docs", "docs-2026-11")
catalog.suggest("docs", "how to bu")        # ['how to build a']

catalog.create("docs-2026-12", ["how to build a deck", "how to bake sourdough bread"])
catalog.set_alias("docs", "docs-2026-12")   # loads and warms the new index, then switches
catalog.suggest("docs", "how to ba")        # ['how to bake']

catalog.set_alias("docs", "docs-2026-11")   # roll back
catalog.names()                             # ['docs-2026-11', 'docs-2026-12']
catalog.aliases()                           # {'docs': 'docs-2026-11'}
```

- Queries through an alias never wait for a switch. The old index answers until the new one is loaded.
- Each alias is a small file replaced with an atomic rename, so other processes using the same directory pick up a switch within `refresh_interval` seconds (1 by default). `catalog.refresh()` picks it up right away.
- `catalog.get("docs")` returns the underlying `Autocomplete`. Documents you add to it are served immediately; `catalog.save("docs-2026-12", catalog.get("docs"), overwrite=True)` persists them.
- Indexes that an alias points at stay in memory. Up to `max_loaded` others (4 by default) are kept too, least recently used first out.
- `catalog.delete(name)` refuses while an alias still points at the collection.

Layout on disk: `search/collections/<name>/` holds a normal saved index (it also loads with `Autocomplete.load`), and `search/aliases/<alias>` names the collection the alias points at.

## Learning From Searches

`QueryLearner` learns from what your users actually search. Put it in front of an index (or an `AdaptiveStore`), record the queries people submit or the suggestions they pick, and serve suggestions through it:

```python
from query_autocomplete import Autocomplete, QueryLearner

index = Autocomplete.create(["how to build a deck", "how to build a desk", "how to bake bread"])
learner = QueryLearner(index)

learner.suggest("how to b")                  # ['how to build', 'how to bake', 'how to bread']
learner.record("how to build a treehouse")   # call when a user submits or picks a query
learner.record("how to build a treehouse")
learner.suggest("how to b")                  # ['how to build a treehouse', 'how to bake', 'how to bread']
```

What happens to a recorded query:

- **Suggested** for matching prefixes once it was recorded `min_count` times (2 by default), so one-off and personal searches are never shown to anyone.
- **Boosted** when the index suggests it on its own, by `boost * log1p(count)`.
- **Promoted** into the index as a document after `promote_after` uses (5 by default), in the background. Its words and word pairs then feed the language model, so they help other completions too. Promoted documents get a `learned:` doc_id.
- **Decayed**: counts halve every `half_life_days` (30 by default), so trends fade on their own.

All of it is set through `LearningConfig`, which also caps memory (`max_queries`), index growth (`max_promoted`) and query length (`max_query_words`, `max_query_chars`). `record` takes about 8 µs and never compiles anything; `suggest` through a learner adds well under a millisecond.

```python
learner.top(10)                                     # most used queries with their counts
learner.forget("how to build a treehouse", wait=True)   # also removes it from the index
learner.save("learned.json")                        # QueryLearner.load("learned.json", index)
```

**Several tenants on one index:** create one learner per tenant with `LearningConfig(promote_after=None)`. Each tenant then sees only its own learned queries, and nothing is added to the shared index.

## Database Model

When your document collection needs to change over time, move to `AdaptiveStore`.

This is the database-backed model:

- one SQLite database is one document collection
- documents can be added and deleted over time
- the serving index is rebuilt from stored source documents
- `doc_id` is the public identity for document management

## SQL-Compatible Database

For a proper persisted mutable document collection, use the SQL-compatible store.

```python
from query_autocomplete import AdaptiveStore, Document

store = AdaptiveStore.open("sqlite:///autocomplete.sqlite3")

store.add_documents([
    Document(text="how to build a deck", doc_id="deck"),
    Document(text="how to build with python", doc_id="python"),
])

# Warm before serving traffic so the first user query is not the builder.
store.warm()

print(store.suggest("how to bui", topk=5))
```

`AdaptiveStore` uses the same base + live segments as `Autocomplete` (see [Adding And Removing Documents](#adding-and-removing-documents)): added documents are searchable immediately, and compacted bases are persisted to the database by the background compaction. Reopening a store loads the persisted base and only compiles documents added after it. Call `store.warm()` during startup so the first real user request does not pay the load.

Supported store URLs today:

- `sqlite:///autocomplete.sqlite3`
- `sqlite:////absolute/path/autocomplete.sqlite3`
- a plain path like `"./autocomplete.sqlite3"`
- `":memory:"` (or `sqlite:///:memory:`) for a throwaway store that lives as long as the `AdaptiveStore` object

Serving a SQLite-backed autocomplete from FastAPI:

```python
from fastapi import FastAPI
from query_autocomplete import AdaptiveStore

app = FastAPI()
store = AdaptiveStore.open("sqlite:///autocomplete.sqlite3")

@app.on_event("startup")
def startup():
    store.warm()

@app.get("/autocomplete")
def autocomplete(q: str):
    return {"suggestions": store.suggest(q, topk=5)}
```

Each adaptive SQLite database owns one document collection. Name the database file however you want; the documents and current serving index live inside that file.

Adaptive SQL persistence is SQL-first:

- source documents are stored in SQLite
- the compiled serving index cache is also stored in SQLite
- normal adaptive usage does not write `.query_autocomplete_artifacts`

## Working With Mutable Stores

### Ingest documents

```python
store.add_documents([
    Document(text="how to build a deck", doc_id="deck"),
    Document(text="how to build a desk", doc_id="desk"),
])
```

Rules for adaptive mutable stores:

- `doc_id` is optional on input and auto-generated when missing
- `doc_id` must be unique within the database
- document content must also be unique within the database

So these are both rejected inside one database:

- same `doc_id` with different content
- same content with a different `doc_id`

Ingested documents are searchable as soon as `add_documents` returns.

### Delete a document

In adaptive stores, `doc_id` is the public document identity.

```python
store.remove_document("deck")              # eventually gone from suggestions
store.remove_document("desk", wait=True)   # gone when this returns
```

### List documents

```python
print(store.list_documents())
```

### Open an existing store

```python
store = AdaptiveStore.open("sqlite:///adaptive.sqlite3")
```

### Clear a store

```python
store.clear()
```

`store.delete()` is kept as a backwards-compatible alias for `clear()`. It clears the adaptive database tables but does not remove the SQLite file.

### Migrate between SQL stores

```python
store = AdaptiveStore.open("sqlite:///adaptive.sqlite3")
copied = store.migrate("sqlite:///adaptive-copy.sqlite3")
```

### Reuse a custom serving profile

```python
from query_autocomplete.config import SuggestConfig

autocomplete = store.with_suggest_config(SuggestConfig(default_top_k=3))
print(autocomplete.suggest("how to bui"))
```

`AdaptiveAutocomplete` also supports `inspect(...)` with the same diagnostics as the in-memory engine:

```python
for item in autocomplete.inspect("how to bui", topk=3):
    print(item.text, item.breakdown.final_score)
```

## Upgrade Path

You can export a live in-memory autocomplete into an adaptive store:

```python
from query_autocomplete import AdaptiveStore, Autocomplete, Document

engine = Autocomplete.create([
    Document(text="how to build a deck"),
])

store = AdaptiveStore.import_autocomplete(
    "sqlite:///adaptive.sqlite3",
    engine=engine,
)
```

You can also export the source documents directly:

```python
store = AdaptiveStore.open("sqlite:///adaptive.sqlite3")
store.add_documents(engine.export_documents())
```

This also works for an autocomplete loaded with `Autocomplete.load(...)`, since saved indexes keep their source documents.

## Config

You usually do not need to touch config first, but when you do:

- `BuildConfig`
  Controls index construction and compilation behavior for `AdaptiveStore`

- `SuggestConfig`
  Controls serving behavior for `store.with_suggest_config(...)`

Example:

```python
from query_autocomplete import Autocomplete, Document
from query_autocomplete.config import BuildConfig, NormalizationConfig, SuggestConfig

build_config = BuildConfig(
    max_generated_words=4,
    max_indexed_prefix_chars=24,
    max_context_tokens=3,
    top_tokens_per_prefix=64,
    top_next_tokens=32,
    top_next_phrases=16,
    phrase_min_count=2,
    phrase_min_doc_freq=1,
    phrase_min_pmi=0.0,
    phrase_max_dominant_extension_ratio=0.95,
    phrase_boundary_generic_min_count=8,
    phrase_max_len=4,
    trigram_min_count=2,
    normalization=NormalizationConfig(
        lowercase=True,
        unicode_nfkc=True,
        strip_accents=False,
        strip_punctuation=True,
    ),
)

suggest_config = SuggestConfig(
    default_top_k=10,
    default_length_bias=0.5,
    max_suggestion_words=4,
    beam_width=24,
    token_branch_limit=8,
    phrase_branch_limit=8,
    prior_weight=0.35,
    noise_penalty_weight=0.35,
    suppress_redundant_continuations=True,
    min_context_support_ratio=0.0,
    context_support_penalty_weight=0.25,
    collapse_prefix_ladders=True,
    collapse_prefix_ladder_strategy="best",
    unknown_context_strategy="skip",
    normalize_phrase_scores_by_length=False,
    fuzzy_prefix="auto",
    max_edit_distance=2,
    trigram_weight=1.0,
)

index = Autocomplete.create(
    [Document(text="how to build a deck")],
    build_config=build_config,
    suggest_config=suggest_config,
)
```

Most useful knobs:

- `BuildConfig.max_generated_words`
- `BuildConfig.max_context_tokens`
  Defaults to `3`; values up to `6` are supported. Higher values are rejected because the binary context graph stores at most six-token history keys.
- `BuildConfig.phrase_min_count`
- `BuildConfig.phrase_min_doc_freq`
- `BuildConfig.phrase_min_pmi`
- `SuggestConfig.default_top_k`
- `SuggestConfig.max_suggestion_words`
- `SuggestConfig.default_length_bias`
- `SuggestConfig.context_support_penalty_weight`
- `SuggestConfig.collapse_prefix_ladders`
- `SuggestConfig.collapse_prefix_ladder_strategy`
- `SuggestConfig.unknown_context_strategy`
- `SuggestConfig.normalize_phrase_scores_by_length`
- `SuggestConfig.fuzzy_prefix`
  Defaults to `"auto"`: exact prefix lookup is tried first, then bounded fuzzy lookup recovers common one-edit typos on non-trivial fragments.
- `SuggestConfig.max_edit_distance`
  Defaults to `2`; serving may use a lower effective distance for short fragments to avoid noisy autocomplete matches.
- `SuggestConfig.trigram_weight` / `BuildConfig.trigram_min_count`
  The language model that ranks candidates looks one word back. The final top 20 are rescored with two words of context, using word triples seen at least `trigram_min_count` times (2 by default). On held-out WikiText this lifts top-1 accuracy from 37.9% to 38.9%, for about 2% more index size. Set `trigram_weight=0` to turn it off per call, or `trigram_min_count=0` to store no triples.

Phrase quality options are build-time settings. Changing them requires rebuilding the index or adaptive serving artifact.

Runtime quality options are serving-time settings. You can override them per call by passing a modified `SuggestConfig`:

```python
from dataclasses import replace

results = index.suggest(
    "how to build ",
    suggest_config=replace(index.suggest_config, collapse_prefix_ladders=False),
)
```

`collapse_prefix_ladders` removes near-duplicate suggestions where one result is just a longer continuation of another. For example, instead of returning all of `how to build`, `how to build a`, and `how to build a deck`, the default keeps one representative according to `collapse_prefix_ladder_strategy`.

Candidate fluency is scored locally with an interpolated Kneser-Ney bigram model built from the indexed corpus. This keeps serving lightweight while giving better contextual preferences than simple add-k smoothing.

Rerankers are request-time behavior:

```python
results = index.suggest("how to build ", reranker=my_reranker)
diagnostics = index.inspect("how to build ", reranker=my_reranker)
```

If a request asks for longer continuations than the index was built for, the library emits a warning. For example, an index built with `max_generated_words=4` warns when called with `suggest(..., max_words=5)`.

The same warning behavior applies when serving asks for artifact detail that was not stored at build time: a partial query fragment longer than `BuildConfig.max_indexed_prefix_chars`, or `SuggestConfig.token_branch_limit` / `phrase_branch_limit` values larger than `BuildConfig.top_next_tokens` / `top_next_phrases`.

## Repository Note

- The published package is built from `python-package/`
- The importable library source lives in `core/src/query_autocomplete/`

## Third-Party Licensing

- This package is MIT-licensed.
- It depends on `marisa-trie`, whose current published licensing is `MIT AND (BSD-2-Clause OR LGPL-2.1-or-later)`.
- See [THIRD_PARTY_LICENSES.md](./python-package/THIRD_PARTY_LICENSES.md) for a short note and links to upstream metadata.

## Repository Development

The published package is built from `python-package/`, while the canonical library source lives in `core/src/query_autocomplete/`.

Install in editable mode from the repo root:

```bash
python -m pip install -e ./python-package[dev]
```

Run the test suite:

```bash
python -m pytest -q
```

Build distributable artifacts:

```bash
cd python-package
python -m build
```
