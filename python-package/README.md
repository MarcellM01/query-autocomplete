# query-autocomplete

[![Release to PyPI](https://github.com/MarcellM01/query-autocomplete/actions/workflows/release.yml/badge.svg)](https://github.com/MarcellM01/query-autocomplete/actions/workflows/release.yml)
[![PyPI](https://img.shields.io/pypi/v/query-autocomplete.svg)](https://pypi.org/project/query-autocomplete/)
[![Python](https://img.shields.io/pypi/pyversions/query-autocomplete.svg)](https://pypi.org/project/query-autocomplete/)
[![License](https://img.shields.io/pypi/l/query-autocomplete.svg)](https://github.com/MarcellM01/query-autocomplete/blob/main/LICENSE)

Local, typo-tolerant autocomplete for Python apps.

`query-autocomplete` turns your own text into fast local suggestions with a compact prefix index, fuzzy prefix recovery, and a local scorer. It is useful when you want autocomplete without running Elasticsearch, Meilisearch, Algolia, Typesense, or another search service.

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

## Install

```bash
pip install query-autocomplete
```

Optional sentence chunking support:

```bash
pip install "query-autocomplete[chunking]"
```

## Quick Start

```python
from query_autocomplete import Autocomplete, Document

index = Autocomplete.create([
    Document(text="how to build a deck"),
    Document(text="how to build a desk"),
    Document(text="how to build with python"),
])

print(index.suggest("how to bui", topk=5))
print(index.suggest("how to biuld", topk=5))
```

That is the core model: build an index from text, then ask for suggestions.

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

## Save A Serving Index

If your source text changes rarely, build the index ahead of time and save it as a compiled artifact.

```python
from query_autocomplete import Autocomplete, Document

index = Autocomplete.create([
    Document(text="wireless mechanical keyboard"),
    Document(text="wireless mouse for laptop"),
    Document(text="usb c docking station"),
    Document(text="noise cancelling headphones"),
])

index.save("products-v1")
```

Then load it in your app:

```python
from query_autocomplete import Autocomplete

index = Autocomplete.load("products-v1")
print(index.suggest("wireless m", topk=5))
```

Use this path when you want the simplest serving setup: compile once, load many times.

## Swap Versions With Aliases

`Collections` keeps named saved indexes in one directory. Build a new version, point an alias at it, and roll back by pointing it back:

```python
from query_autocomplete import Collections

catalog = Collections("./search")
catalog.create("products-2026-12", ["wireless mechanical keyboard", "usb c docking station"])
catalog.set_alias("products", "products-2026-12")   # loads and warms, then switches atomically
print(catalog.suggest("products", "wireless m", topk=5))
```

Queries never wait for a switch, and other processes using the same directory pick it up within a second.

## Learn From What Users Search

```python
from query_autocomplete import QueryLearner

learner = QueryLearner(index)
learner.record("wireless mouse for gaming")   # when a user submits or picks a query
print(learner.suggest("wireless m", topk=5))  # learned queries blended in after 2 uses
```

Popular queries are boosted, promoted into the index after a few uses, and fade with a half-life. Use one learner per tenant with `LearningConfig(promote_after=None)` to keep tenants apart.

## Use SQLite When Documents Change

If your document collection needs to be updated over time, use `AdaptiveStore`. It stores source documents and the current compiled serving index in SQLite.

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

Added documents are searchable as soon as `add_documents` returns: only a small live segment is recompiled, and a background compaction folds it into the persisted base. `Autocomplete` works the same way (`index.add_documents(...)`, `index.remove_document(doc_id, wait=True)`). Call `store.warm()` during startup so the first real user request does not pay the load.

Supported SQLite paths:

- `sqlite:///autocomplete.sqlite3`
- `sqlite:////absolute/path/autocomplete.sqlite3`
- a plain path like `"./autocomplete.sqlite3"`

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

## Which API Should I Use?

Use `Autocomplete.create(...)` when your documents are already in memory and you want the fastest way to start.

Use `Autocomplete.save(...)` and `Autocomplete.load(...)` when you want a compiled serving artifact that can be loaded at app startup.

Use `Collections` when you serve several indexes or want to switch between versions without downtime.

Use `AdaptiveStore` when you want a SQLite-backed document collection that can add or remove documents and rebuild its serving index.

## What It Is Good For

- search box suggestions
- command palettes
- docs and help-center autocomplete
- local autocomplete inside Python apps
- prototypes that should not need a search server

It is probably not the right tool when you need distributed search, complex faceting, hosted multi-tenant search infrastructure, or semantic/vector search as the primary retrieval model.

## Learn More

The full guide covers configuration, quality profiles, diagnostics, file readers, adaptive stores, and persistence:

https://query-autocomplete.readthedocs.io/en/latest/

## Repository Note

- The published package is built from `python-package/`
- The importable library source lives in `core/src/query_autocomplete/`

## Third-Party Licensing

- This package is MIT-licensed.
- It depends on `marisa-trie`, whose current published licensing is `MIT AND (BSD-2-Clause OR LGPL-2.1-or-later)`.
- See [THIRD_PARTY_LICENSES.md](./THIRD_PARTY_LICENSES.md) for a short note and links to upstream metadata.
