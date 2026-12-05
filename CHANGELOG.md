# Changelog

## 0.2.0

A breaking release that makes the library smaller, faster and safer. Indexes saved with
0.1.x cannot be loaded; rebuild them from your source text. SQLite stores rebuild their
compiled index from the stored documents automatically.

### Breaking changes

- **Text only.** PDF and DOCX parsing and the `pypdf` / `python-docx` dependencies were
  removed; `marisa-trie` is now the only runtime dependency. Extract text with the tool
  you already use and pass strings in. `pathlib.Path` inputs still work for plain-text
  files (`.txt`, `.md`, `.rst`, `.csv`, ...).
- **New index format (v4).** Saved indexes from 0.1.x are rejected with a clear error.
  Saved indexes now include their source documents (`documents.jsonl`).
- **Unicode tokenizer.** Words from any script are kept whole (`café`, `москва`, `नमस्ते`),
  where 0.1.x dropped every non-ASCII letter.
- `suggest()` / `inspect()` no longer take `length_bias=` or `collapse_prefix_ladders=`;
  set them through `SuggestConfig` instead, for example
  `suggest_config=replace(index.suggest_config, collapse_prefix_ladders=False)`.
- Passing a single string to `Autocomplete.create(...)` raises a `TypeError` instead of
  indexing each character as its own document.
- Config values are validated when the config is created (for example
  `SuggestConfig(beam_width=0)` raises `ValueError`).
- The unused `cli` extra (`prompt-toolkit`) was removed.

### New

- **Incremental adds.** `Autocomplete.add_documents(...)` and `AdaptiveStore.add_documents(...)`
  make new documents searchable immediately by recompiling only a small live segment
  (milliseconds, independent of index size); a background compaction folds it into the
  base. `remove_document(doc_id, wait=False)` is eventually consistent for old content,
  `wait=True` blocks until it is gone. `compact()` and `segment_count` are new, and
  `BuildConfig` gains `live_segment_max_words` and `max_frozen_segments`.
- **Collections and aliases.** `Collections("./search")` keeps named saved indexes in one
  directory, with aliases switched atomically by `set_alias(alias, collection)`. The
  target is loaded and warmed before the switch, queries never block on it, and other
  processes pick it up within `refresh_interval` seconds.
- **Learning from searches.** `QueryLearner(index)` records submitted or picked queries
  (`record`) and blends them into suggestions: learned queries are suggested after
  `min_count` uses, boosted when the index suggests them, promoted into the index after
  `promote_after` uses, and decay with a half-life. Configured by `LearningConfig`;
  includes `top`, `forget(wait=True)`, `save` / `load`. `ScoreBreakdown` gains
  `learned_boost`.
- **Faster queries.** Collapsing prefix ladders now stops once `topk` suggestions are
  kept and checks ladders with set lookups; per-word noise penalties are cached and the
  overlay scorer skips the overlay for words it lacks. Same results, about 30% lower
  median and 40% lower p95 latency on a 174k-word corpus.
- **Three-word rescoring.** The final top 20 candidates are rescored with two words of
  context from word triples seen at least `BuildConfig.trigram_min_count` times
  (default 2), weighted by `SuggestConfig.trigram_weight` (default 1.0). On held-out
  WikiText (925k words) top-1 accuracy rises from 37.9% to 38.9% and MRR from 0.444 to
  0.451, for about 2% more index size. `ScoreBreakdown` gains `trigram_adjustment`.
- `benchmarks/quality.py` measures ranking quality on held-out text (top-1, MRR,
  recall, the top-20 ceiling, latency), so ranking changes can be measured.
- Reopening an `AdaptiveStore` reuses its persisted base and compiles only newer documents.
- Loaded indexes can keep growing and can be imported into an `AdaptiveStore`.
- `":memory:"` and `sqlite:///:memory:` stores now work.
- `Autocomplete.save()` returns the directory it wrote to.
- `Autocomplete.build_config` and `Autocomplete.suggest_config` properties.
- Any iterable, including generators, can be passed as documents.
- The package ships type information (`py.typed`).

### Faster and more robust

- Index builds are about 2x faster and use about 45% less peak memory (1M words: 24 s and
  2.3 GB before, 11-14 s and 1.25 GB now) while producing byte-identical indexes. Phrase
  mining now tracks neighbouring tokens only for phrase candidates, per-token scores are
  computed once, and the corpus is converted to token ids once instead of in every pass.
- Typo-tolerant prefix matching walks the index instead of generating every possible edit:
  about 15-70x faster on long misspelled words (for example 323 ms to 4.5 ms).
- Concurrent `suggest()` calls no longer queue behind one lock.
- `Autocomplete.load()` no longer builds its structures twice.
- Saves are atomic: a crash mid-save leaves the previous index intact, and `save()` refuses
  to overwrite a non-empty directory that is not a saved index.
- Editable installs (`pip install -e python-package`) now use the source tree instead of
  a stale copy.
