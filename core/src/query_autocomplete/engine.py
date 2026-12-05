from __future__ import annotations

import threading
import warnings
from dataclasses import asdict, replace
from pathlib import Path
from typing import Callable, Iterable

from query_autocomplete.artifacts import (
    ARTIFACT_VERSION,
    reserve_default_artifact_directory,
    resolve_storage_directory,
)
from query_autocomplete.binary_format import (
    DOCUMENTS_FILENAME,
    MANIFEST_FILENAME,
    PREFIX_FILENAME,
    load_binary_index,
    read_documents_jsonl,
    read_manifest,
)
from query_autocomplete.builder import compile_index, write_compiled_index
from query_autocomplete.config import BuildConfig, NormalizationConfig, QualityProfile, SuggestConfig, apply_quality_profile
from query_autocomplete.input_types import DocumentLike, coerce_documents
from query_autocomplete.indexing.prefix_index import PrefixIndex
from query_autocomplete.models import BinaryIndexData, Document, SuggestionDiagnostic
from query_autocomplete.reranking.base import BaseReranker
from query_autocomplete.segments import Segment, ServingView, compile_segment, make_view, segment_from_compiled
from query_autocomplete.preprocessing.preprocess import tokenize_text


_NOT_BUILT_MESSAGE = (
    "This Autocomplete has no index. Create one with Autocomplete.create(documents) "
    "or load a saved one with Autocomplete.load(path)."
)


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


class Autocomplete:
    """In-process autocomplete index built from your own text.

    Typical use::

        index = Autocomplete.create(["how to build a deck", "how to build a desk"])
        index.suggest("how to bu")             # ['how to build a deck', ...]
        index.add_documents(["how to bake bread"])   # searchable immediately
        index.save("my-index")                 # later: Autocomplete.load("my-index")

    The index is served from a large *base* segment plus small segments holding documents
    added since; those are folded into the base by a background compaction. ``suggest``
    never blocks on adds or compactions and is safe to call from many threads at once.
    """

    def __init__(
        self,
        documents: Iterable[DocumentLike] = (),
        *,
        build_config: BuildConfig | None = None,
        suggest_config: SuggestConfig | None = None,
        quality_profile: QualityProfile = "balanced",
    ) -> None:
        self._build_config, self._suggest_config = apply_quality_profile(
            quality_profile,
            build_config=build_config,
            suggest_config=suggest_config,
        )
        self._lock = threading.RLock()
        # Serializes compactions (background or explicit) with each other.
        self._compaction_mutex = threading.Lock()
        self._documents: dict[int, Document] = {}
        self._next_key = 0
        self._base: Segment | None = None
        self._frozen: list[Segment] = []
        self._live: Segment | None = None
        self._live_keys: list[int] = []
        self._base_dirty = False
        self._view: ServingView = make_view(None, ())
        self._built = False
        self._auto_compact = True
        self._compaction_thread: threading.Thread | None = None
        self._compaction_error: BaseException | None = None
        # Called with (base segment, documents it contains) after every new base; the
        # SQLite store uses it to persist the compacted index.
        self._on_new_base: Callable[[Segment, list[Document]], None] | None = None
        self._register(coerce_documents(documents))

    @classmethod
    def create(
        cls,
        documents: Iterable[DocumentLike],
        *,
        build_config: BuildConfig | None = None,
        suggest_config: SuggestConfig | None = None,
        quality_profile: QualityProfile = "balanced",
        max_generated_words: int | None = None,
        phrase_min_count: int | None = None,
    ) -> Autocomplete:
        """Build an index from ``documents``.

        ``documents`` is any iterable (a generator works) of strings, ``Document`` objects,
        or ``pathlib.Path`` objects pointing at plain-text files. ``quality_profile`` picks
        tuned defaults; ``build_config`` / ``suggest_config`` override individual settings.
        """
        engine = cls(
            documents,
            build_config=build_config,
            suggest_config=suggest_config,
            quality_profile=quality_profile,
        )
        engine._build(max_generated_words=max_generated_words, phrase_min_count=phrase_min_count)
        return engine

    @classmethod
    def load(
        cls,
        path: str | Path,
    ) -> Autocomplete:
        """Load an index previously written with :meth:`save`."""
        artifact_dir = resolve_storage_directory(path)
        if not artifact_dir.exists() or not artifact_dir.is_dir():
            raise FileNotFoundError(f"Artifact directory not found: {artifact_dir}")
        manifest = read_manifest(artifact_dir / MANIFEST_FILENAME)
        config_data = dict(manifest["config"])
        build_data = dict(config_data.get("build", {}))
        suggest_data = dict(config_data.get("suggest", {}))
        normalization_data = build_data.get("normalization", {})
        build_config = BuildConfig(**{**build_data, "normalization": NormalizationConfig(**normalization_data)})
        suggest_config = SuggestConfig(**suggest_data)
        data = load_binary_index(artifact_dir, prefix_to_block={})
        prefix_index = PrefixIndex()
        prefix_index.load(artifact_dir / manifest["files"].get("prefix_trie", PREFIX_FILENAME))
        entries = read_documents_jsonl(artifact_dir / manifest["files"].get("documents", DOCUMENTS_FILENAME))
        return cls._from_segments(
            data,
            prefix_index=prefix_index,
            base_documents=[document for document, in_base in entries if in_base],
            extra_documents=[document for document, in_base in entries if not in_base],
            build_config=build_config,
            suggest_config=suggest_config,
        )

    # ------------------------------------------------------------------ properties

    @property
    def build_config(self) -> BuildConfig:
        """The build settings this index was compiled with."""
        return self._build_config

    @property
    def suggest_config(self) -> SuggestConfig:
        """The default query settings used when ``suggest`` gets no ``suggest_config``."""
        return self._suggest_config

    @property
    def document_count(self) -> int:
        """Number of documents currently in the index."""
        return len(self._documents)

    @property
    def segment_count(self) -> int:
        """Segments a query consults right now (1 when everything is compacted)."""
        return self._view.segment_count

    # ------------------------------------------------------------------ documents

    def export_documents(self) -> list[Document]:
        """Return copies of the source documents, in insertion order."""
        with self._lock:
            return [replace(document) for document in self._documents.values()]

    def add_documents(self, documents: Iterable[DocumentLike]) -> int:
        """Add documents; they are searchable as soon as this returns.

        Only the small live segment is recompiled, so the cost depends on how much was
        added recently, not on the size of the whole index. Returns the number added.
        """
        added = [document for document in coerce_documents(documents) if document.text]
        if not added:
            return 0
        with self._lock:
            self._require_built()
            self._raise_compaction_error_locked()
            self._live_keys.extend(self._register(added))
            self._rebuild_live_locked()
            self._publish_locked()
            self._schedule_compaction_locked()
        return len(added)

    def remove_document(self, doc_id: str, *, wait: bool = False) -> int:
        """Remove every document with ``doc_id``; returns how many were removed.

        Recently added documents disappear from suggestions immediately. Content that is
        already in the base index disappears once the background compaction finishes;
        pass ``wait=True`` to block until it is gone (e.g. for personal data).
        """
        with self._lock:
            self._require_built()
            self._raise_compaction_error_locked()
            keys = [key for key, document in self._documents.items() if document.doc_id == doc_id]
            if not keys:
                return 0
            for key in keys:
                del self._documents[key]
            removed = set(keys)
            if any(key in removed for key in self._live_keys):
                self._live_keys = [key for key in self._live_keys if key not in removed]
                self._rebuild_live_locked()
            rebuilt_frozen: list[Segment] = []
            for segment in self._frozen:
                if segment.document_keys & removed:
                    replacement = self._compile_keys(sorted(segment.document_keys - removed))
                    if replacement is not None:
                        rebuilt_frozen.append(replacement)
                else:
                    rebuilt_frozen.append(segment)
            self._frozen = rebuilt_frozen
            if self._base is not None and self._base.document_keys & removed:
                self._base_dirty = True
            self._publish_locked()
            needs_base_rebuild = self._base_dirty
            if not wait:
                self._schedule_compaction_locked()
        if wait and needs_base_rebuild:
            self.compact()
        return len(keys)

    def compact(self) -> None:
        """Fold every segment into a fresh base index now, blocking until done.

        Normally unnecessary: compaction runs in the background when needed. Useful
        before a deploy snapshot, or to guarantee removed content is gone.
        """
        with self._lock:
            self._require_built()
        with self._compaction_mutex:
            while self._compact_once() is False:
                pass
        with self._lock:
            self._raise_compaction_error_locked()

    # ------------------------------------------------------------------ persistence

    def save(self, path: str | Path | None = None) -> Path:
        """Write the index and its source documents to ``path``; return the directory.

        Without ``path`` a new uniquely named directory is created under
        ``./.query_autocomplete_artifacts``; the returned path is the only way to find it.
        Content of removed documents is never written: if the base still holds some, it
        is compacted first.
        """
        with self._lock:
            self._require_built()
            needs_compaction = self._base_dirty or self._base is None
        if needs_compaction:
            self.compact()
        with self._lock:
            base = self._base
            if base is None:
                raise RuntimeError("Cannot save an index that has no documents.")
            entries = [(document, key in base.document_keys) for key, document in self._documents.items()]
            documents = [document for document, _in_base in entries]
            output_dir = reserve_default_artifact_directory(documents) if path is None else resolve_storage_directory(path)
            write_compiled_index(base.compiled, prefix_index=base.prefix_index, output_dir=output_dir, documents=entries)
            return output_dir

    def warm(self, sample_query: str = "a", *, topk: int = 1) -> None:
        """Initialize runtime query structures before serving real traffic."""
        self.suggest(sample_query, topk=topk)

    # ------------------------------------------------------------------ queries

    def suggest(
        self,
        text: str,
        *,
        topk: int | None = None,
        max_words: int | None = None,
        suggest_config: SuggestConfig | None = None,
        reranker: BaseReranker | None = None,
    ) -> list[str]:
        """Return up to ``topk`` completions for what the user has typed so far.

        ``text`` is the raw search-box contents. A trailing space means "the last word is
        finished, suggest what comes next"; otherwise the last word is treated as a prefix
        and may be typo-corrected. ``max_words`` caps how many words are added.
        """
        items = self.inspect(text, topk=topk, max_words=max_words, suggest_config=suggest_config)
        ordered = [item.text for item in items]
        if reranker is None:
            return ordered
        tk = len(ordered)
        return reranker.rerank(text, ordered)[:tk]

    def inspect(
        self,
        text: str,
        *,
        topk: int | None = None,
        max_words: int | None = None,
        suggest_config: SuggestConfig | None = None,
        reranker: BaseReranker | None = None,
    ) -> list[SuggestionDiagnostic]:
        """Like :meth:`suggest`, but return scores and the reasoning behind each suggestion."""
        if not isinstance(text, str):
            raise TypeError(f"suggest() expects the query as a str, got {type(text).__name__}.")
        if not self._built:
            raise RuntimeError(_NOT_BUILT_MESSAGE)
        # One attribute read: the view is immutable and replaced as a whole on change, so
        # queries need no lock and never see a half-applied add or compaction.
        view = self._view
        build_config = self._build_config
        config = suggest_config if suggest_config is not None else self._suggest_config
        tk = max(1, int(topk if topk is not None else config.default_top_k))
        mw = max(1, int(max_words if max_words is not None else config.max_suggestion_words))
        self._warn_if_suggest_exceeds_build_limits(text, build_config=build_config, max_words=mw, suggest_config=config)
        bias = _clamp01(float(config.default_length_bias))
        diagnostics = view.inspect(text, topk=tk, max_words=mw, prefer_long=bias, suggest_config=config)
        if reranker is None:
            return diagnostics[:tk]
        ordered_texts = reranker.rerank(text, [item.text for item in diagnostics])[:tk]
        by_text = {item.text: item for item in diagnostics}
        return [by_text[item] for item in ordered_texts if item in by_text]

    # ------------------------------------------------------------------ internals

    def _collapse_prefix_ladders(
        self, items: list[SuggestionDiagnostic], *, suggest_config: SuggestConfig
    ) -> list[SuggestionDiagnostic]:
        runtimes = self._view.runtimes
        return runtimes[0].collapse_prefix_ladders(items, suggest_config=suggest_config) if runtimes else items

    def _score_text(self, text: str) -> float:
        """Language-model log-probability of ``text`` under the whole index."""
        runtimes = self._view.runtimes
        return runtimes[0].scorer.score(text) if runtimes else 0.0

    def _build(
        self,
        max_generated_words: int | None = None,
        phrase_min_count: int | None = None,
    ) -> None:
        with self._lock:
            if not self._documents:
                raise ValueError("Cannot build with no documents; provide at least one non-empty source.")
            overrides: dict[str, int] = {
                "max_generated_words": max(
                    1,
                    int(max_generated_words if max_generated_words is not None else self._build_config.max_generated_words),
                )
            }
            if phrase_min_count is not None:
                overrides["phrase_min_count"] = max(1, int(phrase_min_count))
            self._build_config = replace(self._build_config, **overrides)
            keyed = list(self._documents.items())
            compiled, prefix_index, stats = compile_index(
                [document for _key, document in keyed],
                build_config=self._build_config,
                suggest_config=self._suggest_config,
            )
            self._base = segment_from_compiled(
                compiled,
                prefix_index=prefix_index,
                build_config=self._build_config,
                suggest_config=self._suggest_config,
                document_keys=frozenset(key for key, _document in keyed),
                word_count=stats.token_pos_post_prune,
            )
            self._built = True
            self._publish_locked()
            self._notify_new_base_locked()

    @classmethod
    def _from_segments(
        cls,
        compiled: BinaryIndexData | None,
        *,
        prefix_index: PrefixIndex | None,
        base_documents: list[Document],
        extra_documents: list[Document],
        build_config: BuildConfig,
        suggest_config: SuggestConfig,
        base_is_dirty: bool = False,
        on_new_base: Callable[[Segment, list[Document]], None] | None = None,
        auto_compact: bool = True,
    ) -> Autocomplete:
        """Assemble an engine from an already compiled base plus documents added after it."""
        engine = cls([], build_config=build_config, suggest_config=suggest_config)
        engine._on_new_base = on_new_base
        engine._auto_compact = auto_compact
        with engine._lock:
            base_keys = engine._register(base_documents)
            extra_keys = engine._register(extra_documents)
            if compiled is not None:
                if prefix_index is None:
                    prefix_index = PrefixIndex()
                    prefix_index.build(compiled.prefix_to_block)
                engine._base = segment_from_compiled(
                    compiled,
                    prefix_index=prefix_index,
                    build_config=build_config,
                    suggest_config=suggest_config,
                    document_keys=frozenset(base_keys),
                )
                engine._live_keys = extra_keys
                engine._base_dirty = base_is_dirty
            else:
                # No compiled base yet: everything waits for the first build.
                engine._live_keys = base_keys + extra_keys
            engine._built = True
            if engine._base is None and engine._documents:
                engine._live_keys = []
                engine._compact_locked_now()
            else:
                engine._rebuild_live_locked()
                engine._publish_locked()
                engine._schedule_compaction_locked()
        return engine

    def _register(self, documents: Iterable[Document]) -> list[int]:
        keys: list[int] = []
        for document in documents:
            key = self._next_key
            self._next_key += 1
            self._documents[key] = document
            keys.append(key)
        return keys

    def _compile_keys(self, keys: Iterable[int]) -> Segment | None:
        return compile_segment(
            [(key, self._documents[key]) for key in keys if key in self._documents],
            build_config=self._build_config,
            suggest_config=self._suggest_config,
        )

    def _rebuild_live_locked(self) -> None:
        self._live = self._compile_keys(self._live_keys)
        if self._live is not None and self._live.word_count > self._build_config.live_segment_max_words:
            # Freeze it: later adds start a new small live segment instead of recompiling
            # this one again and again.
            self._frozen.append(self._live)
            self._live = None
            self._live_keys = []
            if len(self._frozen) > self._build_config.max_frozen_segments:
                merged_keys = sorted(set().union(*(segment.document_keys for segment in self._frozen)))
                merged = self._compile_keys(merged_keys)
                self._frozen = [merged] if merged is not None else []

    def _publish_locked(self) -> None:
        extra = [*self._frozen, *([self._live] if self._live is not None else [])]
        self._view = make_view(self._base, extra)

    def _needs_compaction_locked(self) -> bool:
        # The live segment alone never triggers a compaction (it is cheap to keep); a
        # base still holding removed content or frozen segments waiting to be folded in do.
        return self._base_dirty or bool(self._frozen)

    def _schedule_compaction_locked(self) -> None:
        if not self._auto_compact or not self._needs_compaction_locked():
            return
        if self._compaction_thread is not None:
            return
        thread = threading.Thread(target=self._compaction_worker, name="query-autocomplete-compaction", daemon=True)
        self._compaction_thread = thread
        thread.start()

    def _compaction_worker(self) -> None:
        try:
            with self._compaction_mutex:
                while self._compact_once() is False:
                    pass
        except BaseException as exc:  # noqa: BLE001 - re-raised on the next write call
            with self._lock:
                self._compaction_error = exc
        finally:
            with self._lock:
                self._compaction_thread = None
                if self._compaction_error is None:
                    # Writes that arrived while compacting may need another round.
                    self._schedule_compaction_locked()

    def _compact_once(self) -> bool | None:
        """One compaction attempt. None: nothing to do; True: done; False: retry.

        Compiles outside the lock so queries and adds continue meanwhile. The result is
        discarded (False) if a document it includes was removed while it compiled.
        """
        with self._lock:
            if not self._needs_compaction_locked():
                return None
            snapshot = list(self._documents.items())
        segment = (
            compile_segment(snapshot, build_config=self._build_config, suggest_config=self._suggest_config)
            if snapshot
            else None
        )
        with self._lock:
            if any(key not in self._documents for key, _document in snapshot):
                return False
            self._install_base_locked(segment, included=frozenset(key for key, _document in snapshot))
        return True

    def _compact_locked_now(self) -> None:
        keyed = list(self._documents.items())
        segment = compile_segment(keyed, build_config=self._build_config, suggest_config=self._suggest_config)
        self._install_base_locked(segment, included=frozenset(key for key, _document in keyed))

    def _install_base_locked(self, segment: Segment | None, *, included: frozenset[int]) -> None:
        self._base = segment
        self._base_dirty = False
        self._frozen = []
        self._live_keys = [key for key in self._documents if key not in included]
        self._rebuild_live_locked()
        self._publish_locked()
        self._notify_new_base_locked()

    def _notify_new_base_locked(self) -> None:
        if self._on_new_base is None:
            return
        base = self._base
        if base is None:
            return
        documents = [self._documents[key] for key in self._documents if key in base.document_keys]
        self._on_new_base(base, documents)

    def _raise_compaction_error_locked(self) -> None:
        error = self._compaction_error
        if error is not None:
            self._compaction_error = None
            raise RuntimeError("Background compaction failed; see the chained exception.") from error

    def _require_built(self) -> None:
        if not self._built:
            raise RuntimeError(_NOT_BUILT_MESSAGE)

    def _warn_if_suggest_exceeds_build_limits(
        self,
        text: str,
        *,
        build_config: BuildConfig,
        max_words: int,
        suggest_config: SuggestConfig,
    ) -> None:
        # stacklevel=4: warn() <- this method <- _prepare_query <- suggest/inspect <- caller.
        if max_words > build_config.max_generated_words:
            warnings.warn(
                "suggest(max_words=...) exceeds the index build budget: "
                f"max_words={max_words}, BuildConfig.max_generated_words={build_config.max_generated_words}. "
                "Rebuild with a larger max_generated_words value if you want longer continuations to be part of the "
                "build-time artifact budget.",
                UserWarning,
                stacklevel=4,
            )
        fragment = self._query_fragment(text, build_config)
        if fragment and len(fragment) > build_config.max_indexed_prefix_chars:
            warnings.warn(
                "The current query fragment is longer than the indexed prefix budget: "
                f"fragment length={len(fragment)}, BuildConfig.max_indexed_prefix_chars="
                f"{build_config.max_indexed_prefix_chars}. Partial-token lookup may not find completions "
                "past that prefix length; rebuild with a larger max_indexed_prefix_chars value for deeper "
                "partial-token matching.",
                UserWarning,
                stacklevel=4,
            )
        if suggest_config.token_branch_limit > build_config.top_next_tokens:
            warnings.warn(
                "SuggestConfig.token_branch_limit exceeds the token fanout stored at build time: "
                f"token_branch_limit={suggest_config.token_branch_limit}, BuildConfig.top_next_tokens="
                f"{build_config.top_next_tokens}. Rebuild with a larger top_next_tokens value if you want "
                "more token branches available at serving time.",
                UserWarning,
                stacklevel=4,
            )
        if suggest_config.phrase_branch_limit > build_config.top_next_phrases:
            warnings.warn(
                "SuggestConfig.phrase_branch_limit exceeds the phrase fanout stored at build time: "
                f"phrase_branch_limit={suggest_config.phrase_branch_limit}, BuildConfig.top_next_phrases="
                f"{build_config.top_next_phrases}. Rebuild with a larger top_next_phrases value if you want "
                "more phrase branches available at serving time.",
                UserWarning,
                stacklevel=4,
            )

    @staticmethod
    def _query_fragment(text: str, build_config: BuildConfig) -> str:
        if not text or text[-1].isspace():
            return ""
        tokens = tokenize_text(text, config=build_config.normalization)
        return tokens[-1] if tokens else ""


__all__ = ["Autocomplete", "ARTIFACT_VERSION", "_clamp01"]
