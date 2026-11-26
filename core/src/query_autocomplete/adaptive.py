from __future__ import annotations

import secrets
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, replace as dataclass_replace
from sys import getsizeof
from typing import Any, Iterable

from query_autocomplete.adaptive_storage import BaseStore, DuplicateDocument, StoreRecord, open_store
from query_autocomplete.binary_format import IncompatibleIndexError
from query_autocomplete.config import BuildConfig, QualityProfile, SuggestConfig, apply_quality_profile
from query_autocomplete.engine import Autocomplete
from query_autocomplete.input_types import DocumentLike, coerce_documents
from query_autocomplete.models import BinaryIndexData, Document, SuggestionDiagnostic
from query_autocomplete.reranking.base import BaseReranker
from query_autocomplete.segments import Segment


_ENGINE_CACHE_LOCK = threading.Lock()
_ENGINE_CACHE_MAX_SIZE = 8
_ENGINE_CACHE_MAX_BYTES = 256 * 1024 * 1024

# One lock per database, shared by every AdaptiveStore object opened on it in this
# process, so concurrent writers through different objects stay ordered.
_STORE_LOCKS: dict[str, threading.RLock] = {}
_STORE_LOCKS_GUARD = threading.Lock()


def _store_lock(cache_key: str) -> threading.RLock:
    with _STORE_LOCKS_GUARD:
        lock = _STORE_LOCKS.get(cache_key)
        if lock is None:
            lock = _STORE_LOCKS[cache_key] = threading.RLock()
        return lock


def _compiled_approx_bytes(compiled: BinaryIndexData) -> int:
    total = getsizeof(compiled)
    total += len(compiled.vocab_strings)
    total += sum(getsizeof(entry) for entry in compiled.vocab_entries)
    total += getsizeof(compiled.serve_scores) + (len(compiled.serve_scores) * 4)
    total += getsizeof(compiled.token_postings)
    total += sum(getsizeof(block) + (len(block) * 16) for block in compiled.token_postings)
    total += getsizeof(compiled.phrase_entries) + sum(getsizeof(phrase) + (len(phrase.token_ids) * 4) for phrase in compiled.phrase_entries)
    total += getsizeof(compiled.context_edges)
    total += sum(getsizeof(key) + getsizeof(edges) + (len(edges) * 16) for key, edges in compiled.context_edges.items())
    total += getsizeof(compiled.prefix_to_block) + sum(len(key.encode("utf-8")) + 8 for key in compiled.prefix_to_block)
    total += getsizeof(compiled.scorer_payload) + getsizeof(compiled.metadata)
    return total


def _compiled_index_approx_bytes(engine: Any) -> int:
    base = getattr(engine, "_base", None)
    if base is None:
        return 1
    return max(1, _compiled_approx_bytes(base.compiled))


class _EngineCache:
    """Process-wide LRU of serving engines, keyed by database.

    Engines can always be rebuilt from the database (it holds every document), so
    evicting one only costs a reload on its next query.
    """

    def __init__(self, *, max_size: int, max_bytes: int) -> None:
        self._entries: OrderedDict[Any, tuple[Any, int]] = OrderedDict()
        self._max_size = max(1, int(max_size))
        self._max_bytes = max(1, int(max_bytes))
        self._bytes = 0

    def get(self, key: Any) -> Any | None:
        entry = self._entries.get(key)
        if entry is None:
            return None
        self._entries.move_to_end(key)
        return entry[0]

    def put(self, key: Any, engine: Any) -> None:
        old = self._entries.pop(key, None)
        if old is not None:
            self._bytes -= old[1]
        size = _compiled_index_approx_bytes(engine)
        self._entries[key] = (engine, size)
        self._bytes += size
        self._evict()

    def pop(self, key: Any) -> Any | None:
        entry = self._entries.pop(key, None)
        if entry is None:
            return None
        self._bytes -= entry[1]
        return entry[0]

    def invalidate(self, predicate) -> None:
        for key in [key for key in self._entries if predicate(key)]:
            self.pop(key)

    def clear(self) -> None:
        self._entries.clear()
        self._bytes = 0

    def __len__(self) -> int:
        return len(self._entries)

    @property
    def byte_size(self) -> int:
        return self._bytes

    def _evict(self) -> None:
        while self._entries and (len(self._entries) > self._max_size or self._bytes > self._max_bytes):
            _key, (_engine, size) = self._entries.popitem(last=False)
            self._bytes -= size


_ENGINE_CACHE = _EngineCache(max_size=_ENGINE_CACHE_MAX_SIZE, max_bytes=_ENGINE_CACHE_MAX_BYTES)


@dataclass(frozen=True)
class IngestResult:
    inserted_count: int
    duplicate_doc_ids: tuple[str, ...]
    duplicate_texts: tuple[DuplicateDocument, ...]


@dataclass(frozen=True)
class DeleteResult:
    deleted_count: int


class AdaptiveStore:
    """A persistent document collection with an autocomplete index that keeps up with it.

    Documents live in SQLite. Added documents are searchable as soon as
    :meth:`add_documents` returns; the compiled index is folded together and persisted
    by a background compaction, and reopening the store resumes from that index plus
    whatever was added after it.
    """

    def __init__(self, store: BaseStore, *, record: StoreRecord | None = None) -> None:
        self._store = store
        self._record = record
        self._lock = _store_lock(store.cache_key())

    @classmethod
    def open(
        cls,
        store_url: str,
        *,
        build_config: BuildConfig | None = None,
        suggest_config: SuggestConfig | None = None,
        quality_profile: QualityProfile = "balanced",
        phrase_min_count: int | None = None,
    ) -> AdaptiveStore:
        """Open (or create) a document store at ``store_url``."""
        store = open_store(store_url)
        store.create_schema()
        build, suggest = apply_quality_profile(
            quality_profile,
            build_config=build_config,
            suggest_config=suggest_config,
        )
        if phrase_min_count is not None:
            build = dataclass_replace(build, phrase_min_count=max(1, int(phrase_min_count)))
        record = store.open_record(build_config=build, suggest_config=suggest)
        if (build_config is not None or suggest_config is not None or phrase_min_count is not None) and (
            record.build_config != build or record.suggest_config != suggest
        ):
            raise ValueError("Adaptive store already exists with a different config.")
        return cls(store, record=record)

    @classmethod
    def open_or_create(
        cls,
        store_url: str,
        *,
        build_config: BuildConfig | None = None,
        suggest_config: SuggestConfig | None = None,
        quality_profile: QualityProfile = "balanced",
        phrase_min_count: int | None = None,
    ) -> AdaptiveStore:
        return cls.open(
            store_url,
            build_config=build_config,
            suggest_config=suggest_config,
            quality_profile=quality_profile,
            phrase_min_count=phrase_min_count,
        )

    @classmethod
    def import_autocomplete(cls, store_url: str, *, engine: Autocomplete) -> AdaptiveStore:
        """Create a store holding the documents of an existing ``Autocomplete``."""
        documents = engine.export_documents()
        if not documents:
            raise ValueError("Cannot import an Autocomplete that has no documents.")
        store = cls.open(store_url, build_config=engine.build_config, suggest_config=engine.suggest_config)
        store.add_documents(documents)
        return store

    # ------------------------------------------------------------------ documents

    def add_documents(self, documents: Iterable[DocumentLike]) -> IngestResult:
        """Store documents and make them searchable immediately."""
        with self._lock:
            eligible = [self._prepare_document(doc) for doc in coerce_documents(documents) if doc.text]
            if not eligible:
                return IngestResult(inserted_count=0, duplicate_doc_ids=(), duplicate_texts=())
            self._ensure_record()
            t0 = time.perf_counter()
            result = self._store.insert_documents(eligible)
            if result.inserted:
                engine = self._cached_engine()
                if engine is not None:
                    engine.add_documents(result.inserted)
            ingest_ms = int((time.perf_counter() - t0) * 1000)
            self._store.insert_ingest_log(attempted=len(eligible), inserted=result.inserted_count, ingest_ms=ingest_ms)
            return IngestResult(
                inserted_count=result.inserted_count,
                duplicate_doc_ids=result.duplicate_doc_ids,
                duplicate_texts=result.duplicate_texts,
            )

    def remove_document(self, doc_id: str, *, wait: bool = False) -> DeleteResult:
        """Delete a document.

        Recently added documents vanish from suggestions immediately; content already in
        the compiled index vanishes once the background compaction finishes. Pass
        ``wait=True`` to block until it is gone.
        """
        with self._lock:
            if self._record is None:
                return DeleteResult(deleted_count=0)
            result = self._store.delete_document(doc_id)
            if result.deleted_count == 0:
                return DeleteResult(deleted_count=0)
            engine = self._cached_engine()
        if engine is not None:
            engine.remove_document(doc_id, wait=wait)
        elif wait:
            # Not loaded in this process: loading builds from the current documents.
            self.compact()
        return DeleteResult(deleted_count=result.deleted_count)

    def list_documents(self) -> list[Document]:
        with self._lock:
            if self._record is None:
                return []
            return self._store.fetch_all_documents().documents

    def clear(self) -> None:
        """Delete every document and the compiled index; the database stays usable."""
        with self._lock:
            self._ensure_record()
            self._detach_engine()
            self._store.reset(build_config=self._build_config(), suggest_config=self._suggest_config())
            self._record = self._store.load_record()

    def delete(self) -> None:
        self.clear()

    def migrate(self, target_store_url: str) -> AdaptiveStore:
        migrated = AdaptiveStore.open(
            target_store_url,
            build_config=self._build_config(),
            suggest_config=self._suggest_config(),
        )
        migrated.add_documents(self.list_documents())
        return migrated

    def compact(self) -> None:
        """Fold all recent changes into the compiled index now and persist it."""
        engine = self._serving_engine()
        if engine is not None:
            engine.compact()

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
        return self.with_suggest_config(suggest_config or self._suggest_config()).suggest(
            text, topk=topk, max_words=max_words, reranker=reranker
        )

    def inspect(
        self,
        text: str,
        *,
        topk: int | None = None,
        max_words: int | None = None,
        suggest_config: SuggestConfig | None = None,
        reranker: BaseReranker | None = None,
    ) -> list[SuggestionDiagnostic]:
        return self.with_suggest_config(suggest_config or self._suggest_config()).inspect(
            text, topk=topk, max_words=max_words, reranker=reranker
        )

    def warm(self, sample_query: str = "a", *, topk: int = 1, suggest_config: SuggestConfig | None = None) -> None:
        """Load (or build) the serving index now so the first real query is fast."""
        self.with_suggest_config(suggest_config or self._suggest_config()).warm(sample_query, topk=topk)

    def with_suggest_config(self, suggest_config: SuggestConfig) -> AdaptiveAutocomplete:
        return AdaptiveAutocomplete(self, suggest_config=suggest_config)

    # ------------------------------------------------------------------ internals

    def _ensure_record(self) -> StoreRecord:
        if self._record is not None:
            return self._record
        self._record = self._store.open_record(build_config=BuildConfig(), suggest_config=SuggestConfig())
        return self._record

    def _build_config(self) -> BuildConfig:
        return self._record.build_config if self._record is not None else BuildConfig()

    def _suggest_config(self) -> SuggestConfig:
        return self._record.suggest_config if self._record is not None else SuggestConfig()

    def _cached_engine(self) -> Autocomplete | None:
        with _ENGINE_CACHE_LOCK:
            return _ENGINE_CACHE.get(self._store.cache_key())

    def _serving_engine(self) -> Autocomplete | None:
        engine = self._cached_engine()
        if engine is not None:
            return engine
        with self._lock:
            engine = self._cached_engine()
            if engine is not None:
                return engine
            if self._record is None:
                return None
            engine = self._load_engine_locked()
            with _ENGINE_CACHE_LOCK:
                _ENGINE_CACHE.put(self._store.cache_key(), engine)
            return engine

    def _load_engine_locked(self) -> Autocomplete:
        rows = self._store.fetch_documents_with_seq()
        compiled = None
        current = None
        try:
            current = self._store.load_current_index_record()
            if current is not None:
                compiled = self._store.load_compiled_index_binary(current.compiled_index_id)
        except IncompatibleIndexError:
            # Written by an incompatible version: it is only a cache of the documents,
            # so drop it and rebuild from them.
            self._store.clear_current_index()
            compiled = None
        base_documents = [document for _seq, document in rows]
        extra_documents: list[Document] = []
        dirty = False
        if compiled is not None and current is not None:
            info = dict(current.manifest.get("store") or {})
            max_seq = int(info.get("max_doc_seq", -1))
            base_documents = [document for seq, document in rows if seq <= max_seq]
            extra_documents = [document for seq, document in rows if seq > max_seq]
            # Fewer documents than the index was built from means some were deleted
            # after it was compiled; their content must be compacted away.
            dirty = len(base_documents) != int(info.get("doc_count", len(base_documents)))
        holder: dict[str, Autocomplete] = {}

        def on_new_base(segment: Segment, documents: list[Document]) -> None:
            self._persist_base(holder.get("engine"), segment, documents)

        record = self._record
        assert record is not None
        engine = Autocomplete._from_segments(
            compiled,
            prefix_index=None,
            base_documents=base_documents,
            extra_documents=extra_documents,
            build_config=current.build_config if current is not None and compiled is not None else record.build_config,
            suggest_config=current.suggest_config if current is not None and compiled is not None else record.suggest_config,
            base_is_dirty=dirty,
            on_new_base=on_new_base,
        )
        holder["engine"] = engine
        return engine

    def _persist_base(self, engine: Autocomplete | None, segment: Segment, documents: list[Document]) -> None:
        # Runs while the engine holds its own lock (possibly on a background thread), so
        # it must not take the store lock: an add holds the store lock while it waits for
        # the engine lock. It only touches the database, whose calls are self-contained.
        if engine is not None:
            with _ENGINE_CACHE_LOCK:
                current = _ENGINE_CACHE.get(self._store.cache_key())
            if current is not None and current is not engine:
                return  # superseded (store cleared or reloaded); never persist stale state
        record = self._store.load_record()
        seqs = {document.doc_id: seq for seq, document in self._store.fetch_documents_with_seq()}
        included = [seqs[document.doc_id] for document in documents if document.doc_id in seqs]
        store_info = {"max_doc_seq": max(included, default=-1), "doc_count": len(included)}
        self._store.replace_current_index(record, compiled=segment.compiled, store_info=store_info)
        metadata = dict(segment.compiled.metadata.get("metadata") or {})
        self._store.insert_build_history(
            doc_count=len(documents),
            segment_count_pre_prune=0,
            token_pos_pre_prune=segment.word_count,
            segment_count_post_prune=0,
            token_pos_post_prune=segment.word_count,
            vocab_size=int(metadata.get("vocab_size", len(segment.compiled.vocab_entries))),
            pruned_type_count=0,
            phrase_count=int(metadata.get("phrase_count", len(segment.compiled.phrase_entries))),
            compile_ms=segment.compile_ms,
            sample_suggest_ms=0,
        )

    def _detach_engine(self) -> None:
        with _ENGINE_CACHE_LOCK:
            engine = _ENGINE_CACHE.pop(self._store.cache_key())
        if engine is not None:
            engine._auto_compact = False
            engine._on_new_base = None
            # Wait for a compaction that may be finishing right now.
            with engine._compaction_mutex:
                pass

    @staticmethod
    def _prepare_document(document: Document) -> Document:
        return Document(
            text=document.text,
            doc_id=document.doc_id or secrets.token_urlsafe(12),
            metadata=dict(document.metadata),
        )


class AdaptiveAutocomplete:
    def __init__(self, store: AdaptiveStore, *, suggest_config: SuggestConfig | None = None) -> None:
        self._store = store
        self._suggest_config = suggest_config or SuggestConfig()

    def suggest(
        self,
        text: str,
        *,
        topk: int | None = None,
        max_words: int | None = None,
        reranker: BaseReranker | None = None,
    ) -> list[str]:
        engine = self._store._serving_engine()
        if engine is None:
            return []
        return engine.suggest(text, topk=topk, max_words=max_words, suggest_config=self._suggest_config, reranker=reranker)

    def inspect(
        self,
        text: str,
        *,
        topk: int | None = None,
        max_words: int | None = None,
        reranker: BaseReranker | None = None,
    ) -> list[SuggestionDiagnostic]:
        engine = self._store._serving_engine()
        if engine is None:
            return []
        return engine.inspect(text, topk=topk, max_words=max_words, suggest_config=self._suggest_config, reranker=reranker)

    def warm(self, sample_query: str = "a", *, topk: int = 1) -> None:
        engine = self._store._serving_engine()
        if engine is not None:
            engine.warm(sample_query, topk=topk)


__all__ = ["AdaptiveAutocomplete", "AdaptiveStore", "DeleteResult", "DuplicateDocument", "IngestResult"]
