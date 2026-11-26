from __future__ import annotations

import threading
import warnings
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Iterable

from query_autocomplete.artifacts import (
    ARTIFACT_VERSION,
    reserve_default_artifact_directory,
    resolve_storage_directory,
)
from query_autocomplete.binary_format import (
    MANIFEST_FILENAME,
    PREFIX_FILENAME,
    load_binary_index,
    read_manifest,
)
from query_autocomplete.builder import compile_index, write_compiled_index
from query_autocomplete.config import BuildConfig, NormalizationConfig, QualityProfile, SuggestConfig, apply_quality_profile
from query_autocomplete.input_types import DocumentLike, coerce_documents
from query_autocomplete.indexing.prefix_index import PrefixIndex
from query_autocomplete.models import BinaryIndexData, Document, SuggestionDiagnostic
from query_autocomplete.reranking.base import BaseReranker
from query_autocomplete.runtime import RuntimeIndex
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
        index.suggest("how to bu")      # ['how to build a deck', 'how to build a desk', ...]
        index.save("my-index")          # later: Autocomplete.load("my-index")

    Building is done once (``create`` or ``load``); ``suggest`` is then safe to call from
    many threads at the same time.
    """

    def __init__(
        self,
        documents: Iterable[DocumentLike],
        *,
        build_config: BuildConfig | None = None,
        suggest_config: SuggestConfig | None = None,
        quality_profile: QualityProfile = "balanced",
    ) -> None:
        self._documents = coerce_documents(documents)
        self._build_config, self._suggest_config = apply_quality_profile(
            quality_profile,
            build_config=build_config,
            suggest_config=suggest_config,
        )
        self._runtime: RuntimeIndex | None = None
        self._compiled: BinaryIndexData | None = None
        self._prefix_index = PrefixIndex()
        self._manifest: dict[str, Any] | None = None
        self._built = False
        self._promotable_documents = True
        self._lock = threading.RLock()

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
        engine = cls._from_compiled(
            data,
            build_config=build_config,
            suggest_config=suggest_config,
            prefix_index=prefix_index,
        )
        engine._manifest = manifest
        engine._promotable_documents = False
        return engine

    def _build(
        self,
        max_generated_words: int | None = None,
        phrase_min_count: int | None = None,
        *,
        build_config: BuildConfig | None = None,
    ) -> None:
        with self._lock:
            if not self._documents:
                raise ValueError("Cannot build with no documents; provide at least one non-empty source.")
            base_config = build_config if build_config is not None else self._build_config
            overrides = {
                "max_generated_words": max(
                    1,
                    int(max_generated_words if max_generated_words is not None else base_config.max_generated_words),
                )
            }
            if phrase_min_count is not None:
                overrides["phrase_min_count"] = max(1, int(phrase_min_count))
            config = replace(base_config, **overrides)
            compiled, prefix_index, _stats = compile_index(self._documents, build_config=config, suggest_config=self._suggest_config)
            compiled.metadata["config"] = {"build": asdict(config), "suggest": asdict(self._suggest_config)}
            self._build_config = config
            self._compiled = compiled
            self._runtime = RuntimeIndex(
                compiled,
                build_config=config,
                suggest_config=self._suggest_config,
                prefix_index=prefix_index,
            )
            self._prefix_index = prefix_index
            self._manifest = compiled.metadata
            self._built = True

    @property
    def build_config(self) -> BuildConfig:
        """The build settings this index was compiled with."""
        return self._build_config

    @property
    def suggest_config(self) -> SuggestConfig:
        """The default query settings used when ``suggest`` gets no ``suggest_config``."""
        return self._suggest_config

    def export_documents(self) -> list[Document]:
        """Return copies of the source documents (empty for an index loaded from disk)."""
        return [replace(document) for document in self._documents]

    def save(self, path: str | Path | None = None) -> Path:
        """Write the compiled index to ``path`` and return the artifact directory.

        Without ``path`` a new uniquely named directory is created under
        ``./.query_autocomplete_artifacts``; the returned path is the only way to find it.
        """
        with self._lock:
            if not self._built or self._compiled is None:
                raise RuntimeError(_NOT_BUILT_MESSAGE)
            output_dir = reserve_default_artifact_directory(self._documents) if path is None else resolve_storage_directory(path)
            write_compiled_index(self._compiled, prefix_index=self._prefix_index, output_dir=output_dir)
            return output_dir

    def warm(self, sample_query: str = "a", *, topk: int = 1) -> None:
        """Initialize runtime query structures before serving real traffic."""
        self.suggest(sample_query, topk=topk)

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
        runtime, config, tk, mw, bias = self._prepare_query(
            text,
            topk=topk,
            max_words=max_words,
            suggest_config=suggest_config,
        )
        ordered = runtime.suggest(text, topk=tk, max_words=mw, prefer_long=bias, suggest_config=config)
        if reranker is None:
            return ordered[:tk]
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
        runtime, config, tk, mw, bias = self._prepare_query(
            text,
            topk=topk,
            max_words=max_words,
            suggest_config=suggest_config,
        )
        diagnostics = runtime.inspect(text, topk=tk, max_words=mw, prefer_long=bias, suggest_config=config)
        if reranker is None:
            return diagnostics[:tk]
        ordered_texts = reranker.rerank(text, [item.text for item in diagnostics])[:tk]
        by_text = {item.text: item for item in diagnostics}
        return [by_text[item] for item in ordered_texts if item in by_text]

    def _prepare_query(
        self,
        text: str,
        *,
        topk: int | None,
        max_words: int | None,
        suggest_config: SuggestConfig | None,
    ) -> tuple[RuntimeIndex, SuggestConfig, int, int, float]:
        if not isinstance(text, str):
            raise TypeError(f"suggest() expects the query as a str, got {type(text).__name__}.")
        # Only grab the current index under the lock. Querying a RuntimeIndex is read-only,
        # so concurrent suggest() calls (e.g. from a threaded web server) run in parallel
        # instead of queueing behind one another.
        with self._lock:
            if not self._built or self._runtime is None:
                raise RuntimeError(_NOT_BUILT_MESSAGE)
            runtime = self._runtime
            build_config = self._build_config
            config = suggest_config if suggest_config is not None else self._suggest_config
        tk = max(1, int(topk if topk is not None else config.default_top_k))
        mw = max(1, int(max_words if max_words is not None else config.max_suggestion_words))
        self._warn_if_suggest_exceeds_build_limits(text, build_config=build_config, max_words=mw, suggest_config=config)
        bias = _clamp01(float(config.default_length_bias))
        return runtime, config, tk, mw, bias

    @classmethod
    def _from_compiled(
        cls,
        compiled: BinaryIndexData,
        *,
        build_config: BuildConfig,
        suggest_config: SuggestConfig,
        prefix_index: PrefixIndex | None = None,
    ) -> Autocomplete:
        engine = cls([], build_config=build_config, suggest_config=suggest_config)
        if prefix_index is None:
            prefix_index = PrefixIndex()
            prefix_index.build(compiled.prefix_to_block)
        engine._runtime = RuntimeIndex(
            compiled,
            build_config=build_config,
            suggest_config=suggest_config,
            prefix_index=prefix_index,
        )
        engine._compiled = compiled
        engine._prefix_index = prefix_index
        engine._manifest = compiled.metadata
        engine._built = True
        return engine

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
