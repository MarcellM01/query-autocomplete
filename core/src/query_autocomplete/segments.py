"""Base + live segments: add documents without rebuilding the whole index.

An index is served from a large, rarely rebuilt *base* segment plus a few small segments
holding documents added since the base was built. Small segments are cheap to compile,
so new documents become searchable in milliseconds; a background compaction later folds
everything back into a single base.

Every segment ranks its candidates with one shared language model whose counts are the
sum over all segments (see :class:`OverlayNgramScorer`), so scores from different
segments are directly comparable and can be merged into a single ranking.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import Sequence

from query_autocomplete.builder import compile_index
from query_autocomplete.config import BuildConfig, SuggestConfig
from query_autocomplete.indexing.prefix_index import PrefixIndex
from query_autocomplete.models import BinaryIndexData, Document, SuggestionDiagnostic
from query_autocomplete.preprocessing.preprocess import tokenize_text
from query_autocomplete.runtime import RuntimeIndex
from query_autocomplete.scoring.local_scorer import LocalNgramScorer, OverlayNgramScorer

# Candidates requested from each segment before merging, relative to topk. A segment's
# own top-k can miss items that win once all segments are ranked together.
_MERGE_OVERFETCH = 4
# How many top candidates the three-word rescoring considers (tuned on benchmarks/quality.py).
_RESCORE_POOL = 20


@dataclass(frozen=True)
class Segment:
    """One compiled, immutable slice of the corpus."""

    compiled: BinaryIndexData
    prefix_index: PrefixIndex
    runtime: RuntimeIndex
    scorer: LocalNgramScorer
    document_keys: frozenset[int]
    word_count: int
    compile_ms: int = 0


def compile_segment(
    keyed_documents: Sequence[tuple[int, Document]],
    *,
    build_config: BuildConfig,
    suggest_config: SuggestConfig,
) -> Segment | None:
    """Compile documents into a segment, or return None if they contain no usable text."""
    documents = [document for _key, document in keyed_documents if document.text]
    if not documents:
        return None
    started = time.perf_counter()
    try:
        compiled, prefix_index, stats = compile_index(documents, build_config=build_config, suggest_config=suggest_config)
    except ValueError as exc:
        if "no usable tokens" in str(exc):
            return None
        raise
    return segment_from_compiled(
        compiled,
        prefix_index=prefix_index,
        build_config=build_config,
        suggest_config=suggest_config,
        document_keys=frozenset(key for key, _document in keyed_documents),
        word_count=stats.token_pos_post_prune,
        compile_ms=int((time.perf_counter() - started) * 1000),
    )


def segment_from_compiled(
    compiled: BinaryIndexData,
    *,
    prefix_index: PrefixIndex,
    build_config: BuildConfig,
    suggest_config: SuggestConfig,
    document_keys: frozenset[int],
    word_count: int | None = None,
    compile_ms: int = 0,
) -> Segment:
    runtime = RuntimeIndex(compiled, build_config=build_config, suggest_config=suggest_config, prefix_index=prefix_index)
    scorer = runtime.scorer
    assert isinstance(scorer, LocalNgramScorer)
    if word_count is None:
        word_count = int(compiled.metadata.get("metadata", {}).get("token_count", 0) or sum(scorer.unigrams.values()))
    return Segment(
        compiled=compiled,
        prefix_index=prefix_index,
        runtime=runtime,
        scorer=scorer,
        document_keys=document_keys,
        word_count=int(word_count),
        compile_ms=compile_ms,
    )


@dataclass(frozen=True)
class ServingView:
    """An immutable set of segments that answers queries; replaced as a whole on change."""

    base: Segment | None
    extra: tuple[Segment, ...]
    runtimes: tuple[RuntimeIndex, ...]

    @property
    def is_empty(self) -> bool:
        return not self.runtimes

    @property
    def segment_count(self) -> int:
        return len(self.runtimes)

    def inspect(
        self,
        text: str,
        *,
        topk: int,
        max_words: int,
        prefer_long: float,
        suggest_config: SuggestConfig,
    ) -> list[SuggestionDiagnostic]:
        if not self.runtimes:
            return []
        primary = self.runtimes[0]
        rescore = suggest_config.trigram_weight > 0 and primary.scorer.has_trigrams
        if len(self.runtimes) == 1:
            if not rescore:
                return primary.inspect(
                    text, topk=topk, max_words=max_words, prefer_long=prefer_long, suggest_config=suggest_config
                )
            ranked = primary.inspect(
                text, topk=max(topk, _RESCORE_POOL), max_words=max_words, prefer_long=prefer_long, suggest_config=suggest_config
            )
        else:
            fetch = max(topk * _MERGE_OVERFETCH, topk + 10)
            best: dict[str, SuggestionDiagnostic] = {}
            for runtime in self.runtimes:
                for item in runtime.inspect(
                    text, topk=fetch, max_words=max_words, prefer_long=prefer_long, suggest_config=suggest_config
                ):
                    existing = best.get(item.text)
                    if existing is None or item.score > existing.score:
                        best[item.text] = item
            ranked = sorted(best.values(), key=lambda item: (-item.score, item.text))
        if rescore:
            ranked = self._rescore_with_trigrams(text, ranked[: max(topk, _RESCORE_POOL)], suggest_config)
        if suggest_config.collapse_prefix_ladders:
            ranked = primary.collapse_prefix_ladders(ranked, suggest_config=suggest_config, limit=topk)
        return ranked[:topk]

    def _rescore_with_trigrams(
        self, text: str, items: list[SuggestionDiagnostic], suggest_config: SuggestConfig
    ) -> list[SuggestionDiagnostic]:
        """Add ``trigram_weight`` x the two-word-context score of the words each item adds."""
        primary = self.runtimes[0]
        normalization = primary.build_config.normalization
        typed = tokenize_text(text, config=normalization)
        history = typed if text and text[-1].isspace() else typed[:-1]
        scorer = primary.scorer
        weight = suggest_config.trigram_weight
        rescored: list[SuggestionDiagnostic] = []
        for item in items:
            added = tokenize_text(item.text, config=normalization)[len(history) :]
            adjustment = weight * scorer.continuation_score(history, added) if added else 0.0
            score = item.score + adjustment
            rescored.append(
                replace(
                    item,
                    score=score,
                    breakdown=replace(item.breakdown, final_score=score, trigram_adjustment=adjustment),
                )
            )
        rescored.sort(key=lambda item: (-item.score, item.text))
        return rescored


def make_view(base: Segment | None, extra: Sequence[Segment]) -> ServingView:
    extra = tuple(extra)
    if not extra:
        return ServingView(base=base, extra=(), runtimes=(base.runtime,) if base is not None else ())
    overlay = extra[0].scorer
    for segment in extra[1:]:
        overlay = overlay.merge(segment.scorer)
    combined: LocalNgramScorer | OverlayNgramScorer = (
        OverlayNgramScorer(base.scorer, overlay) if base is not None else overlay
    )
    segments = ([base] if base is not None else []) + list(extra)
    return ServingView(
        base=base,
        extra=extra,
        runtimes=tuple(segment.runtime.with_scorer(combined) for segment in segments),
    )


__all__ = ["Segment", "ServingView", "compile_segment", "make_view", "segment_from_compiled"]
