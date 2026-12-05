"""Learn from what users actually search.

A :class:`QueryLearner` sits in front of an index and records the queries users submit
(or the suggestions they pick). Recorded queries are:

* **suggested** for matching prefixes once they were seen ``min_count`` times,
* **boosted** when the index suggests them itself, by ``boost * log1p(count)``,
* **promoted** into the index as documents after ``promote_after`` uses, so their words
  and word pairs feed the language model and help other completions too.

Counts decay with a half-life, so yesterday's trend fades on its own. Learners are
cheap: keep one per tenant (with ``promote_after=None`` so nothing leaks into the
shared index) in front of one shared index.
"""

from __future__ import annotations

import bisect
import hashlib
import json
import math
import os
import tempfile
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Union

from query_autocomplete.config import LearningConfig, SuggestConfig
from query_autocomplete.engine import Autocomplete
from query_autocomplete.models import Document, ExpansionStep, ScoreBreakdown, SuggestionDiagnostic
from query_autocomplete.preprocessing.preprocess import tokenize_text
from query_autocomplete.reranking.base import BaseReranker

if TYPE_CHECKING:
    from query_autocomplete.adaptive import AdaptiveStore

Target = Union[Autocomplete, "AdaptiveStore"]

LEARNED_DOC_PREFIX = "learned:"
_FORMAT_VERSION = 1
_SECONDS_PER_DAY = 86_400.0
# Learned candidates examined per query; prefixes this short are rare to need more.
_MAX_SCAN = 4_096
# Thresholds allow 1% of decay, so uses close together count in full (with the default
# 30-day half-life: uses within about 10 hours of each other).
_THRESHOLD_SLACK = 0.99


def _meets(count: float, threshold: float) -> bool:
    return count >= threshold * _THRESHOLD_SLACK


@dataclass
class _Entry:
    count: float
    updated: float
    promoted: bool = False


def learned_doc_id(query: str) -> str:
    """The ``doc_id`` a promoted query is stored under."""
    return LEARNED_DOC_PREFIX + hashlib.sha1(query.encode("utf-8")).hexdigest()[:16]


class QueryLearner:
    """Learns completions from user queries and blends them into an index's suggestions.

    ``index`` is an :class:`Autocomplete` or an :class:`AdaptiveStore`; it can be swapped
    later by assigning :attr:`index` (for example after switching a collection alias).
    All methods are thread-safe; :meth:`record` never compiles anything itself.
    """

    def __init__(
        self,
        index: Target,
        *,
        config: LearningConfig | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.index = index
        self._config = config or LearningConfig()
        self._clock = clock
        self._lock = threading.RLock()
        self._entries: dict[str, _Entry] = {}
        # Sorted queries that reached min_count; replaced (never mutated) so queries can
        # read it without a lock.
        self._eligible: list[str] = []
        self._pending: list[str] = []
        self._promoted_count = 0
        self._promote_thread: threading.Thread | None = None
        self._promote_error: BaseException | None = None

    # ------------------------------------------------------------------ properties

    @property
    def config(self) -> LearningConfig:
        return self._config

    @property
    def query_count(self) -> int:
        """Distinct queries currently tracked."""
        return len(self._entries)

    @property
    def last_error(self) -> BaseException | None:
        """The most recent failure of a background promotion, if any."""
        return self._promote_error

    # ------------------------------------------------------------------ learning

    def record(self, query: str, *, weight: float = 1.0) -> bool:
        """Record that a user searched for ``query`` or picked it as a suggestion.

        Returns False if the query was ignored (empty, too long, or ``weight <= 0``).
        """
        if not isinstance(query, str):
            raise TypeError(f"record() expects the query as a str, got {type(query).__name__}.")
        if not (weight > 0 and math.isfinite(weight)):
            return False
        key = self._normalize(query)
        if key is None:
            return False
        now = self._clock()
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                entry = self._entries[key] = _Entry(count=0.0, updated=now)
            entry.count = self._decayed(entry, now) + float(weight)
            entry.updated = now
            if _meets(entry.count, self._config.min_count):
                self._make_eligible_locked(key)
            promote_after = self._config.promote_after
            if (
                promote_after is not None
                and not entry.promoted
                and _meets(entry.count, promote_after)
                and self._promoted_count < self._config.max_promoted
            ):
                entry.promoted = True
                self._promoted_count += 1
                self._pending.append(key)
                self._start_promotion_locked()
            if len(self._entries) > self._config.max_queries:
                self._prune_locked(now)
        return True

    def count(self, query: str) -> float:
        """The current (decayed) count of ``query``."""
        key = self._normalize(query)
        if key is None:
            return 0.0
        with self._lock:
            entry = self._entries.get(key)
            return 0.0 if entry is None else self._decayed(entry, self._clock())

    def top(self, n: int = 20) -> list[tuple[str, float]]:
        """The ``n`` most used queries with their current counts."""
        now = self._clock()
        with self._lock:
            scored = [(key, self._decayed(entry, now)) for key, entry in self._entries.items()]
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[: max(0, n)]

    def forget(self, query: str, *, wait: bool = False) -> bool:
        """Forget ``query``, removing it from the index too if it was promoted.

        ``wait`` is passed to ``remove_document``: True blocks until the text is gone
        from the index (use it for personal data).
        """
        key = self._normalize(query)
        if key is None:
            return False
        with self._lock:
            entry = self._entries.pop(key, None)
            if entry is None:
                return False
            self._drop_eligible_locked([key])
            if entry.promoted:
                self._promoted_count -= 1
            in_index = entry.promoted
            if key in self._pending:
                self._pending.remove(key)
                in_index = False
        if in_index:
            self.flush()
            self.index.remove_document(learned_doc_id(key), wait=wait)
        return True

    def flush(self) -> None:
        """Wait until every pending promotion is in the index; re-raise a failure."""
        while True:
            with self._lock:
                thread = self._promote_thread
            if thread is None:
                break
            thread.join()
        with self._lock:
            if self._pending:
                batch, self._pending = self._pending, []
            else:
                batch = []
            error, self._promote_error = self._promote_error, None
        if batch:
            self._add_to_index(batch)
        if error is not None:
            raise RuntimeError("Promoting learned queries into the index failed.") from error

    # ------------------------------------------------------------------ serving

    def suggest(
        self,
        text: str,
        *,
        topk: int | None = None,
        max_words: int | None = None,
        suggest_config: SuggestConfig | None = None,
        reranker: BaseReranker | None = None,
    ) -> list[str]:
        """The index's suggestions for ``text`` with learned queries blended in."""
        items = self.inspect(text, topk=topk, max_words=max_words, suggest_config=suggest_config)
        ordered = [item.text for item in items]
        if reranker is None:
            return ordered
        return reranker.rerank(text, ordered)[: len(ordered)]

    def inspect(
        self,
        text: str,
        *,
        topk: int | None = None,
        max_words: int | None = None,
        suggest_config: SuggestConfig | None = None,
    ) -> list[SuggestionDiagnostic]:
        """Like :meth:`suggest`; ``breakdown.learned_boost`` shows each learned boost."""
        if not isinstance(text, str):
            raise TypeError(f"suggest() expects the query as a str, got {type(text).__name__}.")
        engine = self._engine()
        config = suggest_config if suggest_config is not None else (
            engine.suggest_config if engine is not None else SuggestConfig()
        )
        tk = max(1, int(topk if topk is not None else config.default_top_k))
        mw = max(1, int(max_words if max_words is not None else config.max_suggestion_words))
        fetch = tk * 2
        base = (
            engine.inspect(text, topk=fetch, max_words=mw, suggest_config=config) if engine is not None else []
        )
        if self._config.boost <= 0 or not self._eligible:
            return base[:tk]
        now = self._clock()
        merged: dict[str, SuggestionDiagnostic] = {}
        for item in base:
            count = self._count_for_text(item.text, now)
            merged[item.text] = self._boosted(item, count) if count else item
        matches, complete_words = self._learned_matches(text, max_words=mw, limit=fetch, now=now, engine=engine)
        for key, count in matches:
            if key in merged:
                continue
            merged[key] = self._learned_diagnostic(key, count, engine, scored_words=complete_words + 1)
        ranked = sorted(merged.values(), key=lambda item: (-item.score, item.text))
        if config.collapse_prefix_ladders:
            ranked = self._prefer_learned_over_prefixes(ranked)
        if config.collapse_prefix_ladders and engine is not None:
            ranked = engine._collapse_prefix_ladders(ranked, suggest_config=config)
        return ranked[:tk]

    def warm(self, sample_query: str = "a") -> None:
        self.suggest(sample_query, topk=1)

    # ------------------------------------------------------------------ persistence

    def save(self, path: str | Path) -> Path:
        """Write the learned counts to a JSON file (atomically)."""
        target = Path(path).expanduser().resolve()
        with self._lock:
            payload = {
                "format": "query_autocomplete.learner",
                "version": _FORMAT_VERSION,
                "queries": [
                    [key, entry.count, entry.updated, entry.promoted] for key, entry in self._entries.items()
                ],
            }
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=f".{target.name}.tmp-", dir=target.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False, separators=(",", ":"))
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, target)
        except BaseException:
            try:
                os.unlink(tmp)
            except FileNotFoundError:
                pass
            raise
        return target

    @classmethod
    def load(
        cls,
        path: str | Path,
        index: Target,
        *,
        config: LearningConfig | None = None,
        clock: Callable[[], float] = time.time,
    ) -> QueryLearner:
        """Load counts written by :meth:`save` and attach them to ``index``."""
        data = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("format") != "query_autocomplete.learner":
            raise ValueError(f"{path} is not a saved QueryLearner.")
        if data.get("version") != _FORMAT_VERSION:
            raise ValueError(f"Unsupported QueryLearner format version {data.get('version')!r}.")
        learner = cls(index, config=config, clock=clock)
        eligible: list[str] = []
        for row in data.get("queries", []):
            key, count, updated, promoted = str(row[0]), float(row[1]), float(row[2]), bool(row[3])
            if not key or not math.isfinite(count) or count <= 0:
                continue
            learner._entries[key] = _Entry(count=count, updated=updated, promoted=promoted)
            learner._promoted_count += promoted
            if _meets(count, learner._config.min_count):
                eligible.append(key)
        learner._eligible = sorted(eligible)
        return learner

    # ------------------------------------------------------------------ internals

    def _engine(self) -> Autocomplete | None:
        index = self.index
        if isinstance(index, Autocomplete):
            return index
        return index._serving_engine()

    def _normalization(self):
        engine = self._engine()
        if engine is not None:
            return engine.build_config.normalization
        return self.index._build_config().normalization  # AdaptiveStore before any document

    def _normalize(self, query: str) -> str | None:
        if len(query) > self._config.max_query_chars * 4:
            return None
        tokens = tokenize_text(query, config=self._normalization())
        if not tokens or len(tokens) > self._config.max_query_words:
            return None
        key = " ".join(tokens)
        return key if len(key) <= self._config.max_query_chars else None

    def _decayed(self, entry: _Entry, now: float) -> float:
        half_life = self._config.half_life_days
        if half_life is None or now <= entry.updated:
            return entry.count
        return entry.count * 0.5 ** ((now - entry.updated) / (half_life * _SECONDS_PER_DAY))

    def _count_for_text(self, text: str, now: float) -> float:
        entry = self._entries.get(text)
        if entry is None:
            return 0.0
        count = self._decayed(entry, now)
        return count if _meets(count, self._config.min_count) else 0.0

    def _boost(self, count: float) -> float:
        return self._config.boost * math.log1p(count)

    def _boosted(self, item: SuggestionDiagnostic, count: float) -> SuggestionDiagnostic:
        boost = self._boost(count)
        score = item.score + boost
        return replace(item, score=score, breakdown=replace(item.breakdown, final_score=score, learned_boost=boost))

    @staticmethod
    def _prefer_learned_over_prefixes(ranked: list[SuggestionDiagnostic]) -> list[SuggestionDiagnostic]:
        """Drop index suggestions that are only a shorter form of a learned query.

        A learned query is something people actually searched, so "how to build a
        treehouse" beats its own prefix "how to build" in the same ladder.
        """
        learned = [item.text + " " for item in ranked if item.breakdown.learned_boost > 0]
        if not learned:
            return ranked
        return [
            item
            for item in ranked
            if item.breakdown.learned_boost > 0 or not any(full.startswith(item.text + " ") for full in learned)
        ]

    def _learned_diagnostic(
        self, key: str, count: float, engine: Autocomplete | None, *, scored_words: int
    ) -> SuggestionDiagnostic:
        # Score only up to the first word past what was typed, as the index scores its own
        # one-word continuations: the rest is a confirmed real query, not a guess.
        head = " ".join(key.split(" ")[:scored_words])
        lm = engine._score_text(head) if engine is not None else 0.0
        boost = self._boost(count)
        score = lm + boost
        return SuggestionDiagnostic(
            text=key,
            score=score,
            breakdown=ScoreBreakdown(
                final_score=score,
                prior_score=0.0,
                scorer_score=lm,
                noise_penalty=0.0,
                context_support_ratio=1.0,
                context_support_penalty=0.0,
                length_adjustment=0.0,
                learned_boost=boost,
            ),
            diversity_group_key=key.split(" ", 1)[0],
            expansion_trace=(ExpansionStep(kind="learned", text=key, token_ids=()),),
        )

    def _learned_matches(
        self, text: str, *, max_words: int, limit: int, now: float, engine: Autocomplete | None
    ) -> tuple[list[tuple[str, float]], int]:
        normalization = engine.build_config.normalization if engine is not None else self._normalization()
        tokens = tokenize_text(text, config=normalization)
        if not tokens:
            return [], 0
        finished = bool(text) and text[-1].isspace()
        prefix = " ".join(tokens) + (" " if finished else "")
        complete_words = len(tokens) if finished else len(tokens) - 1
        eligible = self._eligible
        start = bisect.bisect_left(eligible, prefix)
        found: list[tuple[str, float]] = []
        for key in eligible[start : start + _MAX_SCAN]:
            if not key.startswith(prefix):
                break
            if key == prefix.rstrip() or key.count(" ") + 1 - complete_words > max_words:
                continue
            count = self._count_for_text(key, now)
            if count:
                found.append((key, count))
        found.sort(key=lambda item: -item[1])
        return found[:limit], complete_words

    def _make_eligible_locked(self, key: str) -> None:
        eligible = self._eligible
        index = bisect.bisect_left(eligible, key)
        if index < len(eligible) and eligible[index] == key:
            return
        self._eligible = eligible[:index] + [key] + eligible[index:]

    def _drop_eligible_locked(self, keys: list[str]) -> None:
        drop = set(keys)
        if drop:
            self._eligible = [key for key in self._eligible if key not in drop]

    def _prune_locked(self, now: float) -> None:
        # Drop the least used tenth; promoted queries stay in the index regardless.
        keep = int(self._config.max_queries * 0.9)
        ranked = sorted(self._entries.items(), key=lambda item: self._decayed(item[1], now), reverse=True)
        dropped = [key for key, _entry in ranked[keep:]]
        for key in dropped:
            del self._entries[key]
        self._drop_eligible_locked(dropped)

    # -- promotion

    def _start_promotion_locked(self) -> None:
        if self._promote_thread is not None:
            return
        self._promote_thread = threading.Thread(
            target=self._promotion_worker, name="query-autocomplete-learner", daemon=True
        )
        self._promote_thread.start()

    def _promotion_worker(self) -> None:
        while True:
            with self._lock:
                batch, self._pending = self._pending, []
                if not batch:
                    self._promote_thread = None
                    return
            try:
                self._add_to_index(batch)
            except BaseException as exc:
                with self._lock:
                    self._promote_error = exc
                    for key in batch:
                        entry = self._entries.get(key)
                        if entry is not None and entry.promoted:
                            entry.promoted = False
                            self._promoted_count -= 1

    def _add_to_index(self, keys: list[str]) -> None:
        self.index.add_documents(
            [Document(text=key, doc_id=learned_doc_id(key), metadata={"source": "learned"}) for key in keys]
        )


__all__ = ["LEARNED_DOC_PREFIX", "QueryLearner", "learned_doc_id"]
