from __future__ import annotations

import functools
import inspect
from dataclasses import dataclass, field, fields, replace
from importlib import import_module
from typing import Any, Literal


QualityProfile = Literal["balanced", "precision", "recall", "code_or_logs", "natural_language"]


@dataclass(frozen=True)
class NormalizationConfig:
    lowercase: bool = True
    unicode_nfkc: bool = True
    strip_accents: bool = False
    strip_punctuation: bool = True
    split_sentences: bool = True
    # When set to a pysbd language code (e.g. "en", "de", "fr"), pysbd is used for
    # sentence splitting instead of the built-in regex. Only active when split_sentences=True.
    pysbd_language: str | None = None

    def __post_init__(self) -> None:
        if self.pysbd_language is None:
            return
        if not self.split_sentences:
            return
        try:
            pysbd = import_module("pysbd")
            pysbd.Segmenter(language=self.pysbd_language, clean=True)
        except ImportError as exc:
            raise ImportError(
                "NormalizationConfig.pysbd_language requires the optional 'pysbd' dependency. "
                "Install query-autocomplete[chunking] or query-autocomplete[all]."
            ) from exc
        except Exception as exc:  # noqa: BLE001 - pysbd raises package-specific exceptions.
            raise ValueError(f"Unsupported pysbd language code: {self.pysbd_language!r}") from exc


def _track_explicit_fields(cls):
    """Record which constructor arguments were passed explicitly.

    Quality profiles only override settings the caller did not set themselves, so each
    config remembers its explicitly passed field names in ``_explicit_fields``. Wrapping
    the dataclass-generated ``__init__`` keeps the defaults defined in one place.
    """
    original_init = cls.__init__
    signature = inspect.signature(original_init)

    @functools.wraps(original_init)
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        explicit = frozenset(signature.bind(self, *args, **kwargs).arguments) - {"self"}
        original_init(self, *args, **kwargs)
        object.__setattr__(self, "_explicit_fields", explicit)

    cls.__init__ = __init__
    return cls


@_track_explicit_fields
@dataclass(frozen=True)
class BuildConfig:
    max_generated_words: int = 4
    max_indexed_prefix_chars: int = 24
    max_context_tokens: int = 3
    top_tokens_per_prefix: int = 64
    top_next_tokens: int = 32
    top_next_phrases: int = 16
    phrase_min_count: int = 2
    phrase_min_doc_freq: int = 1
    phrase_min_pmi: float = 0.0
    phrase_max_dominant_extension_ratio: float = 0.95
    phrase_boundary_generic_min_count: int = 8
    phrase_max_len: int = 4
    # When None, vocabulary trimming is disabled. When set, we apply min-count filtering only
    # if the corpus has at least this many total token positions (sum of line lengths) so
    # small corpora keep rare types; large ones drop the long tail.
    vocab_prune_min_total_tokens: int | None = 100_000
    # Types with unigram count strictly below this are dropped from training material when
    # pruning is active (e.g. 2 removes singletons / hapax legomena).
    vocab_prune_min_unigram_count: int = 2
    # Minimum number of *training lines* (sentence/line segments) a type must appear in.
    # When >1, types that occur only in one segment are dropped even if unigram count >=
    # vocab_prune_min_unigram_count (e.g. repeated inside one sentence) — reduces spammy locals.
    # Only enforced when the corpus has at least vocab_prune_line_count_to_apply_df lines (see next).
    vocab_prune_min_segment_freq: int = 2
    # If unigram count is >= this, the type is always kept, even if segment_freq is too low
    # (e.g. a very frequent word in one long line). Set to 0 to disable.
    vocab_prune_rescue_unigram: int = 12
    # If the line count is below this, segment-frequency rules are skipped (unigram rules only).
    # Protects tiny corpora and unit tests. Set to 0 to always apply segment rules when they apply.
    vocab_prune_line_count_to_apply_df: int = 5_000
    # Documents added after the base index was built go into a small "live" segment that
    # is recompiled on every add. Once it holds more than this many words it is frozen and
    # a fresh live segment starts, so a single add never recompiles more than this.
    live_segment_max_words: int = 20_000
    # Frozen segments wait for a background compaction to fold them into the base. If more
    # than this many pile up (compaction cannot keep up), they are merged with each other.
    max_frozen_segments: int = 4
    # Word triples seen at least this often are stored and used to rescore the final
    # candidates with two words of context (the main model sees one). 0 stores none.
    trigram_min_count: int = 2
    normalization: NormalizationConfig = field(default_factory=NormalizationConfig)

    def __post_init__(self) -> None:
        name = "BuildConfig"
        for field_name in (
            "max_generated_words",
            "max_indexed_prefix_chars",
            "max_context_tokens",
            "top_tokens_per_prefix",
            "top_next_tokens",
            "top_next_phrases",
            "phrase_min_count",
            "phrase_min_doc_freq",
            "live_segment_max_words",
            "max_frozen_segments",
        ):
            _require_int(name, field_name, getattr(self, field_name), minimum=1)
        _require_int(name, "phrase_max_len", self.phrase_max_len, minimum=2)
        _require_int(name, "phrase_boundary_generic_min_count", self.phrase_boundary_generic_min_count, minimum=0)
        _require_int(name, "trigram_min_count", self.trigram_min_count, minimum=0)
        for field_name in (
            "vocab_prune_min_unigram_count",
            "vocab_prune_min_segment_freq",
            "vocab_prune_rescue_unigram",
            "vocab_prune_line_count_to_apply_df",
        ):
            _require_int(name, field_name, getattr(self, field_name), minimum=0)
        if self.vocab_prune_min_total_tokens is not None:
            _require_int(name, "vocab_prune_min_total_tokens", self.vocab_prune_min_total_tokens, minimum=0)
        _require_number(name, "phrase_min_pmi", self.phrase_min_pmi)
        _require_number(
            name, "phrase_max_dominant_extension_ratio", self.phrase_max_dominant_extension_ratio, minimum=0.0, maximum=1.0
        )
        if not isinstance(self.normalization, NormalizationConfig):
            raise TypeError(
                f"BuildConfig.normalization must be a NormalizationConfig, got {type(self.normalization).__name__}."
            )
        if self.max_context_tokens > 6:
            raise ValueError(
                "BuildConfig.max_context_tokens must be at most 6 because the current binary format stores "
                "context keys with a maximum width of 6."
            )


@_track_explicit_fields
@dataclass(frozen=True)
class SuggestConfig:
    default_top_k: int = 10
    default_length_bias: float = 0.5
    max_suggestion_words: int = 4
    beam_width: int = 24
    token_branch_limit: int = 8
    phrase_branch_limit: int = 8
    prior_weight: float = 0.35
    noise_penalty_weight: float = 0.35
    suppress_redundant_continuations: bool = True
    min_context_support_ratio: float = 0.0
    context_support_penalty_weight: float = 0.25
    collapse_prefix_ladders: bool = True
    collapse_prefix_ladder_strategy: Literal["best", "prefer_longest", "prefer_shortest"] = "best"
    unknown_context_strategy: Literal["strict", "skip"] = "skip"
    normalize_phrase_scores_by_length: bool = False
    fuzzy_prefix: bool | Literal["auto"] = "auto"
    max_edit_distance: int = 2
    # Weight of the three-word rescoring of the final candidates (0 turns it off).
    trigram_weight: float = 1.0

    def __post_init__(self) -> None:
        name = "SuggestConfig"
        for field_name in ("default_top_k", "max_suggestion_words", "beam_width"):
            _require_int(name, field_name, getattr(self, field_name), minimum=1)
        for field_name in ("token_branch_limit", "phrase_branch_limit", "max_edit_distance"):
            _require_int(name, field_name, getattr(self, field_name), minimum=0)
        for field_name in ("default_length_bias", "min_context_support_ratio"):
            _require_number(name, field_name, getattr(self, field_name), minimum=0.0, maximum=1.0)
        for field_name in ("prior_weight", "noise_penalty_weight", "context_support_penalty_weight", "trigram_weight"):
            _require_number(name, field_name, getattr(self, field_name), minimum=0.0)
        for field_name in ("suppress_redundant_continuations", "collapse_prefix_ladders", "normalize_phrase_scores_by_length"):
            if not isinstance(getattr(self, field_name), bool):
                raise TypeError(f"SuggestConfig.{field_name} must be a bool, got {getattr(self, field_name)!r}.")
        if self.collapse_prefix_ladder_strategy not in ("best", "prefer_longest", "prefer_shortest"):
            raise ValueError(
                "SuggestConfig.collapse_prefix_ladder_strategy must be 'best', 'prefer_longest', or 'prefer_shortest'."
            )
        if self.unknown_context_strategy not in ("strict", "skip"):
            raise ValueError("SuggestConfig.unknown_context_strategy must be 'strict' or 'skip'.")
        if self.fuzzy_prefix not in (True, False, "auto"):
            raise ValueError("SuggestConfig.fuzzy_prefix must be True, False, or 'auto'.")


@dataclass(frozen=True)
class LearningConfig:
    """How a :class:`~query_autocomplete.QueryLearner` learns from what users search.

    ``min_count``: a learned query is suggested only after it was recorded this often
    (after decay), so one-off and personal queries are never shown to others.
    ``half_life_days``: recorded counts halve over this period (``None``: never decay).
    ``boost``: extra score per ``log1p(count)``; scores are log-probabilities, so a boost
    of 1.0 multiplies a suggestion's probability by e for every e-fold increase in uses.
    ``promote_after``: once recorded this often a query is added to the index as a
    document, so its words and phrases feed the language model (``None``: never).
    ``max_queries`` / ``max_promoted``: memory and growth bounds.
    ``max_query_words`` / ``max_query_chars``: longer queries are ignored.
    """

    min_count: float = 2.0
    half_life_days: float | None = 30.0
    boost: float = 1.0
    promote_after: float | None = 5.0
    max_queries: int = 100_000
    max_promoted: int = 10_000
    max_query_words: int = 12
    max_query_chars: int = 200

    def __post_init__(self) -> None:
        name = "LearningConfig"
        _require_number(name, "min_count", self.min_count, minimum=0.0)
        _require_number(name, "boost", self.boost, minimum=0.0)
        if self.half_life_days is not None:
            _require_number(name, "half_life_days", self.half_life_days, minimum=1e-9)
        if self.promote_after is not None:
            _require_number(name, "promote_after", self.promote_after, minimum=0.0)
        for field_name in ("max_queries", "max_query_words", "max_query_chars"):
            _require_int(name, field_name, getattr(self, field_name), minimum=1)
        _require_int(name, "max_promoted", self.max_promoted, minimum=0)


def _require_int(config_name: str, field_name: str, value: object, *, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{config_name}.{field_name} must be an int, got {value!r}.")
    if value < minimum:
        raise ValueError(f"{config_name}.{field_name} must be >= {minimum}, got {value}.")


def _require_number(
    config_name: str,
    field_name: str,
    value: object,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value != value:  # value != value: NaN
        raise TypeError(f"{config_name}.{field_name} must be a number, got {value!r}.")
    if minimum is not None and value < minimum:
        raise ValueError(f"{config_name}.{field_name} must be >= {minimum}, got {value}.")
    if maximum is not None and value > maximum:
        raise ValueError(f"{config_name}.{field_name} must be <= {maximum}, got {value}.")


_PROFILE_DEFAULTS: dict[QualityProfile, tuple[dict[str, object], dict[str, object]]] = {
    "balanced": (
        {},
        {},
    ),
    "precision": (
        {
            "phrase_min_count": 3,
            "phrase_min_doc_freq": 2,
            "phrase_min_pmi": 0.15,
            "phrase_max_dominant_extension_ratio": 0.8,
            "vocab_prune_min_unigram_count": 3,
        },
        {
            "beam_width": 18,
            "token_branch_limit": 6,
            "phrase_branch_limit": 6,
            "noise_penalty_weight": 0.6,
            "context_support_penalty_weight": 0.45,
            "min_context_support_ratio": 0.25,
            "collapse_prefix_ladders": True,
        },
    ),
    "recall": (
        {
            "phrase_min_count": 2,
            "phrase_min_doc_freq": 1,
            "phrase_min_pmi": -0.25,
            "phrase_max_dominant_extension_ratio": 1.0,
            "vocab_prune_min_total_tokens": None,
        },
        {
            "beam_width": 32,
            "token_branch_limit": 12,
            "phrase_branch_limit": 12,
            "noise_penalty_weight": 0.15,
            "context_support_penalty_weight": 0.1,
            "collapse_prefix_ladders": False,
        },
    ),
    "code_or_logs": (
        {
            "phrase_min_count": 2,
            "phrase_min_doc_freq": 1,
            "phrase_min_pmi": -0.1,
            "phrase_boundary_generic_min_count": 4,
            "max_indexed_prefix_chars": 32,
        },
        {
            "beam_width": 28,
            "token_branch_limit": 10,
            "phrase_branch_limit": 8,
            "noise_penalty_weight": 0.05,
            "context_support_penalty_weight": 0.15,
            "collapse_prefix_ladders": False,
        },
    ),
    "natural_language": (
        {
            "phrase_min_count": 3,
            "phrase_min_doc_freq": 2,
            "phrase_min_pmi": 0.25,
            "phrase_max_dominant_extension_ratio": 0.82,
        },
        {
            "beam_width": 24,
            "token_branch_limit": 8,
            "phrase_branch_limit": 10,
            "noise_penalty_weight": 0.5,
            "context_support_penalty_weight": 0.35,
            "collapse_prefix_ladders": True,
        },
    ),
}


def apply_quality_profile(
    quality_profile: QualityProfile = "balanced",
    *,
    build_config: BuildConfig | None = None,
    suggest_config: SuggestConfig | None = None,
) -> tuple[BuildConfig, SuggestConfig]:
    try:
        build_defaults, suggest_defaults = _PROFILE_DEFAULTS[quality_profile]
    except KeyError as exc:
        raise ValueError(f"Unknown quality profile: {quality_profile!r}") from exc
    build = (
        _merge_profile_config(BuildConfig(), build_defaults, build_config)
        if build_config is not None
        else replace(BuildConfig(), **build_defaults)
    )
    suggest = (
        _merge_profile_config(SuggestConfig(), suggest_defaults, suggest_config)
        if suggest_config is not None
        else replace(SuggestConfig(), **suggest_defaults)
    )
    return build, suggest


def _merge_profile_config(default_config, profile_defaults: dict[str, object], explicit_config):
    profiled = replace(default_config, **profile_defaults)
    explicit_fields = getattr(explicit_config, "_explicit_fields", None)
    if explicit_fields is not None:
        overrides = {
            item.name: getattr(explicit_config, item.name)
            for item in fields(default_config)
            if item.name in explicit_fields
        }
        return replace(profiled, **overrides)
    overrides = {
        item.name: getattr(explicit_config, item.name)
        for item in fields(default_config)
        if getattr(explicit_config, item.name) != getattr(default_config, item.name)
    }
    return replace(profiled, **overrides)
