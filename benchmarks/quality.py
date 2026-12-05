"""Ranking-quality benchmark: how often does autocomplete suggest the word the user types next?

Articles are split deterministically into a training set (indexed) and a held-out set.
For held-out sentences the benchmark simulates typing: the first ``k`` words plus either
a partial word ``k+1`` ("partial") or a trailing space ("next"), and checks whether the
suggestions contain the true word at that position.

Metrics (all on held-out text the index never saw):

* ``top1`` / ``mrr@10`` / ``recall@10``: rank of the first suggestion with the true word.
* ``oracle@20``: the true word appears anywhere in the top 20, i.e. the best any
  reranker of these candidates could do.
* ``phrase@10``: a suggestion contains the true *next two* words.
* latency p50/p95 and build time.

The ``session`` scenario passes the previous sentences of the same article as
``context=`` (earlier searches in a session), when the library supports it.

From the repository root::

    python -m pip install -e ./python-package
    python benchmarks/quality.py --corpus wikitext --words 250000
    python benchmarks/quality.py --corpus docstrings
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import inspect
import json
import random
import re
import statistics
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

_BENCH = Path(__file__).resolve().parent
_REPO_ROOT = _BENCH.parent
_CORE_SRC = _REPO_ROOT / "core" / "src"
for _path in (str(_BENCH), str(_CORE_SRC)):
    if _path in sys.path:
        sys.path.remove(_path)
    sys.path.insert(0, _path)

from query_autocomplete import Autocomplete  # noqa: E402
from query_autocomplete.config import NormalizationConfig  # noqa: E402
from query_autocomplete.preprocessing.preprocess import tokenize_text  # noqa: E402

import get_wikitext_data as wk  # noqa: E402

_TITLE_RE = re.compile(r"^ = [^=].* = $")
_WIKI_ESCAPES = (("@-@", "-"), ("@,@", ","), ("@.@", "."))
_NORMALIZATION = NormalizationConfig()


@dataclass
class Article:
    title: str
    sentences: list[str]


@dataclass(frozen=True)
class EvalItem:
    typed: str
    truth: tuple[str, ...]  # true word at the suggestion position, plus the word after
    position: int  # index of the true word in the suggestion's tokens
    context: tuple[str, ...]
    mode: str  # "partial" or "next"


@dataclass
class ScenarioResult:
    scenario: str
    items: int
    top1: float
    mrr10: float
    recall10: float
    oracle20: float
    phrase10: float
    latency_p50_ms: float
    latency_p95_ms: float
    by_bucket: dict[str, dict[str, float]] = field(default_factory=dict)


# ---------------------------------------------------------------------------- corpora


def _clean_wiki(line: str) -> str:
    for raw, replacement in _WIKI_ESCAPES:
        line = line.replace(f" {raw} ", replacement)
    return " ".join(line.split())


def _split_sentences(paragraph: str) -> list[str]:
    parts = re.split(r"(?<=[.!?]) (?=[A-Z0-9\"'(])", paragraph)
    return [part.strip() for part in parts if len(part.split()) >= 4]


def load_wikitext(words: int) -> list[Article]:
    lines = wk.get_wikitext_data(wk.DEFAULT_WIKITEXT_DATA_DIR, source="export")
    articles: list[Article] = []
    current: Article | None = None
    total = 0
    for raw in lines:
        if _TITLE_RE.match(raw):
            if total >= words:
                break
            current = Article(title=raw.strip(" ="), sentences=[])
            articles.append(current)
            continue
        if current is None or not raw.strip() or raw.lstrip().startswith("="):
            continue
        paragraph = _clean_wiki(raw)
        current.sentences.extend(_split_sentences(paragraph))
        total += len(paragraph.split())
    return [article for article in articles if len(article.sentences) >= 3]


def load_docstrings(words: int) -> list[Article]:
    """Python standard-library docstrings, one article per module (varies by Python version)."""
    skip = {"antigravity", "this", "idlelib", "tkinter", "turtle", "turtledemo"}
    articles: list[Article] = []
    total = 0
    for name in sorted(sys.stdlib_module_names):
        if name.startswith("_") or name in skip:
            continue
        try:
            module = importlib.import_module(name)
        except BaseException:  # noqa: BLE001 - some modules fail to import on some platforms
            continue
        docs: list[str] = []
        objects = [module, *vars(module).values()]
        for obj in objects:
            members = [obj]
            if inspect.isclass(obj):
                members.extend(vars(obj).values())
            for member in members:
                doc = getattr(member, "__doc__", None)
                if isinstance(doc, str) and len(doc) > 40:
                    for paragraph in doc.split("\n\n"):
                        docs.extend(_split_sentences(" ".join(paragraph.split())))
        docs = list(dict.fromkeys(docs))
        if len(docs) >= 3:
            articles.append(Article(title=name, sentences=docs))
            total += sum(len(sentence.split()) for sentence in docs)
            if total >= words:
                break
    return articles


def split_articles(articles: list[Article], heldout_share: float = 0.1) -> tuple[list[Article], list[Article]]:
    train: list[Article] = []
    heldout: list[Article] = []
    for article in articles:
        bucket = int(hashlib.sha1(article.title.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
        (heldout if bucket < heldout_share else train).append(article)
    return train, heldout


# ---------------------------------------------------------------------------- eval items


def _tokens(text: str) -> list[str]:
    return tokenize_text(text, config=_NORMALIZATION)


def _partial(token: str) -> str:
    if len(token) <= 2:
        return token[:1]
    return token[: max(2, min(len(token) - 1, round(len(token) * 0.6)))]


def make_items(heldout: list[Article], *, limit: int, seed: int, context_sentences: int = 2) -> list[EvalItem]:
    rng = random.Random(seed)
    pool: list[tuple[Article, int]] = [
        (article, index) for article in heldout for index in range(1, len(article.sentences))
    ]
    rng.shuffle(pool)
    items: list[EvalItem] = []
    for article, index in pool:
        tokens = _tokens(article.sentences[index])
        if len(tokens) < 4:
            continue
        position = rng.randint(1, min(len(tokens) - 2, 7))
        truth = tuple(tokens[position : position + 2])
        if not truth[0].isalpha():
            continue
        context = tuple(article.sentences[max(0, index - context_sentences) : index])
        if rng.random() < 0.5:
            typed = " ".join(tokens[:position] + [_partial(truth[0])])
            mode = "partial"
        else:
            typed = " ".join(tokens[:position]) + " "
            mode = "next"
        items.append(EvalItem(typed=typed, truth=truth, position=position, context=context, mode=mode))
        if len(items) >= limit:
            break
    return items


# ---------------------------------------------------------------------------- scoring


def _supports_context(index: Autocomplete) -> bool:
    return "context" in inspect.signature(index.suggest).parameters


def _rank(suggestions: list[str], item: EvalItem) -> tuple[int | None, bool]:
    first: int | None = None
    phrase = False
    for rank, suggestion in enumerate(suggestions, start=1):
        tokens = _tokens(suggestion)
        if len(tokens) > item.position and tokens[item.position] == item.truth[0]:
            if first is None:
                first = rank
            if rank <= 10 and len(item.truth) == 2 and tuple(tokens[item.position : item.position + 2]) == item.truth:
                phrase = True
    return first, phrase


def _bucket(item: EvalItem) -> str:
    return f"{item.mode}/{'short' if item.position <= 2 else 'long'}"


def evaluate(index: Autocomplete, items: list[EvalItem], *, scenario: str) -> ScenarioResult:
    use_context = scenario == "session"
    if use_context and not _supports_context(index):
        raise SystemExit("This version of the library does not support suggest(context=...).")
    for item in items[:20]:
        index.suggest(item.typed, topk=20)
    ranks: list[int | None] = []
    phrases: list[bool] = []
    latencies: list[float] = []
    for item in items:
        kwargs = {"context": list(item.context)} if use_context else {}
        started = time.perf_counter()
        suggestions = index.suggest(item.typed, topk=20, **kwargs)
        latencies.append((time.perf_counter() - started) * 1000)
        rank, phrase = _rank(suggestions, item)
        ranks.append(rank)
        phrases.append(phrase)

    def summarize(indices: list[int]) -> dict[str, float]:
        n = max(1, len(indices))
        return {
            "items": len(indices),
            "top1": sum(1 for i in indices if ranks[i] == 1) / n,
            "mrr10": sum(1 / ranks[i] for i in indices if ranks[i] is not None and ranks[i] <= 10) / n,
            "recall10": sum(1 for i in indices if ranks[i] is not None and ranks[i] <= 10) / n,
            "oracle20": sum(1 for i in indices if ranks[i] is not None) / n,
            "phrase10": sum(1 for i in indices if phrases[i]) / n,
        }

    overall = summarize(list(range(len(items))))
    buckets: dict[str, list[int]] = {}
    for i, item in enumerate(items):
        buckets.setdefault(_bucket(item), []).append(i)
    latencies.sort()
    return ScenarioResult(
        scenario=scenario,
        items=len(items),
        top1=overall["top1"],
        mrr10=overall["mrr10"],
        recall10=overall["recall10"],
        oracle20=overall["oracle20"],
        phrase10=overall["phrase10"],
        latency_p50_ms=statistics.median(latencies),
        latency_p95_ms=latencies[int(len(latencies) * 0.95)],
        by_bucket={name: summarize(indices) for name, indices in sorted(buckets.items())},
    )


# ---------------------------------------------------------------------------- main


def run(corpus: str, *, words: int, items: int, seed: int, scenarios: list[str]) -> dict:
    articles = load_wikitext(words) if corpus == "wikitext" else load_docstrings(words)
    train, heldout = split_articles(articles)
    documents = [sentence for article in train for sentence in article.sentences]
    train_words = sum(len(document.split()) for document in documents)
    started = time.perf_counter()
    index = Autocomplete.create(documents)
    build_s = time.perf_counter() - started
    eval_items = make_items(heldout, limit=items, seed=seed)
    results = [evaluate(index, eval_items, scenario=scenario) for scenario in scenarios]
    return {
        "corpus": corpus,
        "train_articles": len(train),
        "heldout_articles": len(heldout),
        "train_words": train_words,
        "build_s": round(build_s, 2),
        "results": [asdict(result) for result in results],
    }


def _print(report: dict) -> None:
    print(
        f"\n{report['corpus']}: {report['train_words']:,} training words "
        f"({report['train_articles']} articles, {report['heldout_articles']} held out), build {report['build_s']} s"
    )
    header = f"{'scenario':10s} {'items':>5s} {'top1':>6s} {'mrr@10':>7s} {'rec@10':>7s} {'orc@20':>7s} {'phr@10':>7s} {'p50ms':>6s} {'p95ms':>6s}"
    print(header)
    for result in report["results"]:
        print(
            f"{result['scenario']:10s} {result['items']:5d} {result['top1']:6.3f} {result['mrr10']:7.3f} "
            f"{result['recall10']:7.3f} {result['oracle20']:7.3f} {result['phrase10']:7.3f} "
            f"{result['latency_p50_ms']:6.2f} {result['latency_p95_ms']:6.2f}"
        )
        for bucket, values in result["by_bucket"].items():
            print(
                f"  {bucket:14s} {int(values['items']):4d} {values['top1']:6.3f} {values['mrr10']:7.3f} "
                f"{values['recall10']:7.3f} {values['oracle20']:7.3f} {values['phrase10']:7.3f}"
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--corpus", choices=["wikitext", "docstrings"], default="wikitext")
    parser.add_argument("--words", type=int, default=250_000, help="approximate corpus size before the split")
    parser.add_argument("--items", type=int, default=1000, help="held-out typing samples")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--scenario", action="append", choices=["plain", "session"], help="default: plain (+ session if supported)")
    parser.add_argument("--json", type=Path, help="also write the report as JSON")
    args = parser.parse_args(argv)
    if args.corpus == "wikitext" and not wk.wikitext_all_txt_exists(wk.DEFAULT_WIKITEXT_DATA_DIR):
        print("WikiText not found; run benchmarks/bench.py once (it downloads it) or see get_wikitext_data.py.", file=sys.stderr)
        return 1
    scenarios = args.scenario or ["plain"]
    report = run(args.corpus, words=args.words, items=args.items, seed=args.seed, scenarios=scenarios)
    _print(report)
    if args.json:
        args.json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
