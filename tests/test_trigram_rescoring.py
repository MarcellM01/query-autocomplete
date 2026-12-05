from __future__ import annotations

import sys
import unittest
from dataclasses import replace
from unittest.mock import patch

from query_autocomplete import Autocomplete, BuildConfig, SuggestConfig
from query_autocomplete.scoring.local_scorer import LocalNgramScorer, OverlayNgramScorer

from tests.test_support import fake_marisa_trie_module


def _patched():
    return patch.dict(sys.modules, {"marisa_trie": fake_marisa_trie_module()})


LINES = [
    ["fresh", "apple", "pie"],
    ["fresh", "apple", "pie"],
    ["old", "apple", "tree"],
    ["big", "apple", "tree"],
    ["tall", "apple", "tree"],
]

# "apple tree" is the more common pair, but after "fresh apple" people mean "pie".
DOCS = (
    ["fresh apple pie recipe"] * 3
    + ["old apple tree", "big apple tree", "tall apple tree", "green apple tree", "young apple tree", "the apple tree"]
)


class TrigramScorerTests(unittest.TestCase):
    def test_from_lines_keeps_only_frequent_triples(self) -> None:
        scorer = LocalNgramScorer.from_lines(LINES, trigram_min_count=2)
        self.assertEqual(scorer._t, {("fresh", "apple", "pie"): 2})
        self.assertFalse(LocalNgramScorer.from_lines(LINES).has_trigrams)
        self.assertEqual(len(LocalNgramScorer.from_lines(LINES, trigram_min_count=1)._t), 4)

    def test_payload_roundtrip_and_old_payloads(self) -> None:
        scorer = LocalNgramScorer.from_lines(LINES, trigram_min_count=2)
        loaded = LocalNgramScorer.from_payload(scorer.to_payload())
        self.assertEqual(loaded._t, scorer._t)
        payload = scorer.to_payload()
        del payload["trigrams"]
        self.assertFalse(LocalNgramScorer.from_payload(payload).has_trigrams)
        payload["trigrams"] = {"bad key": 1}
        with self.assertRaises(ValueError):
            LocalNgramScorer.from_payload(payload)

    def test_seen_triple_beats_backoff(self) -> None:
        scorer = LocalNgramScorer.from_lines(LINES, trigram_min_count=2)
        pie = scorer.continuation_score(["fresh", "apple"], ["pie"])
        tree = scorer.continuation_score(["fresh", "apple"], ["tree"])
        self.assertGreater(pie, tree)
        # With one word of context "tree" wins: it follows "apple" more often.
        self.assertGreater(scorer.continuation_score(["apple"], ["tree"]), scorer.continuation_score(["apple"], ["pie"]))
        self.assertEqual(scorer.continuation_score(["fresh", "apple"], []), 0.0)

    def test_overlay_matches_merged_model(self) -> None:
        base = LocalNgramScorer.from_lines(LINES, trigram_min_count=1)
        live = LocalNgramScorer.from_lines([["fresh", "apple", "tart"], ["fresh", "apple", "pie"]], trigram_min_count=1)
        overlay = OverlayNgramScorer(base, live)
        merged = base.merge(live)
        self.assertTrue(overlay.has_trigrams)
        for history, added in [
            (["fresh", "apple"], ["pie"]),
            (["fresh", "apple"], ["tart"]),
            (["apple"], ["tree", "house"]),
            ([], ["unknown"]),
        ]:
            with self.subTest(history=history, added=added):
                self.assertAlmostEqual(overlay.continuation_score(history, added), merged.continuation_score(history, added))


class TrigramRescoringTests(unittest.TestCase):
    def test_two_words_of_context_shift_scores_toward_the_seen_triple(self) -> None:
        with _patched():
            index = Autocomplete.create(DOCS)
            # Candidates as the search would produce them for "... apple ", rescored with
            # "fresh apple" as the last two typed words.
            items = [
                replace(item, text="fresh " + item.text)
                for item in index.inspect("apple ", topk=10, max_words=1, suggest_config=SuggestConfig(trigram_weight=0.0))
            ]
            by_text = {item.text: item for item in items}
            self.assertGreater(by_text["fresh apple tree"].score, by_text["fresh apple pie"].score)
            rescored = index._view._rescore_with_trigrams("fresh apple ", items, index.suggest_config)
            self.assertEqual(rescored[0].text, "fresh apple pie")
            adjustments = {item.text: item.breakdown.trigram_adjustment for item in rescored}
            self.assertEqual(adjustments["fresh apple pie"], 0.0)  # P(pie | fresh apple) = 1
            self.assertLess(adjustments["fresh apple tree"], 0.0)
            for item in rescored:
                self.assertEqual(item.score, item.breakdown.final_score)

    def test_uses_counts_from_live_segments(self) -> None:
        with _patched():
            index = Autocomplete.create(DOCS[3:] + ["fresh apple pie"])
            before = index.inspect("fresh apple ", topk=10, max_words=1)
            index.add_documents(DOCS[:3])
            self.assertEqual(index.segment_count, 2)
            after = index.inspect("fresh apple ", topk=10, max_words=1)
            adjustment = lambda items: next(i.breakdown.trigram_adjustment for i in items if i.text == "fresh apple pie")
            # No triple reaches the minimum count in the base alone, so rescoring is off;
            # counting the live segment turns it on.
            self.assertEqual(adjustment(before), 0.0)
            self.assertNotEqual(adjustment(after), 0.0)
            index.compact()
            compacted = index.inspect("fresh apple ", topk=10, max_words=1)
            self.assertAlmostEqual(adjustment(compacted), adjustment(after))

    def test_off_switches(self) -> None:
        with _patched():
            for index, config in [
                (Autocomplete.create(DOCS, build_config=BuildConfig(trigram_min_count=0)), None),
                (Autocomplete.create(DOCS), SuggestConfig(trigram_weight=0.0)),
            ]:
                for item in index.inspect("fresh apple ", topk=10, max_words=1, suggest_config=config):
                    self.assertEqual(item.breakdown.trigram_adjustment, 0.0)

    def test_config_validation(self) -> None:
        with self.assertRaises(ValueError):
            SuggestConfig(trigram_weight=-1)
        with self.assertRaises(ValueError):
            BuildConfig(trigram_min_count=-1)


if __name__ == "__main__":
    unittest.main()
