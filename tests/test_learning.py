from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

from query_autocomplete import AdaptiveStore, Autocomplete, Document, LearningConfig, QueryLearner
from query_autocomplete.learning import learned_doc_id

from tests.test_support import fake_marisa_trie_module


DOCS = [
    Document(text="how to build a deck", doc_id="deck"),
    Document(text="how to build a desk", doc_id="desk"),
    Document(text="how to bake bread", doc_id="bread"),
]
DAY = 86_400.0


class FakeClock:
    def __init__(self) -> None:
        self.now = 1_000_000.0

    def __call__(self) -> float:
        return self.now


def _patched():
    return patch.dict(sys.modules, {"marisa_trie": fake_marisa_trie_module()})


class QueryLearnerTests(unittest.TestCase):
    def setUp(self) -> None:
        self._patch = _patched()
        self._patch.start()
        self.index = Autocomplete.create(DOCS)
        self.clock = FakeClock()

    def tearDown(self) -> None:
        self._patch.stop()

    def learner(self, **config) -> QueryLearner:
        config.setdefault("promote_after", None)
        return QueryLearner(self.index, config=LearningConfig(**config), clock=self.clock)

    def test_learned_query_is_suggested_only_after_min_count(self) -> None:
        learner = self.learner(min_count=2)
        learner.record("How to build a treehouse")
        self.assertNotIn("how to build a treehouse", learner.suggest("how to bu", topk=10))
        learner.record("how to   build a TREEHOUSE")  # normalized to the same query
        self.assertIn("how to build a treehouse", learner.suggest("how to bu", topk=10))
        self.assertIn("how to build a treehouse", learner.suggest("how to build a tr", topk=10))
        self.assertAlmostEqual(learner.count("how to build a treehouse"), 2.0)

    def test_trailing_space_and_max_words(self) -> None:
        learner = self.learner(min_count=1)
        learner.record("deck stain colors for outdoor wood")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # max_words beyond the build budget is fine here
            self.assertIn("deck stain colors for outdoor wood", learner.suggest("deck ", topk=10, max_words=5))
        # Five more words than typed do not fit into max_words=4.
        self.assertNotIn("deck stain colors for outdoor wood", learner.suggest("deck ", topk=10, max_words=4))
        # "deck" alone is complete, so it is not its own completion.
        learner.record("deck")
        self.assertNotIn("deck", learner.suggest("deck ", topk=10))

    def test_boost_reorders_index_suggestions(self) -> None:
        learner = self.learner(min_count=1, boost=5.0)
        before = self.index.suggest("how to b", topk=5)
        target = before[-1]
        for _ in range(10):
            learner.record(target)
        items = learner.inspect("how to b", topk=5)
        self.assertEqual(items[0].text, target)
        self.assertGreater(items[0].breakdown.learned_boost, 0)
        self.assertEqual(items[0].score, items[0].breakdown.final_score)

    def test_uses_close_together_count_in_full(self) -> None:
        learner = self.learner(min_count=2, promote_after=3)
        for _ in range(3):
            learner.record("how to build a treehouse")
            self.clock.now += 3600  # an hour apart: decayed, but within the threshold slack
        learner.flush()
        self.assertIn("how to build a treehouse", learner.suggest("how to bu", topk=10))
        self.assertEqual(self.index.document_count, 4)

    def test_counts_decay_with_half_life(self) -> None:
        learner = self.learner(min_count=2, half_life_days=7)
        for _ in range(4):
            learner.record("how to build a treehouse")
        self.clock.now += 7 * DAY
        self.assertAlmostEqual(learner.count("how to build a treehouse"), 2.0)
        self.assertIn("how to build a treehouse", learner.suggest("how to bu", topk=10))
        self.clock.now += 7 * DAY
        self.assertAlmostEqual(learner.count("how to build a treehouse"), 1.0)
        self.assertNotIn("how to build a treehouse", learner.suggest("how to bu", topk=10))
        learner.record("how to build a treehouse")  # decayed 1.0 + 1
        self.assertAlmostEqual(learner.count("how to build a treehouse"), 2.0)

    def test_promotion_adds_new_paths_to_the_index(self) -> None:
        learner = self.learner(min_count=2, promote_after=3)
        for _ in range(2):
            learner.record("sourdough starter feeding schedule")
        learner.flush()
        self.assertEqual(self.index.document_count, 3)
        learner.record("sourdough starter feeding schedule")
        learner.flush()
        self.assertEqual(self.index.document_count, 4)
        doc_ids = {document.doc_id for document in self.index.export_documents()}
        self.assertIn(learned_doc_id("sourdough starter feeding schedule"), doc_ids)
        # The index itself now knows the words, without the learner.
        self.assertTrue(any("sourdough" in s for s in self.index.suggest("sourd", topk=5)))
        # Promoted once only.
        for _ in range(5):
            learner.record("sourdough starter feeding schedule")
        learner.flush()
        self.assertEqual(self.index.document_count, 4)

    def test_max_promoted_caps_index_growth(self) -> None:
        learner = self.learner(min_count=1, promote_after=1, max_promoted=2)
        for query in ["alpha one", "beta two", "gamma three"]:
            learner.record(query)
        learner.flush()
        self.assertEqual(self.index.document_count, 5)

    def test_forget_removes_query_and_promoted_document(self) -> None:
        learner = self.learner(min_count=1, promote_after=1)
        learner.record("my secret project codename")
        learner.flush()
        self.assertIn("my secret project codename", learner.suggest("my sec", topk=10))
        self.assertTrue(learner.forget("My Secret Project Codename", wait=True))
        self.assertNotIn("my secret project codename", learner.suggest("my sec", topk=10))
        self.assertFalse(any("secret" in s for s in self.index.suggest("my sec", topk=10)))
        self.assertEqual(self.index.document_count, 3)
        self.assertFalse(learner.forget("my secret project codename"))

    def test_tenants_are_isolated(self) -> None:
        alice = self.learner(min_count=1)
        bob = self.learner(min_count=1)
        alice.record("how to build a treehouse")
        self.assertIn("how to build a treehouse", alice.suggest("how to bu", topk=10))
        self.assertNotIn("how to build a treehouse", bob.suggest("how to bu", topk=10))
        self.assertEqual(self.index.document_count, 3)

    def test_guardrails(self) -> None:
        learner = self.learner(min_count=1, max_query_words=4, max_query_chars=30)
        self.assertFalse(learner.record(""))
        self.assertFalse(learner.record("   !!! "))
        self.assertFalse(learner.record("one two three four five"))
        self.assertFalse(learner.record("x" * 31))
        self.assertFalse(learner.record("fine query", weight=0))
        self.assertFalse(learner.record("fine query", weight=float("nan")))
        self.assertTrue(learner.record("fine query"))
        with self.assertRaises(TypeError):
            learner.record(None)  # type: ignore[arg-type]
        self.assertEqual(learner.query_count, 1)

    def test_max_queries_prunes_least_used(self) -> None:
        learner = self.learner(min_count=1, max_queries=10)
        for _ in range(5):
            learner.record("popular query")
        for i in range(30):
            learner.record(f"rare query {i}")
        self.assertLessEqual(learner.query_count, 10)
        self.assertGreater(learner.count("popular query"), 4)
        self.assertEqual(learner.top(1)[0][0], "popular query")

    def test_save_and_load_roundtrip(self) -> None:
        learner = self.learner(min_count=2, promote_after=3)
        for _ in range(3):
            learner.record("how to build a treehouse")
        learner.record("one off")
        learner.flush()
        with tempfile.TemporaryDirectory() as tmp:
            path = learner.save(Path(tmp) / "learned.json")
            loaded = QueryLearner.load(path, self.index, config=learner.config, clock=self.clock)
            self.assertEqual(loaded.query_count, 2)
            self.assertIn("how to build a treehouse", loaded.suggest("how to bu", topk=10))
            # Already promoted: recording more does not add it again.
            loaded.record("how to build a treehouse")
            loaded.flush()
            self.assertEqual(self.index.document_count, 4)
            (Path(tmp) / "bad.json").write_text(json.dumps({"format": "other"}))
            with self.assertRaises(ValueError):
                QueryLearner.load(Path(tmp) / "bad.json", self.index)

    def test_background_promotion_failure_is_reported(self) -> None:
        learner = self.learner(min_count=1, promote_after=1)
        with patch.object(Autocomplete, "add_documents", side_effect=OSError("boom")):
            learner.record("broken promotion")
            with self.assertRaises(RuntimeError):
                learner.flush()
        # It can be promoted again once the index works.
        learner.record("broken promotion")
        learner.flush()
        self.assertEqual(self.index.document_count, 4)

    def test_concurrent_records_and_queries(self) -> None:
        learner = self.learner(min_count=1, promote_after=3)
        errors: list[BaseException] = []

        def writer(n: int) -> None:
            try:
                for i in range(200):
                    learner.record(f"how to build thing {i % 20} for {n}")
            except BaseException as exc:  # pragma: no cover - reported below
                errors.append(exc)

        def reader() -> None:
            try:
                for _ in range(200):
                    learner.suggest("how to bu", topk=5)
            except BaseException as exc:  # pragma: no cover - reported below
                errors.append(exc)

        threads = [threading.Thread(target=writer, args=(n,)) for n in range(3)] + [
            threading.Thread(target=reader) for _ in range(3)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        learner.flush()
        self.assertEqual(errors, [])
        self.assertEqual(self.index.document_count, 3 + 60)

    def test_config_validation(self) -> None:
        for bad in [
            {"min_count": -1},
            {"boost": -0.1},
            {"half_life_days": 0},
            {"max_queries": 0},
            {"promote_after": -1},
            {"max_query_words": True},
        ]:
            with self.subTest(config=bad), self.assertRaises((ValueError, TypeError)):
                LearningConfig(**bad)


class AdaptiveStoreLearningTests(unittest.TestCase):
    def test_promoted_queries_are_persisted_in_the_store(self) -> None:
        with _patched(), tempfile.TemporaryDirectory() as tmp:
            url = f"sqlite:///{Path(tmp) / 'ac.sqlite3'}"
            store = AdaptiveStore.open(url)
            store.add_documents(DOCS)
            learner = QueryLearner(store, config=LearningConfig(min_count=1, promote_after=2))
            learner.record("sourdough starter feeding schedule")
            learner.record("sourdough starter feeding schedule")
            learner.flush()
            self.assertIn("sourdough starter feeding schedule", learner.suggest("sourd", topk=5))
            reopened = AdaptiveStore.open(url)
            doc_ids = {document.doc_id for document in reopened.list_documents()}
            self.assertIn(learned_doc_id("sourdough starter feeding schedule"), doc_ids)
            self.assertTrue(any("sourdough" in s for s in reopened.suggest("sourd", topk=5)))

    def test_learner_on_an_empty_store(self) -> None:
        with _patched(), tempfile.TemporaryDirectory() as tmp:
            store = AdaptiveStore.open(f"sqlite:///{Path(tmp) / 'ac.sqlite3'}")
            learner = QueryLearner(store, config=LearningConfig(min_count=1, promote_after=None))
            self.assertTrue(learner.record("first query ever"))
            self.assertEqual(learner.suggest("first", topk=5), ["first query ever"])


if __name__ == "__main__":
    unittest.main()
