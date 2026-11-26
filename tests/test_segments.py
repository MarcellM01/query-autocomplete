from __future__ import annotations

import sqlite3
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import query_autocomplete.engine as engine_module
from query_autocomplete import AdaptiveStore, Autocomplete, BuildConfig, Document
from query_autocomplete.scoring.local_scorer import LocalNgramScorer, OverlayNgramScorer

from tests.test_support import fake_marisa_trie_module


BASE_DOCS = [
    Document(text="how to build a deck", doc_id="deck"),
    Document(text="how to build a desk", doc_id="desk"),
    Document(text="how to build with python", doc_id="python"),
]


def _patched():
    return patch.dict(sys.modules, {"marisa_trie": fake_marisa_trie_module()})


def _mentions(results: list[str], word: str) -> bool:
    return any(word in suggestion.split() for suggestion in results)


class OverlayScorerTests(unittest.TestCase):
    def test_overlay_scores_match_a_fully_merged_model(self) -> None:
        base = LocalNgramScorer.from_lines([["how", "to", "build", "a", "deck"], ["how", "to", "bake", "bread"]])
        live = LocalNgramScorer.from_lines([["how", "to", "bake", "cake"], ["sourdough", "bread", "recipe"]])
        merged = base.merge(live)
        overlay = OverlayNgramScorer(base, live)
        for text in ["how to", "how to bake cake", "sourdough bread", "unknown words here", "deck", ""]:
            with self.subTest(text=text):
                self.assertEqual(overlay.score(text), merged.score(text))


class AutocompleteSegmentTests(unittest.TestCase):
    def test_added_documents_are_searchable_immediately_without_rebuilding_the_base(self) -> None:
        with _patched():
            index = Autocomplete.create(BASE_DOCS)
            base_before = index._base
            self.assertEqual(index.add_documents([Document(text="how to bake sourdough bread", doc_id="bread")]), 1)
            self.assertIs(index._base, base_before)
            self.assertEqual(index.segment_count, 2)
            self.assertTrue(_mentions(index.suggest("how to bak", topk=5), "bake"))
            self.assertTrue(_mentions(index.suggest("sourd", topk=5), "sourdough"))
            # Old content is still served from the base.
            self.assertTrue(_mentions(index.suggest("how to bui", topk=5), "build"))

    def test_compaction_folds_segments_into_one_base(self) -> None:
        with _patched():
            index = Autocomplete.create(BASE_DOCS)
            index.add_documents(["how to bake sourdough bread"])
            index.compact()  # explicit: the live segment alone never forces one
            self.assertEqual(index.segment_count, 2)
            index._base_dirty = True  # simulate a pending compaction
            index.compact()
            self.assertEqual(index.segment_count, 1)
            self.assertTrue(_mentions(index.suggest("sourd", topk=5), "sourdough"))

    def test_large_live_segment_is_frozen_and_compacted_in_background(self) -> None:
        with _patched():
            index = Autocomplete.create(BASE_DOCS, build_config=BuildConfig(live_segment_max_words=5))
            index.add_documents(["sourdough bread needs a long slow rise overnight"])
            # Over the limit: frozen, and a background compaction folds it into the base.
            index.compact()
            self.assertEqual(index.segment_count, 1)
            self.assertEqual(index.document_count, 4)
            self.assertTrue(_mentions(index.suggest("sourd", topk=5), "sourdough"))

    def test_frozen_segments_are_merged_when_compaction_cannot_keep_up(self) -> None:
        with _patched():
            index = Autocomplete.create(
                BASE_DOCS, build_config=BuildConfig(live_segment_max_words=2, max_frozen_segments=2)
            )
            index._auto_compact = False  # compaction "cannot keep up"
            for text in ["alpha beta gamma", "delta epsilon zeta", "eta theta iota", "kappa lambda mu"]:
                index.add_documents([text])
            self.assertLessEqual(len(index._frozen), 2)
            for prefix in ["alph", "delt", "thet", "lamb"]:
                self.assertTrue(index.suggest(prefix, topk=5), prefix)

    def test_removing_a_recent_document_takes_effect_immediately(self) -> None:
        with _patched():
            index = Autocomplete.create(BASE_DOCS)
            index.add_documents([Document(text="sourdough bread recipe", doc_id="bread")])
            self.assertTrue(_mentions(index.suggest("sourd", topk=5), "sourdough"))
            self.assertEqual(index.remove_document("bread"), 1)
            self.assertFalse(_mentions(index.suggest("sourd", topk=5), "sourdough"))
            self.assertEqual(index.segment_count, 1)

    def test_removing_base_content_with_wait_is_gone_on_return(self) -> None:
        with _patched():
            index = Autocomplete.create(BASE_DOCS)
            self.assertTrue(_mentions(index.suggest("pyth", topk=5), "python"))
            self.assertEqual(index.remove_document("python", wait=True), 1)
            self.assertFalse(_mentions(index.suggest("pyth", topk=5), "python"))
            self.assertEqual(index.segment_count, 1)

    def test_removing_base_content_without_wait_is_eventually_gone(self) -> None:
        with _patched():
            index = Autocomplete.create(BASE_DOCS)
            index.remove_document("python")
            index.compact()  # waits for the background compaction
            self.assertFalse(_mentions(index.suggest("pyth", topk=5), "python"))

    def test_compaction_is_redone_if_a_document_it_includes_is_removed_meanwhile(self) -> None:
        with _patched():
            index = Autocomplete.create(BASE_DOCS)
            index.add_documents([Document(text="sourdough bread recipe", doc_id="bread")])
            started, release = threading.Event(), threading.Event()
            real_compile = engine_module.compile_segment
            calls: list[int] = []

            def slow_compile(*args, **kwargs):
                calls.append(1)
                if len(calls) == 1:
                    started.set()
                    self.assertTrue(release.wait(timeout=10))
                return real_compile(*args, **kwargs)

            index._base_dirty = True
            with patch.object(engine_module, "compile_segment", slow_compile):
                worker = threading.Thread(target=index.compact)
                worker.start()
                self.assertTrue(started.wait(timeout=10))
                # Removed while the first compaction is compiling a snapshot that includes it.
                index.remove_document("bread")
                release.set()
                worker.join(timeout=20)
            index.compact()
            self.assertGreaterEqual(len(calls), 2)
            self.assertFalse(_mentions(index.suggest("sourd", topk=5), "sourdough"))

    def test_background_compaction_error_is_raised_on_the_next_write(self) -> None:
        with _patched():
            index = Autocomplete.create(BASE_DOCS)

            def broken(*_args, **_kwargs):
                raise RuntimeError("compile failed")

            with patch.object(engine_module, "compile_segment", broken):
                index.remove_document("python")
                thread = index._compaction_thread
                if thread is not None:
                    thread.join(timeout=10)
            # Queries keep working from the existing segments.
            self.assertTrue(index.suggest("how to bui", topk=5))
            with self.assertRaisesRegex(RuntimeError, "Background compaction failed"):
                index.add_documents(["more text here"])

    def test_queries_stay_correct_while_documents_are_added_concurrently(self) -> None:
        with _patched():
            index = Autocomplete.create(BASE_DOCS, build_config=BuildConfig(live_segment_max_words=30))
            errors: list[BaseException] = []
            stop = threading.Event()

            def query_loop() -> None:
                while not stop.is_set():
                    try:
                        self.assertTrue(index.suggest("how to bui", topk=5))
                    except BaseException as exc:  # noqa: BLE001
                        errors.append(exc)
                        return

            readers = [threading.Thread(target=query_loop) for _ in range(4)]
            for reader in readers:
                reader.start()
            for number in range(40):
                index.add_documents([f"note number {number} about topic{number} and more words"])
            stop.set()
            for reader in readers:
                reader.join(timeout=10)
            index.compact()
            self.assertEqual(errors, [])
            self.assertEqual(index.document_count, 43)
            self.assertTrue(index.suggest("topic3", topk=5))


class SavedSegmentTests(unittest.TestCase):
    def test_saved_index_keeps_recent_documents_and_can_keep_growing(self) -> None:
        with _patched():
            with tempfile.TemporaryDirectory() as tmpdir:
                index = Autocomplete.create(BASE_DOCS)
                index.add_documents([Document(text="sourdough bread recipe", doc_id="bread")])
                index.save(Path(tmpdir) / "index")
                loaded = Autocomplete.load(Path(tmpdir) / "index")
                self.assertEqual(loaded.document_count, 4)
                self.assertEqual(loaded.segment_count, 2)
                self.assertEqual(loaded.suggest("sourd", topk=5), index.suggest("sourd", topk=5))
                loaded.add_documents(["banana bread with walnuts"])
                self.assertTrue(_mentions(loaded.suggest("walnu", topk=5), "walnuts"))
                self.assertEqual(loaded.remove_document("deck", wait=True), 1)
                self.assertFalse(_mentions(loaded.suggest("how to build a d", topk=5), "deck"))

    def test_save_never_writes_content_of_removed_documents(self) -> None:
        with _patched():
            with tempfile.TemporaryDirectory() as tmpdir:
                index = Autocomplete.create(
                    BASE_DOCS + [Document(text="confidential zanzibar project", doc_id="secret")]
                )
                index.remove_document("secret")  # base content; compaction pending
                target = index.save(Path(tmpdir) / "index")
                for path in target.iterdir():
                    self.assertNotIn(b"zanzibar", path.read_bytes(), path.name)


class StoreSegmentTests(unittest.TestCase):
    def test_store_adds_are_searchable_immediately_and_survive_reopen(self) -> None:
        with _patched():
            with tempfile.TemporaryDirectory() as tmpdir:
                db = str(Path(tmpdir) / "store.sqlite3")
                store = AdaptiveStore.open(db)
                store.add_documents(BASE_DOCS)
                self.assertTrue(store.suggest("how to bui", topk=5))
                store.add_documents([Document(text="sourdough bread recipe", doc_id="bread")])
                self.assertTrue(_mentions(store.suggest("sourd", topk=5), "sourdough"))
                self._forget_engines()
                reopened = AdaptiveStore.open(db)
                self.assertTrue(_mentions(reopened.suggest("sourd", topk=5), "sourdough"))
                self.assertTrue(_mentions(reopened.suggest("how to bui", topk=5), "build"))

    def test_reopened_store_only_compiles_documents_added_after_the_persisted_base(self) -> None:
        with _patched():
            with tempfile.TemporaryDirectory() as tmpdir:
                db = str(Path(tmpdir) / "store.sqlite3")
                store = AdaptiveStore.open(db)
                store.add_documents(BASE_DOCS)
                store.warm()  # first build persists the base
                store.add_documents([Document(text="sourdough bread recipe", doc_id="bread")])
                self._forget_engines()
                real_compile = engine_module.compile_segment
                compiled_counts: list[int] = []

                def counting_compile(keyed_documents, **kwargs):
                    compiled_counts.append(len(keyed_documents))
                    return real_compile(keyed_documents, **kwargs)

                with patch.object(engine_module, "compile_segment", counting_compile):
                    AdaptiveStore.open(db).warm()
                self.assertEqual(compiled_counts, [1])

    def test_compaction_persists_a_base_that_covers_every_document(self) -> None:
        with _patched():
            with tempfile.TemporaryDirectory() as tmpdir:
                db = Path(tmpdir) / "store.sqlite3"
                store = AdaptiveStore.open(str(db))
                store.add_documents(BASE_DOCS)
                store.warm()
                store.add_documents([Document(text="sourdough bread recipe", doc_id="bread")])
                engine = store._serving_engine()
                assert engine is not None
                engine._base_dirty = True
                store.compact()
                conn = sqlite3.connect(db)
                try:
                    count = conn.execute("SELECT count(*) FROM compiled_indexes").fetchone()[0]
                finally:
                    conn.close()
                self.assertEqual(count, 1)
                self._forget_engines()
                reopened = AdaptiveStore.open(str(db))
                self.assertEqual(reopened._serving_engine().segment_count, 1)  # type: ignore[union-attr]

    def test_document_deleted_while_closed_is_compacted_away_on_reopen(self) -> None:
        with _patched():
            with tempfile.TemporaryDirectory() as tmpdir:
                db = str(Path(tmpdir) / "store.sqlite3")
                store = AdaptiveStore.open(db)
                store.add_documents(BASE_DOCS)
                store.warm()
                self._forget_engines()
                # Deleted with no engine loaded: the persisted base still contains it.
                AdaptiveStore.open(db)._store.delete_document("python")
                reopened = AdaptiveStore.open(db)
                reopened.compact()
                self.assertFalse(_mentions(reopened.suggest("pyth", topk=5), "python"))

    def test_store_remove_with_wait_is_gone_on_return(self) -> None:
        with _patched():
            store = AdaptiveStore.open(":memory:")
            store.add_documents(BASE_DOCS)
            self.assertTrue(_mentions(store.suggest("pyth", topk=5), "python"))
            store.remove_document("python", wait=True)
            self.assertFalse(_mentions(store.suggest("pyth", topk=5), "python"))

    def test_clear_detaches_the_engine_so_late_compactions_cannot_resurrect_content(self) -> None:
        with _patched():
            store = AdaptiveStore.open(":memory:")
            store.add_documents(BASE_DOCS)
            old_engine = store._serving_engine()
            assert old_engine is not None
            store.clear()
            self.assertIsNone(old_engine._on_new_base)
            self.assertEqual(store.suggest("how to bui", topk=5), [])
            self.assertIsNone(store._store.load_current_index_record())

    @staticmethod
    def _forget_engines() -> None:
        import query_autocomplete.adaptive as adaptive_module

        with adaptive_module._ENGINE_CACHE_LOCK:
            adaptive_module._ENGINE_CACHE.clear()


if __name__ == "__main__":
    unittest.main()
