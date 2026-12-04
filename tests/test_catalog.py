from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from query_autocomplete import Autocomplete, Collections, Document

from tests.test_support import fake_marisa_trie_module


V1 = ["how to build a deck", "how to build a desk", "how to build with python"]
V2 = ["how to bake sourdough bread", "how to bake a cake", "how to bake cookies"]


def _patched():
    return patch.dict(sys.modules, {"marisa_trie": fake_marisa_trie_module()})


def _mentions(results: list[str], word: str) -> bool:
    return any(word in suggestion.split() for suggestion in results)


class CollectionsTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "search"
        self._patch = _patched()
        self._patch.start()

    def tearDown(self) -> None:
        self._patch.stop()
        self._tmp.cleanup()

    def test_create_save_list_and_serve_by_name(self) -> None:
        catalog = Collections(self.root)
        catalog.create("v1", V1)
        catalog.save("v2", Autocomplete.create(V2))
        self.assertEqual(catalog.names(), ["v1", "v2"])
        self.assertTrue(_mentions(catalog.suggest("v1", "how to bu", topk=5), "build"))
        self.assertTrue(_mentions(catalog.suggest("v2", "how to ba", topk=5), "bake"))
        self.assertIn("v1", catalog)
        self.assertNotIn("nope", catalog)
        with self.assertRaises(KeyError):
            catalog.suggest("nope", "how")

    def test_alias_switch_is_atomic_and_preloads_target(self) -> None:
        catalog = Collections(self.root, max_loaded=0)
        catalog.create("v1", V1)
        catalog.create("v2", V2)
        catalog.set_alias("prod", "v1")
        self.assertEqual(catalog.aliases(), {"prod": "v1"})
        self.assertEqual(catalog.resolve("prod"), "v1")
        self.assertTrue(_mentions(catalog.suggest("prod", "how to bu", topk=5), "build"))
        catalog.set_alias("prod", "v2")
        self.assertIn("v2", catalog.loaded)
        # Nothing points at v1 any more, so it is dropped from memory.
        self.assertNotIn("v1", catalog.loaded)
        self.assertTrue(_mentions(catalog.suggest("prod", "how to ba", topk=5), "bake"))
        self.assertFalse(_mentions(catalog.suggest("prod", "how to bu", topk=5), "build"))
        # Roll back.
        catalog.set_alias("prod", "v1")
        self.assertTrue(_mentions(catalog.suggest("prod", "how to bu", topk=5), "build"))

    def test_aliases_persist_across_catalog_instances(self) -> None:
        catalog = Collections(self.root)
        catalog.create("v1", V1)
        catalog.set_alias("prod", "v1")
        reopened = Collections(self.root)
        self.assertEqual(reopened.aliases(), {"prod": "v1"})
        self.assertTrue(_mentions(reopened.suggest("prod", "how to bu", topk=5), "build"))

    def test_another_process_switching_an_alias_is_picked_up_without_blocking(self) -> None:
        writer = Collections(self.root)
        writer.create("v1", V1)
        writer.create("v2", V2)
        writer.set_alias("prod", "v1")
        reader = Collections(self.root, refresh_interval=0, max_loaded=0)
        self.assertTrue(_mentions(reader.suggest("prod", "how to bu", topk=5), "build"))
        writer.set_alias("prod", "v2")
        # The first query after the switch still answers (from v1) while v2 loads.
        reader.suggest("prod", "how to")
        deadline = time.monotonic() + 10
        while reader.resolve("prod") != "v2" and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(reader.resolve("prod"), "v2")
        self.assertTrue(_mentions(reader.suggest("prod", "how to ba", topk=5), "bake"))
        self.assertEqual(reader.loaded, ["v2"])

    def test_explicit_refresh_waits_for_the_switch(self) -> None:
        writer = Collections(self.root)
        writer.create("v1", V1)
        writer.create("v2", V2)
        writer.set_alias("prod", "v1")
        reader = Collections(self.root, refresh_interval=None, max_loaded=0)
        reader.suggest("prod", "how")
        writer.set_alias("prod", "v2")
        self.assertEqual(reader.resolve("prod"), "v1")
        reader.refresh()
        self.assertEqual(reader.resolve("prod"), "v2")

    def test_rewritten_collection_is_reloaded(self) -> None:
        writer = Collections(self.root)
        writer.create("v1", V1)
        reader = Collections(self.root, refresh_interval=None)
        self.assertFalse(_mentions(reader.suggest("v1", "how to ba", topk=5), "bake"))
        writer.create("v1", V2, overwrite=True)
        reader.refresh()
        self.assertTrue(_mentions(reader.suggest("v1", "how to ba", topk=5), "bake"))

    def test_added_documents_are_served_and_saved_back(self) -> None:
        catalog = Collections(self.root)
        catalog.create("v1", V1)
        catalog.set_alias("prod", "v1")
        catalog.get("prod").add_documents([Document(text="how to bake sourdough bread", doc_id="bread")])
        self.assertTrue(_mentions(catalog.suggest("prod", "how to ba", topk=5), "bake"))
        catalog.save("v1", catalog.get("prod"), overwrite=True)
        self.assertTrue(_mentions(Collections(self.root).suggest("prod", "how to ba", topk=5), "bake"))

    def test_guards(self) -> None:
        catalog = Collections(self.root)
        catalog.create("v1", V1)
        with self.assertRaises(FileExistsError):
            catalog.create("v1", V2)
        for bad in ["", ".hidden", "a/b", "..", "x" * 200, "a b"]:
            with self.subTest(name=bad), self.assertRaises(ValueError):
                catalog.create(bad, V1)
        with self.assertRaises(KeyError):
            catalog.set_alias("prod", "missing")
        with self.assertRaises(ValueError):
            catalog.set_alias("v1", "v1")
        catalog.set_alias("prod", "v1")
        with self.assertRaises(ValueError):
            catalog.create("prod", V1)
        with self.assertRaises(ValueError):
            catalog.delete("v1")
        catalog.remove_alias("prod")
        with self.assertRaises(KeyError):
            catalog.remove_alias("prod")
        catalog.delete("v1")
        self.assertEqual(catalog.names(), [])
        self.assertEqual(sorted(os.listdir(self.root / "collections")), [])
        with self.assertRaises(KeyError):
            catalog.delete("v1")

    def test_corrupt_or_foreign_alias_files_are_ignored(self) -> None:
        catalog = Collections(self.root)
        catalog.create("v1", V1)
        catalog.set_alias("prod", "v1")
        (self.root / "aliases" / "broken").write_text("not json")
        (self.root / "aliases" / "evil").write_text(json.dumps({"collection": "../../etc"}))
        (self.root / "aliases" / ".prod.tmp-x").write_text(json.dumps({"collection": "v1"}))
        self.assertEqual(Collections(self.root).aliases(), {"prod": "v1"})

    def test_failed_background_reload_keeps_serving_old_target(self) -> None:
        writer = Collections(self.root)
        writer.create("v1", V1)
        writer.create("v2", V2)
        writer.set_alias("prod", "v1")
        reader = Collections(self.root, refresh_interval=None)
        reader.suggest("prod", "how")
        writer.set_alias("prod", "v2")
        with patch.object(Autocomplete, "load", side_effect=OSError("disk gone")):
            with self.assertRaises(OSError):
                reader.refresh()
        self.assertEqual(reader.resolve("prod"), "v1")
        self.assertIsInstance(reader.last_error, OSError)
        self.assertTrue(_mentions(reader.suggest("prod", "how to bu", topk=5), "build"))

    def test_concurrent_queries_during_switches(self) -> None:
        catalog = Collections(self.root, refresh_interval=0)
        catalog.create("v1", V1)
        catalog.create("v2", V2)
        catalog.set_alias("prod", "v1")
        errors: list[BaseException] = []
        stop = threading.Event()

        def query() -> None:
            while not stop.is_set():
                try:
                    results = catalog.suggest("prod", "how to b", topk=5)
                    assert results, "empty result during switch"
                except BaseException as exc:  # pragma: no cover - reported below
                    errors.append(exc)
                    return

        threads = [threading.Thread(target=query) for _ in range(4)]
        for thread in threads:
            thread.start()
        for i in range(20):
            catalog.set_alias("prod", "v2" if i % 2 == 0 else "v1")
        stop.set()
        for thread in threads:
            thread.join()
        self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()
