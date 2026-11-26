from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from query_autocomplete import Autocomplete, BuildConfig, Document, SuggestConfig

from tests.test_support import fake_marisa_trie_module


class InputValidationTests(unittest.TestCase):
    def test_single_string_is_rejected_instead_of_split_into_characters(self) -> None:
        with self.assertRaisesRegex(TypeError, "Wrap it in a list"):
            Autocomplete.create("how to build a deck")  # type: ignore[arg-type]

    def test_generators_are_accepted(self) -> None:
        with patch.dict(sys.modules, {"marisa_trie": fake_marisa_trie_module()}):
            index = Autocomplete.create(line for line in ["how to build a deck", "how to build a desk"])
            self.assertTrue(index.suggest("how to bu"))

    def test_non_text_files_are_rejected_with_guidance(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            pdf = Path(tmpdir) / "handbook.pdf"
            pdf.write_bytes(b"%PDF-1.7")
            with self.assertRaisesRegex(ValueError, "Extract the text yourself"):
                Autocomplete.create([pdf])

    def test_plain_text_files_are_read(self) -> None:
        with patch.dict(sys.modules, {"marisa_trie": fake_marisa_trie_module()}):
            with tempfile.TemporaryDirectory() as tmpdir:
                notes = Path(tmpdir) / "notes.md"
                notes.write_text("how to build a deck\nhow to build a desk\n", encoding="utf-8")
                self.assertTrue(Autocomplete.create([notes]).suggest("how to bu"))

    def test_non_string_query_is_rejected(self) -> None:
        with patch.dict(sys.modules, {"marisa_trie": fake_marisa_trie_module()}):
            index = Autocomplete.create(["how to build a deck"])
            with self.assertRaises(TypeError):
                index.suggest(None)  # type: ignore[arg-type]

    def test_config_values_are_validated_up_front(self) -> None:
        bad = [
            lambda: BuildConfig(max_generated_words=0),
            lambda: BuildConfig(top_next_tokens="8"),  # type: ignore[arg-type]
            lambda: BuildConfig(phrase_max_dominant_extension_ratio=1.5),
            lambda: SuggestConfig(default_length_bias=2.0),
            lambda: SuggestConfig(beam_width=0),
            lambda: SuggestConfig(collapse_prefix_ladders="yes"),  # type: ignore[arg-type]
            lambda: SuggestConfig(unknown_context_strategy="loose"),  # type: ignore[arg-type]
            lambda: SuggestConfig(prior_weight=float("nan")),
        ]
        for make in bad:
            with self.subTest(make=make):
                with self.assertRaises((TypeError, ValueError)):
                    make()


class AtomicSaveTests(unittest.TestCase):
    def test_save_replaces_existing_index_and_leaves_no_temp_dirs(self) -> None:
        with patch.dict(sys.modules, {"marisa_trie": fake_marisa_trie_module()}):
            with tempfile.TemporaryDirectory() as tmpdir:
                target = Path(tmpdir) / "index"
                Autocomplete.create(["alpha beta gamma"]).save(target)
                Autocomplete.create(["delta epsilon zeta"]).save(target)
                self.assertEqual([p.name for p in Path(tmpdir).iterdir()], ["index"])
                loaded = Autocomplete.load(target)
                self.assertTrue(loaded.suggest("del"))
                self.assertEqual(loaded.suggest("alp"), [])

    def test_save_refuses_to_overwrite_unrelated_directory(self) -> None:
        with patch.dict(sys.modules, {"marisa_trie": fake_marisa_trie_module()}):
            with tempfile.TemporaryDirectory() as tmpdir:
                (Path(tmpdir) / "important.txt").write_text("keep me", encoding="utf-8")
                with self.assertRaises(FileExistsError):
                    Autocomplete.create(["alpha beta gamma"]).save(tmpdir)
                self.assertEqual((Path(tmpdir) / "important.txt").read_text(encoding="utf-8"), "keep me")

    def test_failed_save_keeps_previous_index(self) -> None:
        with patch.dict(sys.modules, {"marisa_trie": fake_marisa_trie_module()}):
            with tempfile.TemporaryDirectory() as tmpdir:
                target = Path(tmpdir) / "index"
                Autocomplete.create(["alpha beta gamma"]).save(target)
                with patch("query_autocomplete.builder.write_scorer_payload", side_effect=OSError("disk full")):
                    with self.assertRaisesRegex(OSError, "disk full"):
                        Autocomplete.create(["delta epsilon zeta"]).save(target)
                self.assertEqual([p.name for p in Path(tmpdir).iterdir()], ["index"])
                self.assertTrue(Autocomplete.load(target).suggest("alp"))

    def test_index_from_older_format_is_rejected_with_rebuild_hint(self) -> None:
        import json

        with patch.dict(sys.modules, {"marisa_trie": fake_marisa_trie_module()}):
            with tempfile.TemporaryDirectory() as tmpdir:
                target = Path(tmpdir) / "index"
                Autocomplete.create(["alpha beta gamma"]).save(target)
                manifest_path = target / "manifest.json"
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                manifest["format_version"] = 2
                manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "rebuild it"):
                    Autocomplete.load(target)


if __name__ == "__main__":
    unittest.main()
