from __future__ import annotations

import sys
import unittest
from unittest.mock import patch

from query_autocomplete import Autocomplete, Document
from query_autocomplete.config import NormalizationConfig
from query_autocomplete.preprocessing.preprocess import tokenize_text

from tests.test_support import fake_marisa_trie_module


class UnicodeTokenizationTests(unittest.TestCase):
    def test_tokens_keep_letters_from_any_script(self) -> None:
        config = NormalizationConfig()
        cases = {
            "Café crème brûlée": ["café", "crème", "brûlée"],
            "naïve résumé": ["naïve", "résumé"],
            "Москва, столица!": ["москва", "столица"],
            "Αθήνα πόλη": ["αθήνα", "πόλη"],
            "東京 タワー": ["東京", "タワー"],
            # Devanagari and Thai rely on combining marks inside words.
            "नमस्ते दुनिया": ["नमस्ते", "दुनिया"],
            "ภาษาไทย ง่าย": ["ภาษาไทย", "ง่าย"],
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(tokenize_text(text, config=config), expected)

    def test_in_word_punctuation_and_ascii_behaviour_is_unchanged(self) -> None:
        tokens = tokenize_text("e-mail node.js user@host don't snake_case 3.14 -- !!", config=NormalizationConfig())
        self.assertEqual(tokens, ["e-mail", "node.js", "user@host", "don't", "snake_case", "3.14"])

    def test_strip_accents_still_folds_accents(self) -> None:
        tokens = tokenize_text("Café crème", config=NormalizationConfig(strip_accents=True))
        self.assertEqual(tokens, ["cafe", "creme"])


class UnicodeSuggestTests(unittest.TestCase):
    def test_suggests_non_ascii_words(self) -> None:
        docs = [
            Document(text="crème brûlée recipe"),
            Document(text="crème brûlée with berries"),
            Document(text="Москва столица России"),
            Document(text="Москва большой город"),
        ]
        with patch.dict(sys.modules, {"marisa_trie": fake_marisa_trie_module()}):
            index = Autocomplete.create(docs)
            self.assertTrue(any(s.startswith("crème brûlée") for s in index.suggest("crème br", topk=5)))
            self.assertTrue(any(s.startswith("москва") for s in index.suggest("моск", topk=5)))
            # Typo tolerance works on non-ASCII prefixes too ("мсоква" -> "москва").
            self.assertTrue(any(s.startswith("москва") for s in index.suggest("мсоква", topk=5)))


if __name__ == "__main__":
    unittest.main()
