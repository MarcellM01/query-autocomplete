from __future__ import annotations

import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from query_autocomplete.indexing.prefix_index import PrefixIndex

from tests.test_support import fake_marisa_trie_module


def _osa_distance(left: str, right: str) -> int:
    """Edit distance with insertions, deletions, substitutions and adjacent swaps."""
    table = [[0] * (len(right) + 1) for _ in range(len(left) + 1)]
    for i in range(len(left) + 1):
        table[i][0] = i
    for j in range(len(right) + 1):
        table[0][j] = j
    for i in range(1, len(left) + 1):
        for j in range(1, len(right) + 1):
            cost = 0 if left[i - 1] == right[j - 1] else 1
            table[i][j] = min(table[i - 1][j] + 1, table[i][j - 1] + 1, table[i - 1][j - 1] + cost)
            if i > 1 and j > 1 and left[i - 1] == right[j - 2] and left[i - 2] == right[j - 1]:
                table[i][j] = min(table[i][j], table[i - 2][j - 2] + 1)
    return table[-1][-1]


class PrefixIndexTests(unittest.TestCase):
    def test_get_block_id_returns_expected_match(self) -> None:
        with patch.dict(sys.modules, {"marisa_trie": fake_marisa_trie_module()}):
            index = PrefixIndex()
            index.build({"inf": 3, "infl": 8, "gro": 2})
            self.assertEqual(index.get_block_id("inf"), 3)

    def test_get_block_id_returns_none_for_missing_prefix(self) -> None:
        with patch.dict(sys.modules, {"marisa_trie": fake_marisa_trie_module()}):
            index = PrefixIndex()
            index.build({"inf": 3})
            self.assertIsNone(index.get_block_id("zzz"))

    def test_fuzzy_lookup_matches_deletion(self) -> None:
        with patch.dict(sys.modules, {"marisa_trie": fake_marisa_trie_module()}):
            index = PrefixIndex()
            index.build({"build": 7})
            self.assertEqual(index.lookup_prefix_blocks("buid", fuzzy_prefix=True, max_edit_distance=1), [(7, 1, "build")])

    def test_fuzzy_lookup_matches_insertion(self) -> None:
        with patch.dict(sys.modules, {"marisa_trie": fake_marisa_trie_module()}):
            index = PrefixIndex()
            index.build({"build": 7})
            self.assertEqual(index.lookup_prefix_blocks("buiild", fuzzy_prefix=True, max_edit_distance=1), [(7, 1, "build")])

    def test_fuzzy_lookup_matches_substitution(self) -> None:
        with patch.dict(sys.modules, {"marisa_trie": fake_marisa_trie_module()}):
            index = PrefixIndex()
            index.build({"build": 7})
            self.assertEqual(index.lookup_prefix_blocks("builx", fuzzy_prefix=True, max_edit_distance=1), [(7, 1, "build")])

    def test_fuzzy_lookup_matches_transposition(self) -> None:
        with patch.dict(sys.modules, {"marisa_trie": fake_marisa_trie_module()}):
            index = PrefixIndex()
            index.build({"build": 7})
            self.assertEqual(index.lookup_prefix_blocks("biuld", fuzzy_prefix=True, max_edit_distance=1), [(7, 1, "build")])

    def test_auto_fuzzy_ignores_very_short_prefixes(self) -> None:
        with patch.dict(sys.modules, {"marisa_trie": fake_marisa_trie_module()}):
            index = PrefixIndex()
            index.build({"by": 7})
            self.assertEqual(index.lookup_prefix_blocks("bx", fuzzy_prefix="auto", max_edit_distance=1), [])

    def test_fuzzy_lookup_finds_distance_two_matches_ranked_by_distance(self) -> None:
        with patch.dict(sys.modules, {"marisa_trie": fake_marisa_trie_module()}):
            index = PrefixIndex()
            index.build({"building": 1, "buildings": 2, "bundling": 3})
            self.assertEqual(
                index.lookup_prefix_blocks("biuldign", fuzzy_prefix=True, max_edit_distance=2),
                [(1, 2, "building")],
            )
            self.assertEqual(
                index.lookup_prefix_blocks("buidling", fuzzy_prefix=True, max_edit_distance=2),
                [(1, 1, "building"), (3, 1, "bundling"), (2, 2, "buildings")],
            )

    def test_fuzzy_lookup_matches_brute_force_edit_distance(self) -> None:
        rng = random.Random(7)
        alphabet = "abcd"
        with patch.dict(sys.modules, {"marisa_trie": fake_marisa_trie_module()}):
            for _ in range(40):
                words = {"".join(rng.choices(alphabet, k=rng.randint(1, 8))) for _ in range(rng.randint(1, 30))}
                mapping: dict[str, int] = {}
                for word in sorted(words):
                    for width in range(1, len(word) + 1):
                        mapping.setdefault(word[:width], len(mapping))
                index = PrefixIndex()
                index.build(mapping)
                for _ in range(20):
                    query = "".join(rng.choices(alphabet + "x", k=rng.randint(3, 9)))
                    if query in mapping:
                        continue
                    budget = 1 if len(query) < 6 else 2
                    best: dict[int, tuple[int, str]] = {}
                    for key, block_id in mapping.items():
                        distance = _osa_distance(query, key)
                        if 0 < distance <= budget and (block_id not in best or (distance, key) < best[block_id]):
                            best[block_id] = (distance, key)
                    expected = [
                        (block_id, distance, key)
                        for block_id, (distance, key) in sorted(best.items(), key=lambda item: (item[1], item[0]))
                    ]
                    self.assertEqual(
                        index.lookup_prefix_blocks(query, fuzzy_prefix=True, max_edit_distance=2),
                        expected,
                        msg=query,
                    )

    def test_save_and_load_preserve_mapping(self) -> None:
        with patch.dict(sys.modules, {"marisa_trie": fake_marisa_trie_module()}):
            index = PrefixIndex()
            index.build({"inf": 3, "infr": 9})
            with tempfile.TemporaryDirectory() as tmpdir:
                path = Path(tmpdir) / "prefix.marisa"
                index.save(path)
                restored = PrefixIndex()
                restored.load(path)
            self.assertEqual(restored.to_dict(), {"inf": 3, "infr": 9})


if __name__ == "__main__":
    unittest.main()
