from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Protocol


class _RecordTrieLike(Protocol):
    def load(self, path: str) -> None: ...
    def save(self, path: str) -> None: ...
    def get(self, key: str, default: Any = ()) -> Any: ...
    def keys(self) -> Iterable[str]: ...


class PrefixIndex:
    """marisa-backed prefix -> postings block lookup."""

    def __init__(self) -> None:
        self._trie = self._new_trie({})
        # Character trie over all indexed prefixes: node -> sorted child characters.
        # Used to walk only prefixes that exist when doing fuzzy matching.
        self._children: dict[str, str] = {}

    @staticmethod
    def _module():
        try:
            import marisa_trie
        except ImportError as exc:
            raise RuntimeError(
                "marisa-trie is required for PrefixIndex. Install the package dependency first."
            ) from exc
        return marisa_trie

    @classmethod
    def _new_trie(cls, mapping: dict[str, int]) -> _RecordTrieLike:
        marisa_trie = cls._module()
        items = [(prefix, (int(block_id),)) for prefix, block_id in sorted(mapping.items())]
        return marisa_trie.RecordTrie("I", items)

    def build(self, mapping: dict[str, int]) -> None:
        self._trie = self._new_trie(mapping)
        self._refresh_children()

    def load(self, path: str | Path) -> None:
        trie = self._new_trie({})
        trie.load(str(path))
        self._trie = trie
        self._refresh_children()

    def save(self, path: str | Path) -> None:
        self._trie.save(str(path))

    def get_block_id(self, prefix: str) -> int | None:
        if not prefix:
            return None
        values = self._trie.get(prefix, ())
        if not values:
            return None
        return int(values[0][0])

    def lookup_prefix_blocks(
        self,
        prefix: str,
        *,
        fuzzy_prefix: bool | str = "auto",
        max_edit_distance: int = 2,
    ) -> list[tuple[int, int, str]]:
        exact = self.get_block_id(prefix)
        if exact is not None:
            return [(exact, 0, prefix)]
        distance = self._effective_edit_distance(
            prefix,
            fuzzy_prefix=fuzzy_prefix,
            max_edit_distance=max_edit_distance,
        )
        if distance <= 0:
            return []
        out: dict[int, tuple[int, str]] = {}
        for candidate, candidate_distance in self._fuzzy_matches(prefix, distance):
            block_id = self.get_block_id(candidate)
            if block_id is None:
                continue
            existing = out.get(block_id)
            if existing is None or (candidate_distance, candidate) < (existing[0], existing[1]):
                out[block_id] = (candidate_distance, candidate)
        return [
            (block_id, edit_distance, candidate)
            for block_id, (edit_distance, candidate) in sorted(
                out.items(),
                key=lambda item: (item[1][0], item[1][1], item[0]),
            )
        ]

    def to_dict(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for key in self._trie.keys():
            out[key] = int(self._trie.get(key)[0][0])
        return out

    def _refresh_children(self) -> None:
        children: dict[str, set[str]] = {}
        for key in self._trie.keys():
            for index in range(len(key)):
                children.setdefault(key[:index], set()).add(key[index])
        self._children = {node: "".join(sorted(chars)) for node, chars in children.items()}

    def _effective_edit_distance(
        self,
        prefix: str,
        *,
        fuzzy_prefix: bool | str,
        max_edit_distance: int,
    ) -> int:
        if not prefix or fuzzy_prefix is False or max_edit_distance <= 0:
            return 0
        if fuzzy_prefix == "auto" and len(prefix) < 3:
            return 0
        if fuzzy_prefix not in (True, "auto"):
            return 0
        capped = min(int(max_edit_distance), 2)
        if len(prefix) < 6:
            return min(capped, 1)
        return capped

    def _fuzzy_matches(self, text: str, max_distance: int) -> list[tuple[str, int]]:
        """Return indexed prefixes within ``max_distance`` edits of ``text``.

        Walks the prefix trie depth-first while maintaining a row of the optimal string
        alignment (Damerau-Levenshtein with adjacent transpositions) distance table, and
        prunes any branch whose best achievable distance already exceeds the budget. Only
        prefixes that actually exist in the index are visited, so the cost scales with the
        size of the matching neighbourhood rather than with ``len(text) * alphabet**distance``.
        """
        length = len(text)
        first_row = list(range(length + 1))
        matches: list[tuple[str, int]] = []
        children = self._children
        # Stack entries: (node, current row, previous row, last character of node).
        stack: list[tuple[str, list[int], list[int] | None, str]] = [("", first_row, None, "")]
        while stack:
            node, row, prev_row, last_char = stack.pop()
            for char in children.get(node, ""):
                new_row = [row[0] + 1]
                for column in range(1, length + 1):
                    cost = 0 if text[column - 1] == char else 1
                    value = min(new_row[column - 1] + 1, row[column] + 1, row[column - 1] + cost)
                    if (
                        prev_row is not None
                        and column > 1
                        and text[column - 1] == last_char
                        and text[column - 2] == char
                    ):
                        value = min(value, prev_row[column - 2] + 1)
                    new_row.append(value)
                if min(new_row) > max_distance:
                    continue
                child = node + char
                final = new_row[length]
                if 0 < final <= max_distance:
                    matches.append((child, final))
                stack.append((child, new_row, row, char))
        return matches
