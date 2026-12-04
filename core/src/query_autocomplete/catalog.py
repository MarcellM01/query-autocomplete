"""Named collections of saved indexes, with aliases that can be switched atomically.

A :class:`Collections` catalog is a directory::

    root/
      collections/<name>/   one saved index per collection (see Autocomplete.save)
      aliases/<alias>       a tiny JSON file naming the collection the alias points at

The usual workflow is blue/green: build a new version under a new name, point an alias
at it, and keep serving through the alias::

    catalog = Collections("./search")
    catalog.create("docs-2026-11", documents)
    catalog.set_alias("docs", "docs-2026-11")
    catalog.suggest("docs", "how to b")

    catalog.create("docs-2026-12", new_documents)
    catalog.set_alias("docs", "docs-2026-12")   # loads + warms the new index, then flips

Queries never wait for a swap: the alias keeps answering from the old index until the
new one is loaded. Each alias is its own file replaced with an atomic rename, so other
processes reading the same directory see the switch within ``refresh_interval`` seconds.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from query_autocomplete.binary_format import MANIFEST_FILENAME
from query_autocomplete.config import BuildConfig, QualityProfile, SuggestConfig
from query_autocomplete.engine import Autocomplete
from query_autocomplete.input_types import DocumentLike
from query_autocomplete.models import SuggestionDiagnostic
from query_autocomplete.reranking.base import BaseReranker

_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_COLLECTIONS_DIR = "collections"
_ALIASES_DIR = "aliases"


def _validate_name(name: str, *, kind: str) -> str:
    if not isinstance(name, str) or not _NAME_RE.match(name):
        raise ValueError(
            f"Invalid {kind} name {name!r}: use 1-128 letters, digits, '.', '_' or '-', "
            "starting with a letter or digit."
        )
    return name


def _stamp(path: Path) -> tuple[int, int] | None:
    """Identity of a saved index on disk; changes whenever the index is rewritten."""
    try:
        stat = (path / MANIFEST_FILENAME).stat()
    except OSError:
        return None
    return (stat.st_mtime_ns, stat.st_ino)


@dataclass(frozen=True)
class _Loaded:
    engine: Autocomplete
    stamp: tuple[int, int] | None


class Collections:
    """A directory of named, saved indexes plus aliases that point at them.

    ``refresh_interval`` is how often (in seconds) the catalog re-reads aliases and checks
    loaded indexes for changes made by other processes; ``0`` checks on every query and
    ``None`` never does. ``max_loaded`` bounds how many indexes that no alias points at
    stay in memory; aliased indexes are always kept loaded.
    """

    def __init__(
        self,
        root: str | Path,
        *,
        refresh_interval: float | None = 1.0,
        max_loaded: int = 4,
    ) -> None:
        self._root = Path(root).expanduser().resolve()
        self._collections_dir = self._root / _COLLECTIONS_DIR
        self._aliases_dir = self._root / _ALIASES_DIR
        self._collections_dir.mkdir(parents=True, exist_ok=True)
        self._aliases_dir.mkdir(parents=True, exist_ok=True)
        if refresh_interval is not None and refresh_interval < 0:
            raise ValueError("refresh_interval must be >= 0 or None.")
        if int(max_loaded) < 0:
            raise ValueError("max_loaded must be >= 0.")
        self._refresh_interval = refresh_interval
        self._max_loaded = int(max_loaded)
        self._lock = threading.RLock()
        self._load_locks: dict[str, threading.Lock] = {}
        self._loaded: OrderedDict[str, _Loaded] = OrderedDict()
        # The alias table that queries use. Replaced as a whole, never mutated in place.
        self._aliases: dict[str, str] = self._read_aliases()
        self._last_refresh = time.monotonic()
        self._refreshing = False
        self._last_error: BaseException | None = None

    # ------------------------------------------------------------------ catalog

    @property
    def root(self) -> Path:
        return self._root

    @property
    def last_error(self) -> BaseException | None:
        """The most recent failure of a background reload, if any (queries kept the old index)."""
        return self._last_error

    def names(self) -> list[str]:
        """Names of all saved collections, sorted."""
        return sorted(
            entry.name
            for entry in self._collections_dir.iterdir()
            if entry.is_dir() and _NAME_RE.match(entry.name) and (entry / MANIFEST_FILENAME).exists()
        )

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and (name in self.aliases() or self._has_collection(name))

    def path(self, name: str) -> Path:
        """Directory holding collection ``name`` (resolving an alias first)."""
        return self._collection_path(self.resolve(name))

    def create(
        self,
        name: str,
        documents: Iterable[DocumentLike],
        *,
        overwrite: bool = False,
        build_config: BuildConfig | None = None,
        suggest_config: SuggestConfig | None = None,
        quality_profile: QualityProfile = "balanced",
    ) -> Autocomplete:
        """Build an index from ``documents``, save it as collection ``name`` and return it."""
        self._check_new_collection_name(name, overwrite=overwrite)
        engine = Autocomplete.create(
            documents,
            build_config=build_config,
            suggest_config=suggest_config,
            quality_profile=quality_profile,
        )
        self.save(name, engine, overwrite=overwrite)
        return engine

    def save(self, name: str, engine: Autocomplete, *, overwrite: bool = False) -> Path:
        """Save ``engine`` as collection ``name``; it is served as that collection from now on.

        Saving over an existing collection needs ``overwrite=True``. Prefer a new name per
        version and switching an alias: other processes then never read a half-replaced
        directory and an old version stays around to roll back to.
        """
        self._check_new_collection_name(name, overwrite=overwrite)
        with self._load_lock(name):
            path = engine.save(self._collection_path(name))
            with self._lock:
                self._loaded[name] = _Loaded(engine, _stamp(path))
                self._loaded.move_to_end(name)
                self._evict_locked()
        return path

    def delete(self, name: str) -> None:
        """Delete collection ``name``. Fails while an alias points at it."""
        _validate_name(name, kind="collection")
        with self._lock:
            self._refresh_aliases_locked()
            pointing = sorted(alias for alias, target in self._aliases.items() if target == name)
            if pointing:
                raise ValueError(f"Collection {name!r} is still used by alias(es) {', '.join(pointing)}.")
            path = self._collection_path(name)
            if not (path / MANIFEST_FILENAME).exists():
                raise KeyError(f"No collection named {name!r}.")
            self._loaded.pop(name, None)
            # Rename first so the name disappears atomically, then remove the files.
            trash = Path(tempfile.mkdtemp(prefix=f".{name}.deleted-", dir=self._collections_dir))
            trash.rmdir()
            os.replace(path, trash)
        shutil.rmtree(trash, ignore_errors=True)

    # ------------------------------------------------------------------ aliases

    def aliases(self) -> dict[str, str]:
        """Current ``alias -> collection`` mapping as stored on disk."""
        return self._read_aliases()

    def set_alias(self, alias: str, collection: str, *, warm: bool = True) -> None:
        """Point ``alias`` at ``collection``, atomically.

        The collection is loaded (and warmed) before the switch, so the first query after
        it is as fast as any other. Queries running meanwhile keep using the old target.
        """
        _validate_name(alias, kind="alias")
        _validate_name(collection, kind="collection")
        if self._has_collection(alias):
            raise ValueError(f"{alias!r} is already a collection name; aliases and collections must differ.")
        if not self._has_collection(collection):
            raise KeyError(f"No collection named {collection!r}.")
        entry = self._entry(collection)
        if warm:
            entry.engine.warm()
        payload = json.dumps({"collection": collection, "updated_at": time.time()}).encode("utf-8")
        with self._lock:
            self._write_alias_file(alias, payload)
            self._aliases = {**self._aliases, alias: collection}
            # The target may have been evicted while it was still unpinned.
            self._loaded.setdefault(collection, entry)
            self._evict_locked()

    def remove_alias(self, alias: str) -> None:
        """Remove ``alias``; the collection it pointed at is kept."""
        _validate_name(alias, kind="alias")
        with self._lock:
            try:
                (self._aliases_dir / alias).unlink()
            except FileNotFoundError:
                raise KeyError(f"No alias named {alias!r}.") from None
            aliases = dict(self._aliases)
            aliases.pop(alias, None)
            self._aliases = aliases
            self._evict_locked()

    def resolve(self, name: str) -> str:
        """The collection that ``name`` refers to: an alias's target, or ``name`` itself."""
        self._maybe_refresh()
        target = self._aliases.get(name)
        if target is not None:
            return target
        if self._has_collection(name):
            return name
        raise KeyError(f"No collection or alias named {name!r}.")

    # ------------------------------------------------------------------ serving

    def get(self, name: str) -> Autocomplete:
        """The loaded index for collection or alias ``name``.

        The returned object is a normal :class:`Autocomplete`: documents added to it are
        served immediately; call :meth:`save` to persist them.
        """
        return self._engine(self.resolve(name))

    def suggest(
        self,
        name: str,
        text: str,
        *,
        topk: int | None = None,
        max_words: int | None = None,
        suggest_config: SuggestConfig | None = None,
        reranker: BaseReranker | None = None,
    ) -> list[str]:
        """Suggestions for ``text`` from collection or alias ``name``."""
        return self.get(name).suggest(
            text, topk=topk, max_words=max_words, suggest_config=suggest_config, reranker=reranker
        )

    def inspect(
        self,
        name: str,
        text: str,
        *,
        topk: int | None = None,
        max_words: int | None = None,
        suggest_config: SuggestConfig | None = None,
        reranker: BaseReranker | None = None,
    ) -> list[SuggestionDiagnostic]:
        """Like :meth:`suggest`, with scores and the reasoning behind each suggestion."""
        return self.get(name).inspect(
            text, topk=topk, max_words=max_words, suggest_config=suggest_config, reranker=reranker
        )

    def refresh(self) -> None:
        """Pick up alias switches and rewritten collections from other processes now.

        Unlike the automatic refresh this waits until any newly needed index is loaded.
        """
        with self._lock:
            self._last_refresh = time.monotonic()
        self._apply_refresh(background=False)

    def unload(self, name: str) -> None:
        """Drop collection ``name`` from memory; it is reloaded on its next query."""
        with self._lock:
            self._loaded.pop(name, None)

    @property
    def loaded(self) -> list[str]:
        """Collections currently held in memory."""
        with self._lock:
            return list(self._loaded)

    # ------------------------------------------------------------------ internals

    def _collection_path(self, name: str) -> Path:
        return self._collections_dir / _validate_name(name, kind="collection")

    def _has_collection(self, name: str) -> bool:
        return bool(_NAME_RE.match(name)) and (self._collections_dir / name / MANIFEST_FILENAME).exists()

    def _check_new_collection_name(self, name: str, *, overwrite: bool) -> None:
        _validate_name(name, kind="collection")
        if name in self._read_aliases():
            raise ValueError(f"{name!r} is already an alias; aliases and collections must differ.")
        if not overwrite and self._has_collection(name):
            raise FileExistsError(f"Collection {name!r} already exists; pass overwrite=True to replace it.")

    def _load_lock(self, name: str) -> threading.Lock:
        with self._lock:
            lock = self._load_locks.get(name)
            if lock is None:
                lock = self._load_locks[name] = threading.Lock()
            return lock

    def _engine(self, name: str) -> Autocomplete:
        return self._entry(name).engine

    def _entry(self, name: str) -> _Loaded:
        loaded = self._loaded.get(name)
        if loaded is not None:
            with self._lock:
                if name in self._loaded:
                    self._loaded.move_to_end(name)
            return loaded
        return self._load(name)

    def _load(self, name: str, *, force: bool = False) -> _Loaded:
        with self._load_lock(name):
            loaded = self._loaded.get(name)
            path = self._collection_path(name)
            if loaded is not None and not (force and loaded.stamp != _stamp(path)):
                return loaded
            # Stamp first: if the files change during the load, the next refresh reloads.
            stamp = _stamp(path)
            entry = _Loaded(self._load_from_disk(path), stamp)
            with self._lock:
                self._loaded[name] = entry
                self._loaded.move_to_end(name)
                self._evict_locked()
            return entry

    @staticmethod
    def _load_from_disk(path: Path) -> Autocomplete:
        # A collection being overwritten is briefly absent between two renames.
        for attempt in range(5):
            try:
                return Autocomplete.load(path)
            except FileNotFoundError:
                if attempt == 4:
                    raise
                time.sleep(0.02 * (attempt + 1))
        raise AssertionError("unreachable")

    def _evict_locked(self) -> None:
        pinned = set(self._aliases.values())
        unpinned = [name for name in self._loaded if name not in pinned]
        for name in unpinned[: max(0, len(unpinned) - self._max_loaded)]:
            del self._loaded[name]

    # -- aliases on disk

    def _read_aliases(self) -> dict[str, str]:
        aliases: dict[str, str] = {}
        try:
            entries = list(self._aliases_dir.iterdir())
        except FileNotFoundError:
            return aliases
        for entry in entries:
            if not _NAME_RE.match(entry.name):
                continue
            try:
                target = json.loads(entry.read_bytes())["collection"]
            except (OSError, ValueError, KeyError, TypeError):
                continue
            if isinstance(target, str) and _NAME_RE.match(target):
                aliases[entry.name] = target
        return aliases

    def _write_alias_file(self, alias: str, payload: bytes) -> None:
        fd, tmp = tempfile.mkstemp(prefix=f".{alias}.tmp-", dir=self._aliases_dir)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, self._aliases_dir / alias)
        except BaseException:
            try:
                os.unlink(tmp)
            except FileNotFoundError:
                pass
            raise

    def _refresh_aliases_locked(self) -> None:
        on_disk = self._read_aliases()
        # Aliases whose new target is not loaded yet keep serving the old one until a
        # refresh has loaded it; everything else switches right away.
        current = dict(self._aliases)
        for alias in list(current):
            if alias not in on_disk:
                del current[alias]
        for alias, target in on_disk.items():
            if alias not in current or target in self._loaded:
                current[alias] = target
        self._aliases = current

    # -- refresh

    def _maybe_refresh(self) -> None:
        interval = self._refresh_interval
        if interval is None:
            return
        now = time.monotonic()
        if now - self._last_refresh < interval:
            return
        with self._lock:
            if self._refreshing or now - self._last_refresh < interval:
                return
            self._last_refresh = now
            self._refreshing = True
        try:
            self._apply_refresh(background=True)
        finally:
            with self._lock:
                self._refreshing = False

    def _apply_refresh(self, *, background: bool) -> None:
        on_disk = self._read_aliases()
        with self._lock:
            self._refresh_aliases_locked()
            pending_targets = {target for alias, target in on_disk.items() if self._aliases.get(alias) != target}
            stale = [
                name
                for name, loaded in self._loaded.items()
                if loaded.stamp != _stamp(self._collection_path(name))
            ]
        work = sorted(pending_targets | set(stale))
        if not work:
            return
        if background:
            threading.Thread(target=self._reload, args=(work,), name="query-autocomplete-collections", daemon=True).start()
        else:
            self._reload(work, raise_errors=True)

    def _reload(self, names: list[str], *, raise_errors: bool = False) -> None:
        ready: dict[str, _Loaded] = {}
        try:
            for name in names:
                try:
                    if not self._has_collection(name):
                        continue
                    entry = self._load(name, force=True)
                    entry.engine.warm()
                    ready[name] = entry
                except BaseException as exc:  # keep serving the previous index
                    self._last_error = exc
                    if raise_errors:
                        raise
        finally:
            with self._lock:
                # Re-add anything evicted while it was not yet pinned by an alias.
                for name, entry in ready.items():
                    self._loaded.setdefault(name, entry)
                self._refresh_aliases_locked()
                self._evict_locked()


__all__ = ["Collections"]
