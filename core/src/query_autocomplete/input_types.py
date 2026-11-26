from __future__ import annotations

from pathlib import Path
from typing import Iterable, TypeAlias

from query_autocomplete.models import Document


DocumentLike: TypeAlias = Document | str | Path

_TEXT_SUFFIXES = {".txt", ".text", ".md", ".markdown", ".rst", ".csv", ".tsv", ".log", ".json", ".jsonl"}


def coerce_documents(documents: Iterable[DocumentLike]) -> list[Document]:
    """Turn strings, ``Document`` objects and plain-text file paths into documents.

    ``documents`` can be any iterable, including a generator, so a large corpus can be
    streamed in without building an intermediate list of strings first. A single string
    is rejected rather than silently treated as a list of one-character documents.
    """
    if isinstance(documents, (str, bytes, Document, Path)):
        raise TypeError(
            "Expected an iterable of documents (for example a list of strings), got a single "
            f"{type(documents).__name__}. Wrap it in a list: [text]."
        )
    coerced: list[Document] = []
    for item in documents:
        if isinstance(item, Document):
            if not isinstance(item.text, str):
                raise TypeError(f"Document.text must be a str, got {type(item.text).__name__}.")
            coerced.append(item)
        elif isinstance(item, str):
            coerced.append(Document(text=item))
        elif isinstance(item, Path):
            coerced.append(Document(text=_read_text_file(item), doc_id=item.name))
        else:
            raise TypeError(f"Expected Document, str, or Path, got {type(item).__name__}.")
    return coerced


def _read_text_file(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix not in _TEXT_SUFFIXES:
        raise ValueError(
            f"Cannot read {path.name!r}: only plain-text files are read directly "
            f"({', '.join(sorted(_TEXT_SUFFIXES))}). Extract the text yourself and pass it as a "
            "string, e.g. with pypdf for PDFs or python-docx for Word files."
        )
    return path.read_text(encoding="utf-8-sig", errors="replace")
