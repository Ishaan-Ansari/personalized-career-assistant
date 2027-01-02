"""Loads career documents (PDF, DOCX, plain text, Markdown) from disk."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from docx import Document as DocxDocument
from docx.table import Table
from docx.text.paragraph import Paragraph
from pypdf import PdfReader

from logger import log_event, pipeline_logger

__all__ = ["SUPPORTED_EXTENSIONS", "Document", "DocumentLoadError", "DocumentLoader"]

logger = pipeline_logger.getChild("loader")

_BLANK_LINE_RUNS = re.compile(r"\n{3,}")


class DocumentLoadError(RuntimeError):
    """A document could not be read."""


@dataclass(frozen=True)
class Document:
    """The extracted text of one file together with its metadata."""

    text: str
    metadata: dict[str, Any]


def _read_pdf(path: Path) -> tuple[str, dict[str, Any]]:
    reader = PdfReader(str(path))
    if reader.is_encrypted and not reader.decrypt(""):
        raise DocumentLoadError("the PDF is password protected")
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(pages), {"page_count": len(pages)}


def _read_docx(path: Path) -> tuple[str, dict[str, Any]]:
    lines: list[str] = []
    for block in DocxDocument(str(path)).iter_inner_content():
        if isinstance(block, Paragraph):
            lines.append(block.text)
        elif isinstance(block, Table):
            lines.extend(_table_rows(block))
    return "\n".join(lines), {}


def _table_rows(table: Table) -> list[str]:
    rows = []
    for row in table.rows:
        cells: list[str] = []
        for cell in row.cells:
            text = " ".join(cell.text.split())
            # A merged cell is reported once per grid column it spans.
            if text and (not cells or cells[-1] != text):
                cells.append(text)
        if cells:
            rows.append(" | ".join(cells))
    return rows


def _read_text(path: Path) -> tuple[str, dict[str, Any]]:
    data = path.read_bytes()
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return data.decode(encoding), {}
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace"), {}


_READERS = {
    ".pdf": _read_pdf,
    ".docx": _read_docx,
    ".txt": _read_text,
    ".md": _read_text,
}
SUPPORTED_EXTENSIONS = tuple(_READERS)


def _normalize(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x0c", "\n\n").replace("\x00", "")
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    return _BLANK_LINE_RUNS.sub("\n\n", text).strip()


class DocumentLoader:
    """Reads career documents from a file or a directory tree.

    Supports ``.pdf``, ``.docx``, ``.txt`` and ``.md``; each file becomes one ``Document``.
    Scanned PDFs have no text layer and yield nothing, because OCR is not supported.
    """

    def load_documents(
        self,
        path: str | Path,
        default_metadata: dict[str, Any] | None = None,
    ) -> list[Document]:
        """Loads every supported file at ``path``.

        Each document's metadata is ``default_metadata`` plus ``source`` (file name),
        ``source_path`` (absolute path), ``file_type`` and, for PDFs, ``page_count``. Those
        keys take precedence over same-named entries in ``default_metadata``.

        When ``path`` is a directory it is searched recursively, and files that are
        unsupported, unreadable or empty are skipped with a log entry. When ``path`` is a
        single file, problems with it are raised instead.

        Raises:
            FileNotFoundError: If ``path`` does not exist.
            DocumentLoadError: If ``path`` is a single file that is unsupported or unreadable.
        """
        root = Path(path)
        if not root.exists():
            raise FileNotFoundError(f"Path does not exist: {root}")
        defaults = dict(default_metadata or {})
        single_file = root.is_file()
        files = [root] if single_file else sorted(p for p in root.rglob("*") if p.is_file())

        documents: list[Document] = []
        unsupported: set[str] = set()
        skipped = 0
        for file in files:
            if not single_file and file.name.startswith(("~$", ".")):
                continue
            extension = file.suffix.lower()
            reader = _READERS.get(extension)
            if reader is None:
                if single_file:
                    raise DocumentLoadError(
                        f"Unsupported file type '{file.suffix}'. "
                        f"Supported types: {', '.join(SUPPORTED_EXTENSIONS)}."
                    )
                unsupported.add(extension or "(none)")
                continue

            try:
                raw_text, extra = reader(file)
            except Exception as exc:
                if single_file:
                    raise DocumentLoadError(f"Could not read {file.name}: {exc}") from exc
                skipped += 1
                log_event(
                    logger,
                    logging.WARNING,
                    "loader.file_failed",
                    file=file.name,
                    error=str(exc) or type(exc).__name__,
                )
                continue

            text = _normalize(raw_text)
            if not text:
                skipped += 1
                log_event(
                    logger,
                    logging.WARNING,
                    "loader.file_empty",
                    file=file.name,
                    hint="no extractable text; scanned documents need OCR, which is not supported",
                )
                continue

            metadata = {
                **defaults,
                **extra,
                "source": file.name,
                "source_path": str(file.resolve()),
                "file_type": extension.lstrip("."),
            }
            documents.append(Document(text=text, metadata=metadata))

        log_event(
            logger,
            logging.INFO,
            "loader.done",
            path=root,
            documents=len(documents),
            skipped=skipped,
            unsupported=",".join(sorted(unsupported)) or None,
        )
        return documents
