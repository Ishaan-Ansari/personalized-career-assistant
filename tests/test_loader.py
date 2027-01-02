import logging

import pytest
from docx import Document as DocxDocument
from pypdf import PdfWriter

from src.ingestion.loader import SUPPORTED_EXTENSIONS, DocumentLoader, DocumentLoadError


def make_pdf(text):
    """Builds a one-page PDF containing a single line of text."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
            b"/Resources << /Font << /F1 5 0 R >> >> >>"
        ),
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    pdf = b"%PDF-1.4\n"
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    xref_at = len(pdf)
    pdf += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    for offset in offsets:
        pdf += b"%010d 00000 n \n" % offset
    pdf += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objects) + 1,
        xref_at,
    )
    return pdf


def test_pdf_text_and_page_count_are_extracted(tmp_path):
    (tmp_path / "resume.pdf").write_bytes(make_pdf("Senior Data Engineer (Python)"))

    (document,) = DocumentLoader().load_documents(tmp_path / "resume.pdf")

    assert "Senior Data Engineer (Python)" in document.text
    assert document.metadata["page_count"] == 1
    assert document.metadata["file_type"] == "pdf"


def test_docx_keeps_document_order_and_flattens_tables(tmp_path):
    word = DocxDocument()
    word.add_paragraph("Jane Doe")
    table = word.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Python"
    table.cell(0, 1).text = "Expert"
    table.cell(1, 0).merge(table.cell(1, 1)).text = "Open source"
    word.add_paragraph("Education")
    word.save(str(tmp_path / "resume.docx"))

    (document,) = DocumentLoader().load_documents(tmp_path / "resume.docx")

    assert document.text == "Jane Doe\nPython | Expert\nOpen source\nEducation"


def test_text_files_fall_back_from_utf8_to_windows_encoding(tmp_path):
    (tmp_path / "a.txt").write_bytes("naïve résumé".encode("utf-8-sig"))
    (tmp_path / "b.md").write_bytes("café – résumé".encode("cp1252"))

    documents = DocumentLoader().load_documents(tmp_path)

    assert [document.text for document in documents] == ["naïve résumé", "café – résumé"]


def test_metadata_combines_defaults_with_loader_fields_that_win_conflicts(tmp_path):
    (tmp_path / "notes.md").write_text("Some notes", encoding="utf-8")

    (document,) = DocumentLoader().load_documents(
        tmp_path / "notes.md", default_metadata={"doc_type": "notes", "source": "spoofed"}
    )

    assert document.metadata == {
        "doc_type": "notes",
        "source": "notes.md",
        "source_path": str((tmp_path / "notes.md").resolve()),
        "file_type": "md",
    }


def test_directories_are_searched_recursively_and_unusable_files_are_skipped(tmp_path, caplog):
    caplog.set_level(logging.DEBUG, logger="pipeline")
    (tmp_path / "nested").mkdir()
    (tmp_path / "nested" / "deep.txt").write_text("deep text", encoding="utf-8")
    (tmp_path / "top.txt").write_text("top text", encoding="utf-8")
    (tmp_path / "photo.jpg").write_bytes(b"\xff\xd8")
    (tmp_path / "~$lock.docx").write_bytes(b"lock")
    (tmp_path / ".hidden.txt").write_text("hidden", encoding="utf-8")
    (tmp_path / "broken.pdf").write_bytes(b"this is not a pdf")
    (tmp_path / "empty.txt").write_text("  \n ", encoding="utf-8")
    blank = PdfWriter()
    blank.add_blank_page(width=612, height=792)
    with open(tmp_path / "scanned.pdf", "wb") as handle:
        blank.write(handle)

    documents = DocumentLoader().load_documents(tmp_path)

    assert sorted(document.metadata["source"] for document in documents) == ["deep.txt", "top.txt"]
    assert "event=loader.file_failed file=broken.pdf" in caplog.text
    assert "event=loader.file_empty file=empty.txt" in caplog.text
    assert "event=loader.file_empty file=scanned.pdf" in caplog.text
    assert "unsupported=.jpg" in caplog.text
    assert "hidden" not in caplog.text and "lock" not in caplog.text


def test_problems_with_an_explicit_file_are_raised(tmp_path):
    (tmp_path / "broken.pdf").write_bytes(b"this is not a pdf")
    (tmp_path / "image.jpg").write_bytes(b"\xff\xd8")
    loader = DocumentLoader()

    with pytest.raises(DocumentLoadError, match="broken.pdf"):
        loader.load_documents(tmp_path / "broken.pdf")
    with pytest.raises(DocumentLoadError, match="Unsupported file type"):
        loader.load_documents(tmp_path / "image.jpg")
    with pytest.raises(FileNotFoundError):
        loader.load_documents(tmp_path / "missing.pdf")


def test_supported_extensions_cover_resume_formats():
    assert set(SUPPORTED_EXTENSIONS) == {".pdf", ".docx", ".txt", ".md"}
