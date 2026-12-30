import pymupdf
import pytest

from app.ingestion.chunking import build_chunks, chunk_text
from app.ingestion.pdf_loader import load_pdf
from app.ingestion.text_cleaner import clean_text


def test_cleaner_joins_broken_sentence():
    assert clean_text("to stop further\nencryption.") == "to stop further encryption."


def test_cleaner_keeps_heading_on_its_own_line():
    assert clean_text("All done.\n6. Summary") == "All done.\n6. Summary"


def test_chunks_respect_size():
    chunks = chunk_text("word " * 500, size=100, overlap=20)
    assert len(chunks) > 1
    assert all(len(c) <= 100 for c in chunks)


def test_neighbouring_chunks_overlap():
    text = " ".join(f"w{i}" for i in range(200))
    first, second = chunk_text(text, size=100, overlap=30)[:2]
    assert second.split()[0] in first.split()


def test_empty_text_gives_no_chunks():
    assert chunk_text("") == []


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        chunk_text("hello", size=10, overlap=10)


def test_page_numbers_survive_from_pdf_to_chunks(tmp_path):
    path = tmp_path / "two_pages.pdf"
    doc = pymupdf.open()
    for text in ("First page text", "Second page text"):
        doc.new_page().insert_text((72, 72), text)
    doc.save(path)
    doc.close()

    chunks = build_chunks(load_pdf(path))

    assert [c["page"] for c in chunks] == [1, 2]
    assert chunks[1]["document"] == "two_pages.pdf"