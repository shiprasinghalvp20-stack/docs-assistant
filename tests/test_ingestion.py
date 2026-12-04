import shutil
from pathlib import Path

import pytest

from app.services.ingestion import file_sha256, ingest_pdf
from app.services.pdf_loader import PDFLoadError

SAMPLE_PDF = Path(__file__).resolve().parent.parent / "samples" / "company_handbook.pdf"


def test_sample_handbook_is_indexed(store):
    result = ingest_pdf(SAMPLE_PDF, store, chunk_size=200, chunk_overlap=40)

    assert result.status == "indexed"
    assert result.pages_with_text == 3
    assert result.chunks == 6
    assert store.count() == 6
    assert store.list_sources() == ["company_handbook.pdf"]
    assert {d.metadata["page"] for d in store.get_chunks("company_handbook.pdf")} == {1, 2, 4}


def test_reingesting_unchanged_file_is_skipped(store, fake_embeddings):
    ingest_pdf(SAMPLE_PDF, store, 200, 40)
    embedded_before = fake_embeddings.texts_embedded

    result = ingest_pdf(SAMPLE_PDF, store, 200, 40)

    assert result.status == "unchanged"
    assert result.chunks == 6
    assert store.count() == 6                                   # no duplicates
    assert fake_embeddings.texts_embedded == embedded_before    # no embedding work


def test_changed_file_replaces_old_chunks(store, make_pdf):
    path = make_pdf(["Page one. " * 30, "Page two. " * 30, "Page three. " * 30], name="policy.pdf")
    first = ingest_pdf(path, store, 100, 0)

    # Same file name, new (shorter) content -> fewer chunks; old leftovers must be gone.
    path = make_pdf(["Only one short page."], name="policy.pdf")
    second = ingest_pdf(path, store, 100, 0)

    assert second.status == "replaced"
    assert second.chunks < first.chunks
    assert store.count() == second.chunks
    assert {d.metadata["page"] for d in store.get_chunks("policy.pdf")} == {1}


def test_changed_chunk_settings_trigger_reindex(store):
    ingest_pdf(SAMPLE_PDF, store, 800, 120)
    result = ingest_pdf(SAMPLE_PDF, store, 200, 40)
    assert result.status == "replaced"
    assert store.count() == 6


def test_identical_copy_under_new_name_is_a_separate_file(store, tmp_path):
    copy = tmp_path / "copy.pdf"
    shutil.copy(SAMPLE_PDF, copy)
    ingest_pdf(SAMPLE_PDF, store, 200, 40)
    ingest_pdf(copy, store, 200, 40)
    assert store.list_sources() == ["company_handbook.pdf", "copy.pdf"]
    assert store.count() == 12


def test_pdf_without_text_stores_nothing(store, make_pdf):
    result = ingest_pdf(make_pdf([None, None], name="scan.pdf"), store, 200, 40)
    assert result.status == "no_text"
    assert store.count() == 0


def test_unreadable_pdf_raises_and_stores_nothing(store, tmp_path):
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"not a pdf")
    with pytest.raises(PDFLoadError):
        ingest_pdf(bad, store)
    assert store.count() == 0


def test_file_hash_is_stable_and_content_based(tmp_path):
    a, b = tmp_path / "a.pdf", tmp_path / "b.pdf"
    a.write_bytes(b"same bytes")
    b.write_bytes(b"same bytes")
    assert file_sha256(a) == file_sha256(b)
    b.write_bytes(b"different")
    assert file_sha256(a) != file_sha256(b)


# ---------- delete_document ----------

def test_delete_document_never_deletes_outside_upload_dir(store, tmp_path):
    """A source name like '../outside.pdf' must not reach files outside the upload folder."""
    from langchain_core.documents import Document

    from app.services.ingestion import delete_document

    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    outside = tmp_path / "outside.pdf"
    outside.write_bytes(b"%PDF-1.4 keep me")
    store.add_chunks([Document(page_content="x", metadata={
        "source": "../outside.pdf", "page": 1, "chunk_index": 0, "start_index": 0,
        "chunk_id": "../outside.pdf::p1::c0"})])

    result = delete_document("../outside.pdf", store, upload_dir)
    assert result.chunks_removed == 1
    assert result.file_removed is False
    assert outside.exists()


def test_delete_document_unknown_raises(store, tmp_path):
    from app.services.ingestion import DocumentNotFoundError, delete_document

    with pytest.raises(DocumentNotFoundError):
        delete_document("missing.pdf", store, tmp_path)


# ---------- contextual headers + index version (step 12) ----------

from app.services.ingestion import INDEX_VERSION, is_outdated, reindex_outdated  # noqa: E402


def test_chunks_are_embedded_with_header_but_stored_as_original(store, fake_embeddings):
    ingest_pdf(SAMPLE_PDF, store, 200, 40)
    stored = store.get_chunks("company_handbook.pdf")
    assert fake_embeddings.embedded[0] == (
        "company handbook › Example Corp Employee Handbook - Leave Policy\n" + stored[0].page_content)
    assert not stored[0].page_content.startswith("company handbook")
    assert {d.metadata["index_version"] for d in stored} == {INDEX_VERSION}
    assert stored[1].metadata["section"] == "Example Corp Employee Handbook - Leave Policy"


def _store_as_legacy(store, path):
    """Index a file the pre-step-12 way: plain text embedded, no index_version recorded."""
    from app.services.chunker import chunk_documents
    from app.services.pdf_loader import load_pdf

    store.add_chunks(chunk_documents(load_pdf(path), 200, 40),
                     {"file_hash": file_sha256(path), "chunk_size": 200, "chunk_overlap": 40})


def test_older_index_version_is_reindexed_on_next_ingest(store, fake_embeddings):
    _store_as_legacy(store, SAMPLE_PDF)
    assert store.get_index_info("company_handbook.pdf")["index_version"] is None

    result = ingest_pdf(SAMPLE_PDF, store, 200, 40)

    assert result.status == "replaced"                      # same bytes, but re-embedded
    assert store.count() == 6
    assert store.get_index_info("company_handbook.pdf")["index_version"] == INDEX_VERSION
    assert ingest_pdf(SAMPLE_PDF, store, 200, 40).status == "unchanged"   # and only once


@pytest.mark.parametrize("info, outdated", [
    (None, False),                                                              # not indexed
    ({"index_version": INDEX_VERSION, "chunk_size": 200, "chunk_overlap": 40}, False),
    ({"index_version": None, "chunk_size": 200, "chunk_overlap": 40}, True),    # pre-step-12
    ({"index_version": INDEX_VERSION - 1, "chunk_size": 200, "chunk_overlap": 40}, True),
    ({"index_version": INDEX_VERSION, "chunk_size": 800, "chunk_overlap": 120}, True),  # settings
])
def test_is_outdated(info, outdated):
    assert is_outdated(info, 200, 40) is outdated


@pytest.fixture
def default_chunking(monkeypatch):
    from app.core.config import get_settings

    monkeypatch.setenv("CHUNK_SIZE", "200")
    monkeypatch.setenv("CHUNK_OVERLAP", "40")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_reindex_outdated_upgrades_files_from_their_saved_copies(store, tmp_path, default_chunking, caplog):
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    legacy = Path(shutil.copy(SAMPLE_PDF, uploads / "legacy.pdf"))
    current = Path(shutil.copy(SAMPLE_PDF, uploads / "current.pdf"))
    orphan = Path(shutil.copy(SAMPLE_PDF, tmp_path / "orphan.pdf"))   # NOT in the upload folder
    _store_as_legacy(store, legacy)
    _store_as_legacy(store, orphan)
    ingest_pdf(current, store)

    results = reindex_outdated(store, uploads)

    assert [(r.source, r.status) for r in results] == [("legacy.pdf", "replaced")]
    assert store.get_index_info("legacy.pdf")["index_version"] == INDEX_VERSION
    assert store.get_index_info("current.pdf")["index_version"] == INDEX_VERSION   # untouched
    assert store.get_index_info("orphan.pdf")["index_version"] is None            # kept as is
    assert store.count_source("orphan.pdf") == 6                                   # still searchable
    assert "orphan.pdf is outdated but its saved copy is missing" in caplog.text
    assert reindex_outdated(store, uploads) == []                                  # idempotent
