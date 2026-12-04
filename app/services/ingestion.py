"""Ingestion pipeline: PDF -> pages -> chunks -> vectors in ChromaDB.

Re-ingesting is safe:
  * same file + same chunk settings + same INDEX_VERSION -> skipped (no embedding work)
  * same file name, new content (or new settings/version) -> old chunks deleted, new ones stored
  * chunk ids are deterministic -> a chunk is never stored twice

Contextual chunk headers (INDEX_VERSION 2): each chunk is EMBEDDED as
"document name › section heading" + its text, but STORED and shown as its original text.

Try it:
    python -m app.services.ingestion samples/company_handbook.pdf
"""
import argparse
import hashlib
import logging
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

from app.core.config import get_settings
from app.core.text import plural
from app.services.chunker import chunk_documents, contextual_text
from app.services.pdf_loader import PDFLoadError, load_pdf
from app.services.vector_store import VectorStore

logger = logging.getLogger(__name__)

Status = Literal["indexed", "replaced", "unchanged", "no_text"]

# Bump whenever WHAT gets embedded changes, so existing files are re-indexed automatically
# (on the next upload, and at API startup via reindex_outdated).
#   1 = plain chunk text (before step 12; those chunks have no index_version at all)
#   2 = contextual header "document › section" + chunk text
INDEX_VERSION = 2


@dataclass
class IngestResult:
    source: str
    status: Status
    pages_with_text: int
    chunks: int


def file_sha256(path: Path) -> str:
    """Fingerprint of the file's bytes: identical files always give the same hash."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def ingest_pdf(
    path: str | Path,
    store: VectorStore,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> IngestResult:
    """Load, chunk, embed and store one PDF. Raises PDFLoadError for unreadable files."""
    path = Path(path)
    settings = get_settings()
    chunk_size = chunk_size if chunk_size is not None else settings.chunk_size
    chunk_overlap = chunk_overlap if chunk_overlap is not None else settings.chunk_overlap

    pages = load_pdf(path)  # validates the file first; raises PDFLoadError if unusable
    source = path.name
    new_info = {"file_hash": file_sha256(path), "chunk_size": chunk_size, "chunk_overlap": chunk_overlap,
                "index_version": INDEX_VERSION}
    old_info = store.get_index_info(source)

    if old_info == new_info:
        count = store.count_source(source)
        logger.info("%s unchanged - skipped (%d chunks already stored).", source, count)
        return IngestResult(source, "unchanged", len(pages), count)

    if old_info is not None:
        removed = store.delete_source(source)
        logger.info("%s changed - removed %d old chunks.", source, removed)

    chunks = chunk_documents(pages, chunk_size, chunk_overlap)
    if not chunks:
        logger.warning("%s has no extractable text - nothing stored.", source)
        return IngestResult(source, "no_text", 0, 0)

    store.add_chunks(chunks, extra_metadata=new_info,
                     embedding_texts=[contextual_text(c) for c in chunks])
    status: Status = "replaced" if old_info is not None else "indexed"
    logger.info("%s %s: %d chunks from %d pages.", source, status, len(chunks), len(pages))
    return IngestResult(source, status, len(pages), len(chunks))


def is_outdated(info: dict | None, chunk_size: int, chunk_overlap: int) -> bool:
    """True if a file was indexed with an older INDEX_VERSION or other chunk settings."""
    return info is not None and (
        info.get("index_version") != INDEX_VERSION
        or (info.get("chunk_size"), info.get("chunk_overlap")) != (chunk_size, chunk_overlap)
    )


def reindex_outdated(store: VectorStore, upload_dir: Path) -> list[IngestResult]:
    """Re-index every file whose index is out of date, from its saved copy in upload_dir.

    Called at API startup, so an upgrade (e.g. contextual headers) or a CHUNK_SIZE change
    reaches files indexed earlier without anyone re-uploading them. A file whose saved copy
    is missing keeps its old chunks (still searchable) and a warning is logged.
    """
    settings = get_settings()
    results = []
    for source in store.list_sources():
        if not is_outdated(store.get_index_info(source), settings.chunk_size, settings.chunk_overlap):
            continue
        path = upload_dir / source
        if not path.is_file():
            logger.warning("%s is outdated but its saved copy is missing - keeping the old index.", source)
            continue
        try:
            results.append(ingest_pdf(path, store))
        except PDFLoadError as exc:
            logger.warning("Could not re-index %s: %s - keeping the old index.", source, exc)
    if results:
        logger.info("Re-indexed %s to index version %d.", plural(len(results), "file"), INDEX_VERSION)
    return results


class DocumentNotFoundError(Exception):
    """The file is not in the index."""


@dataclass
class DeleteResult:
    source: str
    chunks_removed: int
    file_removed: bool   # was a saved copy in the upload folder deleted?


def delete_document(source: str, store: VectorStore, upload_dir: Path) -> DeleteResult:
    """Remove one file from the index, plus its saved copy in upload_dir.

    The change-detection record (file_hash + chunk settings) is stored on the chunks
    themselves, so deleting the chunks also forgets it: a later re-upload of the same
    file is indexed fresh instead of being reported as "unchanged".
    Raises DocumentNotFoundError if the file has no chunks in the index.
    """
    removed = store.delete_source(source)
    if removed == 0:
        raise DocumentNotFoundError(f"'{source}' is not an indexed document.")

    # Delete the saved copy only if it is directly inside upload_dir. The name comes from
    # the URL, so never let something like "../app/main.py" point outside the folder.
    upload_root = upload_dir.resolve()
    candidate = (upload_dir / source).resolve()
    file_removed = False
    if candidate.parent == upload_root and candidate.is_file():
        candidate.unlink()
        file_removed = True

    logger.info("Deleted %s: %d chunks removed, saved copy removed: %s", source, removed, file_removed)
    return DeleteResult(source, removed, file_removed)


@lru_cache
def get_vector_store() -> VectorStore:
    """The app's shared vector store, configured from settings (created once)."""
    from app.services.embeddings import get_embeddings

    settings = get_settings()
    settings.chroma_dir.mkdir(parents=True, exist_ok=True)
    return VectorStore(
        persist_dir=settings.chroma_dir,
        embeddings=get_embeddings(),
        embedding_model=settings.embedding_model,
        collection_name=settings.collection_name,
    )


def _main() -> None:
    parser = argparse.ArgumentParser(description="Index PDFs into the vector store.")
    parser.add_argument("pdfs", nargs="+", help="one or more PDF files")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # hide model-hub HTTP request logs

    store = get_vector_store()
    for pdf in args.pdfs:
        try:
            r = ingest_pdf(pdf, store)
            print(f"{r.source}: {r.status} - {plural(r.chunks, 'chunk')} from {plural(r.pages_with_text, 'page')}")
        except PDFLoadError as exc:
            print(f"Error: {exc}")

    print(f"\nTotal vectors in '{get_settings().collection_name}': {store.count()}")
    print(f"Indexed files: {', '.join(store.list_sources()) or '(none)'}")


if __name__ == "__main__":
    _main()
