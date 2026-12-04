"""Split page Documents into smaller, overlapping chunks for embedding and search.

Try it:
    python -m app.services.chunker samples/company_handbook.pdf --size 200 --overlap 40
"""
import argparse
import logging
import re
from pathlib import PurePath

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import get_settings

logger = logging.getLogger(__name__)

# Tried in order: paragraph -> sentence -> line -> word -> character (last resort).
# Sentence comes BEFORE line on purpose: in PDF text a single "\n" is usually just a
# visual line wrap in the middle of a sentence, not a real break in meaning.
SEPARATORS = ["\n\n", ". ", "\n", " ", ""]

# ---------- section headings (for contextual chunk headers) ----------
# PDF text has no markup, so headings are guessed from the shape of a line:
#   level 1 = ALL CAPS line     e.g. "WORK EXPERIENCE"
#   level 2 = Title Case line   e.g. "Remote Work Policy", "Senior ML Engineer, Northwind | 2023"
# A heading line is short, doesn't end like a sentence, isn't a bullet or a "Label: value"
# line, and isn't mostly digits. A level-1 heading clears the level-2 heading under it.
HEADER_SEPARATOR = " › "
_MAX_HEADING_CHARS = 80
_MAX_HEADING_WORDS = 12
_BULLETS = "-•*–·>"
_SMALL_WORDS = {"a", "an", "and", "as", "at", "by", "for", "from", "in", "of", "on", "or",
                "the", "to", "with", "vs"}
_WORD = re.compile(r"[A-Za-z][A-Za-z'&.-]*")


def heading_level(line: str) -> int | None:
    """1 for an ALL CAPS heading, 2 for a Title Case heading, None for ordinary text."""
    text = line.strip().rstrip(":").strip()
    if not 2 <= len(text) <= _MAX_HEADING_CHARS:
        return None
    if text[0] in _BULLETS or text[-1] in ".,;!?" or ": " in text:
        return None
    letters = [c for c in text if c.isalpha()]
    non_space = [c for c in text if not c.isspace()]
    if len(letters) < 2 or sum(c.isdigit() for c in non_space) > 0.25 * len(non_space):
        return None
    if len(letters) >= 3 and all(c.isupper() for c in letters):
        return 1
    words = _WORD.findall(text)
    significant = [w for w in words if w.lower() not in _SMALL_WORDS]
    if significant and len(words) <= _MAX_HEADING_WORDS and all(w[0].isupper() for w in significant):
        return 2
    return None


def find_headings(text: str) -> list[tuple[int, int, str]]:
    """[(character offset, level, heading text)] for every heading line in a page's text."""
    found, offset = [], 0
    for line in text.split("\n"):
        level = heading_level(line)
        if level:
            indent = len(line) - len(line.lstrip())
            found.append((offset + indent, level, line.strip().rstrip(":").strip()))
        offset += len(line) + 1
    return found


def document_name(source: str) -> str:
    """'kavya_raman_resume.pdf' -> 'kavya raman resume' (reads better for the embedding model)."""
    return re.sub(r"[_.-]+", " ", PurePath(source).stem).strip() or source


def contextual_text(chunk: Document) -> str:
    """What gets EMBEDDED for a chunk: a "document › section" header line + the chunk text.

    The stored and displayed text stays chunk.page_content - only the vector gets the context,
    so a bullet like "Leads a team of 4 engineers" also matches questions that mention the
    person's name, the employer or the section ("work experience").
    """
    parts = (document_name(chunk.metadata["source"]), chunk.metadata.get("section", ""))
    return HEADER_SEPARATOR.join(p for p in parts if p) + "\n" + chunk.page_content


def chunk_documents(
    documents: list[Document],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[Document]:
    """Split each page into chunks. Every chunk keeps its page's metadata, plus:

        chunk_index  position of the chunk within its page (0, 1, 2...)
        start_index  character offset where the chunk starts in the page text
        chunk_id     stable unique id, e.g. "handbook.pdf::p4::c0" (used as the DB id later)
        section      heading(s) in force where the chunk starts, e.g. "WORK EXPERIENCE ›
                     Senior ML Engineer, Northwind" ("" if none); carried over to later pages

    Pages are split separately, so a chunk never spans two pages -> one exact page per citation.
    chunk_size / chunk_overlap default to CHUNK_SIZE / CHUNK_OVERLAP from settings.
    """
    settings = get_settings()
    chunk_size = chunk_size if chunk_size is not None else settings.chunk_size
    chunk_overlap = chunk_overlap if chunk_overlap is not None else settings.chunk_overlap
    if chunk_size <= 0 or chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            f"Need chunk_size > 0 and 0 <= chunk_overlap < chunk_size "
            f"(got size={chunk_size}, overlap={chunk_overlap})."
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=SEPARATORS,
        keep_separator="end",   # keep the "." with its sentence, not at the start of the next chunk
        add_start_index=True,
    )

    chunks: list[Document] = []
    source, top, sub = None, "", ""          # headings in force, carried across pages
    for page_doc in documents:
        if page_doc.metadata.get("source") != source:
            source, top, sub = page_doc.metadata.get("source"), "", ""
        headings = find_headings(page_doc.page_content)
        for i, chunk in enumerate(splitter.split_documents([page_doc])):
            meta = chunk.metadata
            # Apply every heading that starts at or before this chunk's first character.
            while headings and headings[0][0] <= meta["start_index"]:
                _, level, text = headings.pop(0)
                top, sub = (text, "") if level == 1 else (top, text)
            meta["chunk_index"] = i
            meta["chunk_id"] = f"{meta['source']}::p{meta['page']}::c{i}"
            meta["section"] = HEADER_SEPARATOR.join(h for h in (top, sub) if h)
            chunks.append(chunk)

    logger.info(
        "Split %d page(s) into %d chunk(s) (size=%d, overlap=%d).",
        len(documents), len(chunks), chunk_size, chunk_overlap,
    )
    return chunks


def _main() -> None:
    """Command-line preview: load a PDF, chunk it, and print every chunk."""
    from app.services.pdf_loader import PDFLoadError, load_pdf

    parser = argparse.ArgumentParser(description="Preview how a PDF is chunked.")
    parser.add_argument("pdf", help="path to a PDF file")
    parser.add_argument("--size", type=int, help="chunk size in characters (default: CHUNK_SIZE)")
    parser.add_argument("--overlap", type=int, help="chunk overlap (default: CHUNK_OVERLAP)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    try:
        chunks = chunk_documents(load_pdf(args.pdf), args.size, args.overlap)
    except (PDFLoadError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")

    for c in chunks:
        m = c.metadata
        print(f"\n[{m['chunk_id']}]  page {m['page']} | start {m['start_index']} "
              f"| {len(c.page_content)} chars | section: {m['section'] or '-'}")
        print(c.page_content)


if __name__ == "__main__":
    _main()
