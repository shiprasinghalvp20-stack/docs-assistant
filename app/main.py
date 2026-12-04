"""Application entry point.

Run with:  uvicorn app.main:app --reload
Then open: http://127.0.0.1:8000/docs
"""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes import router
from app.core.config import get_settings
from app.services import ingestion

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)  # hide HTTP request logs from client libraries
logger = logging.getLogger(__name__)


def upgrade_index() -> None:
    """Re-index files stored with an older INDEX_VERSION or chunk settings (see ingestion).

    Never stops the API from starting: if anything goes wrong, the existing index is served.
    """
    try:
        ingestion.reindex_outdated(ingestion.get_vector_store(), get_settings().upload_dir)
    except Exception:  # noqa: BLE001 - a failed upgrade must not take the API down
        logger.exception("Index upgrade failed - serving the existing index.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    upgrade_index()   # runs once, before the first request is served
    yield


app = FastAPI(
    title="Docs Assistant",
    description="Upload PDFs and ask questions. Answers cite the file and page they came from.",
    version="0.1.0",
    lifespan=lifespan,
)
app.include_router(router)


@app.get("/health", tags=["system"])
def health() -> dict:
    """Liveness check - used by humans, tests, and later by Docker."""
    return {"status": "ok"}
