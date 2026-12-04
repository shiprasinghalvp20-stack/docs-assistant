"""API startup: outdated files are re-indexed before the first request (step 12)."""
from fastapi.testclient import TestClient

from app import main
from app.services import ingestion


def test_startup_reindexes_outdated_files(monkeypatch, tmp_path):
    calls = []
    fake_store = object()
    monkeypatch.setattr(ingestion, "get_vector_store", lambda: fake_store)
    monkeypatch.setattr(ingestion, "reindex_outdated", lambda store, upload_dir: calls.append((store, upload_dir)))

    with TestClient(main.app) as client:          # "with" runs the startup (lifespan) code
        assert client.get("/health").status_code == 200

    assert len(calls) == 1 and calls[0][0] is fake_store


def test_failed_upgrade_does_not_stop_the_api(monkeypatch, caplog):
    def broken():
        raise RuntimeError("disk full")

    monkeypatch.setattr(ingestion, "get_vector_store", broken)

    with TestClient(main.app) as client:
        assert client.get("/health").json() == {"status": "ok"}

    assert "Index upgrade failed - serving the existing index." in caplog.text
