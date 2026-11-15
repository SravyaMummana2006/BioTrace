"""Tests for the media upload endpoint used by the web frontend."""

import io
from pathlib import Path

from fastapi.testclient import TestClient

from biotrace.core.config import Settings, get_settings
from biotrace.main import create_app


def _client(settings: Settings) -> TestClient:
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: settings
    return TestClient(app)


def test_upload_video_stores_file(test_settings: Settings):
    client = _client(test_settings)
    payload = b"fake-video-bytes"

    response = client.post(
        "/api/v1/uploads",
        files={"file": ("clip.mp4", io.BytesIO(payload), "video/mp4")},
    )

    assert response.status_code == 201
    data = response.json()
    stored = Path(data["video_path"])
    assert stored.is_file()
    assert stored.parent == test_settings.upload_dir
    assert stored.read_bytes() == payload
    assert data["size_bytes"] == len(payload)
    assert data["file_name"].endswith("clip.mp4")


def test_upload_rejects_unsupported_extension(test_settings: Settings):
    client = _client(test_settings)
    response = client.post(
        "/api/v1/uploads",
        files={"file": ("notes.txt", io.BytesIO(b"hello"), "text/plain")},
    )
    assert response.status_code == 400
    assert "Unsupported video extension" in response.json()["detail"]


def test_upload_rejects_oversize_file(test_settings: Settings):
    settings = test_settings.model_copy(update={"max_video_size_mb": 1})
    client = _client(settings)

    oversize = b"x" * (1024 * 1024 + 1)
    response = client.post(
        "/api/v1/uploads",
        files={"file": ("big.mp4", io.BytesIO(oversize), "video/mp4")},
    )

    assert response.status_code == 413
    # No partial file should remain in the upload directory.
    assert list(settings.upload_dir.glob("*big.mp4")) == []


def test_upload_rejects_empty_file(test_settings: Settings):
    client = _client(test_settings)
    response = client.post(
        "/api/v1/uploads",
        files={"file": ("empty.mp4", io.BytesIO(b""), "video/mp4")},
    )
    assert response.status_code == 400


def test_upload_sanitizes_path_traversal_names(test_settings: Settings):
    client = _client(test_settings)
    for name in ("../../evil.mp4", "..\\..\\evil.MP4", ".."):
        response = client.post(
            "/api/v1/uploads",
            files={"file": (name, io.BytesIO(b"bytes"), "video/mp4")},
        )
        assert response.status_code == 201, name
        stored = Path(response.json()["video_path"]).resolve()
        assert stored.parent == test_settings.upload_dir.resolve()
        assert ".." not in stored.name
