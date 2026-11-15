"""Media upload endpoint for the web frontend.

Browsers cannot hand the backend a server-side filesystem path, so the React
client uploads the target video here. The returned ``video_path`` is the
absolute path consumed by the existing job, baseline, and multimodal routes.
"""

import re
import uuid
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from pydantic import BaseModel, Field

from biotrace.core.config import Settings, get_settings
from biotrace.core.logging import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/uploads", tags=["Media Uploads"])

_CHUNK_SIZE = 1024 * 1024
_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")


class UploadResponse(BaseModel):
    """Result of a successful media upload."""

    video_path: str = Field(description="Absolute server-side path of the stored video.")
    file_name: str = Field(description="Sanitized original file name.")
    size_bytes: int = Field(description="Stored file size in bytes.")
    uploaded_at: str = Field(description="ISO-8601 UTC upload timestamp.")


def _sanitize_filename(name: str) -> str:
    """Strips directory components and unsafe characters from an uploaded name."""
    base = Path(name or "upload.mp4").name
    cleaned = _SAFE_NAME.sub("_", base).strip("._")
    return cleaned or "upload.mp4"


@router.post("", response_model=UploadResponse, status_code=status.HTTP_201_CREATED)
async def upload_video(
    file: UploadFile = File(..., description="Video file to analyze."),
    settings: Settings = Depends(get_settings),
) -> UploadResponse:
    """Stores an uploaded video in the configured upload directory."""
    safe_name = _sanitize_filename(file.filename or "")
    suffix = Path(safe_name).suffix.lower()

    allowed = {ext.lower() for ext in settings.allowed_extensions}
    allowed.update({".webm"})
    if suffix not in allowed:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Unsupported video extension '{suffix or '(none)'}'. "
                f"Allowed: {sorted(allowed)}"
            ),
        )

    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    target = settings.upload_dir / f"{uuid.uuid4().hex[:12]}_{safe_name}"
    max_bytes = max(1, settings.max_video_size_mb) * 1024 * 1024

    written = 0
    try:
        with target.open("wb") as sink:
            while True:
                chunk = await file.read(_CHUNK_SIZE)
                if not chunk:
                    break
                written += len(chunk)
                if written > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=(
                            f"Uploaded video exceeds the {settings.max_video_size_mb} MB limit."
                        ),
                    )
                sink.write(chunk)
    except HTTPException:
        target.unlink(missing_ok=True)
        raise
    except Exception as exc:
        target.unlink(missing_ok=True)
        logger.error("Failed to store upload '%s': %s", safe_name, exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to store uploaded video: {exc}",
        ) from exc
    finally:
        await file.close()

    if written == 0:
        target.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    logger.info("Stored uploaded video %s (%d bytes)", target, written)
    return UploadResponse(
        video_path=str(target.resolve()),
        file_name=safe_name,
        size_bytes=written,
        uploaded_at=datetime.now(timezone.utc).isoformat(),
    )
