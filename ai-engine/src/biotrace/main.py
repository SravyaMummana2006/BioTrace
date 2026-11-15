"""FastAPI Application Entry Point for BIOTrace AI Engine."""

from contextlib import asynccontextmanager
import os
from pathlib import Path
from typing import AsyncGenerator
import biotrace  # Initialize environment configurations and MPLCONFIGDIR
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from biotrace.api.v1 import baseline, health, jobs, multimodal, uploads
from biotrace.core.config import get_settings
from biotrace.core.exceptions import (
    BioTraceBaseException,
    JobCancellationError,
    JobNotFoundError,
    VideoFormatError,
    VideoProcessingError,
)
from biotrace.core.logging import configure_logging, get_logger

settings = get_settings()
configure_logging(settings.log_level)
logger = get_logger("biotrace.app")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Lifespan context manager for startup and shutdown events."""
    logger.info("Initializing %s v%s...", settings.app_name, settings.version)
    settings.ensure_directories()
    yield
    logger.info("Shutting down %s...", settings.app_name)


def create_app() -> FastAPI:
    """Creates and configures the FastAPI application instance."""
    app = FastAPI(
        title=settings.app_name,
        version=settings.version,
        description="Biological Intelligence & Media Forensics Platform Backend",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    # Enable CORS for desktop client & local integration
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # --- Global Exception Handlers ---
    @app.exception_handler(JobNotFoundError)
    async def job_not_found_handler(request: Request, exc: JobNotFoundError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content=exc.to_dict(),
        )

    @app.exception_handler(VideoFormatError)
    async def video_format_handler(request: Request, exc: VideoFormatError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content=exc.to_dict(),
        )

    @app.exception_handler(VideoProcessingError)
    async def video_processing_handler(request: Request, exc: VideoProcessingError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content=exc.to_dict(),
        )

    @app.exception_handler(JobCancellationError)
    async def job_cancellation_handler(request: Request, exc: JobCancellationError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content=exc.to_dict(),
        )

    @app.exception_handler(BioTraceBaseException)
    async def biotrace_base_handler(request: Request, exc: BioTraceBaseException) -> JSONResponse:
        logger.error("Internal BIOTrace exception: %s", exc.message)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=exc.to_dict(),
        )

    # --- Mount Version 1 Routers ---
    app.include_router(health.router, prefix="/api/v1")
    app.include_router(jobs.router, prefix="/api/v1")
    app.include_router(baseline.router, prefix="/api/v1")
    app.include_router(multimodal.router, prefix="/api/v1")
    app.include_router(uploads.router, prefix="/api/v1")

    # --- Serve the built React frontend (single-origin production mode) ---
    _mount_frontend(app)

    return app


def _frontend_dist() -> Path:
    """Resolves the built frontend directory, allowing an environment override."""
    configured = os.getenv("BIOTRACE_FRONTEND_DIST")
    if configured:
        return Path(configured).resolve()
    return Path(__file__).resolve().parents[3] / "frontend" / "dist"


def _mount_frontend(app: FastAPI) -> None:
    """Mounts the React build when present without shadowing API or docs routes."""
    dist = _frontend_dist()
    index = dist / "index.html"
    if not index.is_file():
        return

    assets = dist / "assets"
    if assets.is_dir():
        app.mount("/assets", StaticFiles(directory=assets), name="assets")

    reserved = frozenset({"api", "docs", "redoc", "openapi.json"})

    @app.get("/{full_path:path}", include_in_schema=False)
    def serve_spa(full_path: str) -> FileResponse:
        first_segment = full_path.split("/", 1)[0]
        if first_segment in reserved:
            raise HTTPException(status_code=404, detail="Not Found")
        if full_path:
            candidate = (dist / full_path).resolve()
            if dist in candidate.parents and candidate.is_file():
                return FileResponse(candidate)
        return FileResponse(index)


app = create_app()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "biotrace.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
    )
