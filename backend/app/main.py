"""FastAPI app factory."""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import select, text

from app.access import add_access_code
from app.api import face, pallets, plates, workers
from app.core.face.pipeline import FacePipeline
from app.core.pallet.counter import PalletConfig
from app.db.migrate import upgrade_to_head
from app.db.models import Gate, Site
from app.db.session import make_engine, make_session_factory
from app.services.attendance_service import AttendanceService
from app.services.enrollment_service import EnrollmentService, SamePersonError
from app.services.gallery import GalleryCache
from app.services.pallet_service import PalletError, PalletService
from app.services.plate_scan_service import PlateScanService
from app.services.storage import Storage
from app.settings import Settings, load_face_policy


def _seed_default_gates(session_factory) -> None:
    """One site with a face gate and a plate gate, created once."""
    with session_factory() as s:
        if s.scalar(select(Site.id)) is None:
            site = Site(name="Main site")
            s.add(site)
            s.flush()
            s.add_all([Gate(site_id=site.id, code="face-1", kind="face", name="Worker gate"),
                       Gate(site_id=site.id, code="plate-1", kind="plate", name="Vehicle gate")])
            s.commit()


class PublicFiles(StaticFiles):
    """Serves worker photos and scan snapshots only. The database and the confidential pallet videos sit in
    the same data folder and must never be downloadable from here."""

    def lookup_path(self, path: str):
        first = Path(path).parts[0] if Path(path).parts else ""
        return super().lookup_path(path) if first in ("photos", "snapshots") else ("", None)


def _default_plate_reader():
    from app.core.plate.reader import PlateReader  # heavy: loaded on the first plate scan

    return PlateReader()


def create_app(settings: Settings | None = None, pipeline: FacePipeline | None = None,
               plate_reader_factory=None, pallets_enabled: bool | None = None) -> FastAPI:
    settings = settings or Settings()
    if pallets_enabled is None:
        pallets_enabled = PalletConfig().pallets_enabled

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if settings.preload_plate_models:
            _app.state.plate_scan_service.warm()
            logging.getLogger("uvicorn.error").info("plate models loaded")
        yield

    app = FastAPI(title="Gate Prototype", version="0.1.0", lifespan=lifespan)

    upgrade_to_head(settings.db_url)
    engine = make_engine(settings.db_url)
    session_factory = make_session_factory(engine)
    _seed_default_gates(session_factory)
    policy = load_face_policy(settings.config_dir)
    pipe = pipeline or FacePipeline.default(settings.models_dir)
    pipe.quality = policy.quality_config()
    settings.data_dir.mkdir(parents=True, exist_ok=True)

    app.state.settings = settings
    app.state.engine = engine
    app.state.session_factory = session_factory
    app.state.face_policy = policy
    app.state.pipeline = pipe
    app.state.enrollment_service = EnrollmentService(pipe, Storage(settings.data_dir), policy)
    gallery = GalleryCache(policy.aggregation.mode, policy.aggregation.k)
    app.state.attendance_service = AttendanceService(pipe, gallery, policy, settings.data_dir)
    app.state.plate_scan_service = PlateScanService(plate_reader_factory or _default_plate_reader, settings.data_dir)

    @app.exception_handler(HTTPException)
    async def _http_error(_, exc: HTTPException):
        body = exc.detail if isinstance(exc.detail, dict) and "error" in exc.detail else {
            "error": {"code": "http_error", "message": str(exc.detail)}}
        return JSONResponse(body, status_code=exc.status_code)

    @app.exception_handler(PalletError)
    async def _pallet_error(_, exc: PalletError):
        return JSONResponse({"error": {"code": exc.code, "message": exc.message}}, status_code=exc.status)

    @app.exception_handler(SamePersonError)
    async def _same_person(_, exc: SamePersonError):
        return JSONResponse({"error": {"code": "same_person", "message": str(exc), "matches": exc.matches}}, status_code=409)

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_, exc: RequestValidationError):
        return JSONResponse({"error": {"code": "validation_error", "message": "invalid request",
                                       "details": exc.errors()}}, status_code=422)

    @app.get("/health")
    def health():
        try:
            with session_factory() as s:
                s.execute(text("select 1"))
            db = "ok"
        except Exception:  # noqa: BLE001 - any DB failure means "not healthy"
            db = "error"
        plate_loaded = app.state.plate_scan_service.loaded
        ready = db == "ok" and (plate_loaded or not settings.preload_plate_models)
        body = {"status": "ok" if ready else "starting", "db": db, "plate_models_loaded": plate_loaded, "policy": policy.version_label, "timezone": policy.timezone,
                "pallets": pallets_enabled}
        if PalletConfig().pallets_show_models:   # this page is public: model names only where we chose to show them
            body["models"] = [e.name for e in pipe.embedders]
        return JSONResponse(body, status_code=200 if ready else 503)

    @app.get("/camera", include_in_schema=False)
    def camera_page():
        return FileResponse(Path(__file__).parent / "static" / "camera.html")

    @app.get("/", include_in_schema=False)
    def root():
        return RedirectResponse("/camera")

    app.include_router(workers.router)
    app.include_router(face.router)
    app.include_router(plates.router)
    if pallets_enabled:
        app.state.pallet_service = PalletService(settings.data_dir)
        app.include_router(pallets.router)

        @app.get("/pallets.js", include_in_schema=False)
        def pallets_script():
            return FileResponse(Path(__file__).parent / "static" / "pallets.js", headers={"Cache-Control": "no-cache"})

    if settings.access_code:
        add_access_code(app, settings.access_code)
    # NOTE: without an access code, photos and snapshots are open to anyone who can reach the server.
    app.mount("/files", PublicFiles(directory=settings.data_dir), name="files")
    return app
