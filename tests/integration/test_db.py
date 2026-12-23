"""Database checks: migrations run both ways, constraints bite, embeddings round-trip."""
from pathlib import Path

import numpy as np
import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import inspect, text
from sqlalchemy.exc import IntegrityError

from app.db.models import (
    ApprovedPlate,
    FaceEmbedding,
    FaceEvent,
    FacePhoto,
    Worker,
    blob_to_vector,
    vector_to_blob,
)
from app.db.session import make_engine, make_session_factory

BACKEND = Path(__file__).resolve().parents[2] / "backend"


def _alembic_cfg(url: str) -> Config:
    cfg = Config(str(BACKEND / "alembic.ini"))
    cfg.set_main_option("script_location", str(BACKEND / "migrations"))
    cfg.cmd_opts = type("O", (), {"x": [f"url={url}"]})()
    return cfg


@pytest.fixture()
def db(tmp_path):
    url = f"sqlite:///{(tmp_path / 'test.db').as_posix()}"
    command.upgrade(_alembic_cfg(url), "head")
    engine = make_engine(url)
    yield url, engine, make_session_factory(engine)
    engine.dispose()


def test_upgrade_creates_tables_and_downgrade_removes_them(tmp_path):
    url = f"sqlite:///{(tmp_path / 'm.db').as_posix()}"
    cfg = _alembic_cfg(url)
    command.upgrade(cfg, "head")
    tables = set(inspect(make_engine(url)).get_table_names())
    assert {"worker", "face_photo", "face_embedding", "face_event", "plate_event",
            "approved_plate", "attendance_day"} <= tables
    command.downgrade(cfg, "base")
    assert set(inspect(make_engine(url)).get_table_names()) <= {"alembic_version"}


def test_models_match_migration(db):
    """No pending model change that is missing from the migration."""
    from alembic.autogenerate import compare_metadata
    from alembic.migration import MigrationContext

    from app.db.base import Base

    _, engine, _ = db
    with engine.connect() as conn:
        diff = compare_metadata(MigrationContext.configure(conn), Base.metadata)
    assert diff == []


def test_embedding_blob_round_trip():
    vec = np.random.default_rng(0).normal(size=512).astype(np.float32)
    back = blob_to_vector(vector_to_blob(vec), 512)
    assert np.array_equal(vec, back)
    with pytest.raises(ValueError):
        blob_to_vector(vector_to_blob(vec), 128)


def test_worker_photo_embedding_and_cascade(db):
    _, engine, Session = db
    with Session() as s:
        w = Worker(employee_code="E001", full_name="Test Worker")
        w.photos.append(FacePhoto(file_path="a.jpg", sha256="x" * 64, status="accepted"))
        s.add(w)
        s.flush()
        vec = np.ones(512, dtype=np.float32) / np.sqrt(512)
        s.add(FaceEmbedding(photo_id=w.photos[0].id, worker_id=w.id, model_name="m",
                            model_version="1", dim=512, vector=vector_to_blob(vec),
                            detector_name="yunet", detector_version="1"))
        s.commit()
        assert np.allclose(s.query(FaceEmbedding).one().to_vector(), vec)
        s.delete(w)
        s.commit()
        assert s.query(FacePhoto).count() == 0
        assert s.query(FaceEmbedding).count() == 0  # cascade through FK (foreign_keys=ON)


def test_bad_enum_value_is_rejected(db):
    _, _, Session = db
    with Session() as s:
        s.add(FaceEvent(outcome="MAYBE"))
        with pytest.raises(IntegrityError):
            s.commit()


def test_plate_event_accepts_india_and_rejects_other_codes(db):
    from app.db.models import PlateEvent
    _, _, Session = db
    with Session() as s:
        s.add(PlateEvent(outcome="APPROVED", country="IN"))
        s.commit()
        s.add(PlateEvent(outcome="APPROVED", country="XX"))
        with pytest.raises(IntegrityError):
            s.commit()


def test_duplicate_employee_code_rejected(db):
    _, _, Session = db
    with Session() as s:
        s.add_all([Worker(employee_code="E1", full_name="A"), Worker(employee_code="E1", full_name="B")])
        with pytest.raises(IntegrityError):
            s.commit()


def test_only_one_active_plate_per_normalised_text(db):
    _, _, Session = db
    with Session() as s:
        s.add(ApprovedPlate(plate_raw="ABC 1234", plate_norm="ABC1234"))
        s.commit()
        s.add(ApprovedPlate(plate_raw="abc-1234", plate_norm="ABC1234"))
        with pytest.raises(IntegrityError):
            s.commit()
        s.rollback()
        # an inactive duplicate is allowed (history)
        s.add(ApprovedPlate(plate_raw="abc-1234", plate_norm="ABC1234", is_active=False))
        s.commit()


def test_foreign_keys_are_enforced(db):
    _, engine, _ = db
    with engine.connect() as conn:
        assert conn.execute(text("PRAGMA foreign_keys")).scalar() == 1
