"""FastAPI dependencies: one place that hands out the DB session and shared services."""
from __future__ import annotations

from collections.abc import Iterator

from fastapi import Request
from sqlalchemy.orm import Session

from app.services.enrollment_service import EnrollmentService


def get_session(request: Request) -> Iterator[Session]:
    with request.app.state.session_factory() as session:
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise


def get_enrollment_service(request: Request) -> EnrollmentService:
    return request.app.state.enrollment_service
