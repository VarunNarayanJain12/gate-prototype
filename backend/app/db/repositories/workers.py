"""Worker queries."""
from __future__ import annotations

from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from app.db.models import FacePhoto, Worker


def create(s: Session, employee_code: str, full_name: str, department: str | None) -> Worker:
    w = Worker(employee_code=employee_code, full_name=full_name, department=department)
    s.add(w)
    s.flush()
    return w


def get(s: Session, worker_id: int) -> Worker | None:
    return s.get(Worker, worker_id)


def get_by_code(s: Session, code: str) -> Worker | None:
    return s.scalar(select(Worker).where(Worker.employee_code == code))


def list_workers(s: Session, query: str | None, status: str | None, page: int, size: int):
    """Returns (rows, total); each row is (Worker, photo_count, accepted_count)."""
    stmt = select(Worker)
    if query:
        like = f"%{query}%"
        stmt = stmt.where(or_(Worker.full_name.ilike(like), Worker.employee_code.ilike(like)))
    if status:
        stmt = stmt.where(Worker.status == status)
    total = s.scalar(select(func.count()).select_from(stmt.subquery())) or 0
    workers = s.scalars(stmt.order_by(Worker.id).offset((page - 1) * size).limit(size)).all()
    rows = []
    for w in workers:
        counts = s.execute(
            select(func.count(FacePhoto.id),
                   func.coalesce(func.sum(func.iif(FacePhoto.status == "accepted", 1, 0)), 0))
            .where(FacePhoto.worker_id == w.id)
        ).one()
        rows.append((w, int(counts[0]), int(counts[1])))
    return rows, total
