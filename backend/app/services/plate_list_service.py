"""The approved plate list: manual add / edit / deactivate, with an audit trail."""
from __future__ import annotations

from datetime import date

from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from app.core.plate.matcher import ApprovedIndex
from app.core.plate.rules import classify, normalise
from app.db.models import ApprovedPlate, ApprovedPlateAudit

MIN_LEN, MAX_LEN = 4, 12


def _snap(p: ApprovedPlate) -> dict:
    return {"plate_raw": p.plate_raw, "plate_norm": p.plate_norm, "owner_label": p.owner_label, "vehicle_note": p.vehicle_note,
            "valid_from": p.valid_from.isoformat() if p.valid_from else None,
            "valid_to": p.valid_to.isoformat() if p.valid_to else None, "is_active": p.is_active}


def _audit(s: Session, p: ApprovedPlate, action: str, before, after, actor):
    s.add(ApprovedPlateAudit(plate_id=p.id, action=action, before=before, after=after, actor=actor))


def is_active_on(p: ApprovedPlate, day: date) -> bool:
    return bool(p.is_active and (p.valid_from is None or p.valid_from <= day) and (p.valid_to is None or p.valid_to >= day))


def add_plates(s: Session, items: list[dict], actor: str | None = None) -> list[dict]:
    """items: dicts with plate, owner_label, vehicle_note, valid_from, valid_to. Returns one result per item."""
    results, seen = [], set()
    for it in items:
        raw = it["plate"].strip()
        norm = normalise(raw)
        if not (MIN_LEN <= len(norm) <= MAX_LEN):
            results.append({"plate": raw, "status": "invalid", "reason": f"needs {MIN_LEN}-{MAX_LEN} letters or digits"})
            continue
        if it.get("valid_from") and it.get("valid_to") and it["valid_to"] < it["valid_from"]:
            results.append({"plate": raw, "status": "invalid", "reason": "valid_to is before valid_from"})
            continue
        country = classify(norm).country
        if norm in seen:
            results.append({"plate": raw, "status": "already_approved", "reason": "listed twice in this batch", "country": country})
            continue
        seen.add(norm)
        existing = s.scalars(select(ApprovedPlate).where(ApprovedPlate.plate_norm == norm)
                             .order_by(ApprovedPlate.is_active.desc(), ApprovedPlate.id.desc())).first()
        fields = {k: it.get(k) for k in ("owner_label", "vehicle_note", "valid_from", "valid_to")}
        if existing and existing.is_active:
            results.append({"plate": raw, "status": "already_approved", "id": existing.id, "country": country})
        elif existing:   # was deactivated before: bring it back, keep its history
            before = _snap(existing)
            existing.is_active, existing.plate_raw = True, raw
            for k, v in fields.items():
                setattr(existing, k, v)
            s.flush(); _audit(s, existing, "update", before, _snap(existing), actor)
            results.append({"plate": raw, "status": "reactivated", "id": existing.id, "country": country})
        else:
            p = ApprovedPlate(plate_raw=raw, plate_norm=norm, source="manual", **fields)
            s.add(p); s.flush(); _audit(s, p, "create", None, _snap(p), actor)
            results.append({"plate": raw, "status": "added", "id": p.id, "country": country})
    return results


def update_plate(s: Session, plate_id: int, fields: dict, actor: str | None = None) -> ApprovedPlate | None:
    p = s.get(ApprovedPlate, plate_id)
    if p is None:
        return None
    before = _snap(p)
    for k, v in fields.items():
        setattr(p, k, v)
    s.flush(); _audit(s, p, "update", before, _snap(p), actor)
    return p


def deactivate(s: Session, plate_id: int, actor: str | None = None) -> ApprovedPlate | None:
    p = s.get(ApprovedPlate, plate_id)
    if p is None:
        return None
    if p.is_active:
        before = _snap(p); p.is_active = False; s.flush(); _audit(s, p, "deactivate", before, _snap(p), actor)
    return p


def list_plates(s: Session, query: str | None, active_only: bool, day: date, page: int, size: int):
    stmt = select(ApprovedPlate)
    if active_only:
        stmt = stmt.where(ApprovedPlate.is_active.is_(True))
    if query:
        q = normalise(query)
        stmt = stmt.where(or_(ApprovedPlate.plate_norm.contains(q), ApprovedPlate.owner_label.ilike(f"%{query}%")))
    total = s.scalar(select(func.count()).select_from(stmt.subquery())) or 0
    rows = s.scalars(stmt.order_by(ApprovedPlate.plate_norm).offset((page - 1) * size).limit(size)).all()
    return rows, total


def active_index(s: Session, day: date) -> ApprovedIndex:
    """Plates approved on `day` (active, and inside their valid_from..valid_to window if they have one)."""
    rows = s.scalars(select(ApprovedPlate).where(ApprovedPlate.is_active.is_(True))).all()
    return ApprovedIndex({p.id: p.plate_norm for p in rows if is_active_on(p, day)})
