"""Decide what to do with a plate reading. Pure function: no camera, no database."""
from __future__ import annotations

from dataclasses import dataclass, field

from app.core.plate.matcher import ApprovedIndex
from app.core.plate.rules import classify, normalise


@dataclass(frozen=True)
class PlatePolicy:
    approve_min_confidence: float = 0.80      # auto-approve only when the read is this sure
    unreadable_below: float = 0.40            # below this the read is not trusted at all
    near_max_cost: float = 1.0                # list plates this close to the read go to review
    max_corrections: int = 2                  # position fixes allowed when classifying
    approve_after_correction: bool = False    # a fixed read goes to review, never straight to APPROVED
    version: str = "plate-policy-v1"


@dataclass(frozen=True)
class Reading:
    text: str
    confidence: float                         # 0..1, how sure the reader is
    det_confidence: float | None = None


@dataclass
class PlateDecision:
    outcome: str                              # APPROVED | REVIEW | NOT_APPROVED | NO_PLATE | UNREADABLE
    reason: str
    country: str = "UNKNOWN"
    rule_id: str | None = None
    normalised: str | None = None
    matched_plate_id: int | None = None
    match_cost: float | None = None
    corrections: tuple = ()
    candidates: list = field(default_factory=list)   # [{plate_id, plate, cost}]
    policy_version: str = ""


def decide(reading: Reading | None, index: ApprovedIndex, policy: PlatePolicy = PlatePolicy()) -> PlateDecision:
    v = policy.version
    if reading is None:
        return PlateDecision("NO_PLATE", "NO_PLATE_FOUND", policy_version=v)
    norm = normalise(reading.text)
    if len(norm) < 4 or reading.confidence < policy.unreadable_below:
        return PlateDecision("UNREADABLE", "READ_TOO_UNSURE", normalised=norm or None, policy_version=v)
    cls = classify(norm, policy.max_corrections)
    base = dict(country=cls.country, rule_id=cls.rule_id, normalised=cls.text, corrections=cls.corrections, policy_version=v)
    exact = index.exact(cls.text)
    if exact:
        base.update(matched_plate_id=exact.plate_id, match_cost=0.0)
        if cls.corrections and not policy.approve_after_correction:
            return PlateDecision("REVIEW", "MATCH_AFTER_CORRECTION", **base)
        if reading.confidence < policy.approve_min_confidence:
            return PlateDecision("REVIEW", "LOW_CONFIDENCE", **base)
        return PlateDecision("APPROVED", "EXACT_MATCH", **base)
    near = index.near(cls.text, policy.near_max_cost)
    if near:
        cands = [{"plate_id": m.plate_id, "plate": m.plate_norm, "cost": m.cost} for m in near]
        return PlateDecision("REVIEW", "NEAR_MATCH", matched_plate_id=near[0].plate_id, match_cost=near[0].cost,
                             candidates=cands, **base)
    reason = "NOT_IN_LIST" if cls.country in ("ZW", "IN") else ("OTHER_COUNTRY_NOT_IN_LIST" if cls.country == "OTHER" else "UNKNOWN_FORMAT_NOT_IN_LIST")
    return PlateDecision("NOT_APPROVED", reason, **base)
