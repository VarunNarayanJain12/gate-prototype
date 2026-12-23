"""Decision policy: turns ranked candidates into PASS / REVIEW / DENY.

Rules (s1 = best worker's score, s2 = runner-up's score, margin = s1 - s2):
  s1 >= accept and margin >= min_margin  -> PASS
  s1 >= accept and margin <  min_margin  -> REVIEW (AMBIGUOUS: two workers look alike)
  review <= s1 < accept                  -> REVIEW (LOW_CONFIDENCE)
  s1 < review                            -> DENY   (NO_MATCH)
  no enrolled workers                    -> DENY   (NO_ENROLLED_WORKERS)
With only one enrolled worker there is no runner-up, so the margin rule is skipped.
"""
from __future__ import annotations

from dataclasses import dataclass

from app.core.face.matcher import WorkerScore


@dataclass(frozen=True)
class Thresholds:
    accept: float
    review: float
    min_margin: float

    def __post_init__(self):
        if not self.review <= self.accept:
            raise ValueError("review threshold must not be above accept threshold")


@dataclass(frozen=True)
class Decision:
    outcome: str  # PASS | REVIEW | DENY
    worker_id: int | None
    score: float | None
    second_score: float | None
    margin: float | None
    reason_code: str


class DecisionPolicy:
    def __init__(self, thresholds_by_model: dict[str, Thresholds], version: str):
        self.thresholds_by_model = thresholds_by_model
        self.version = version

    def thresholds_for(self, model_name: str) -> Thresholds:
        try:
            return self.thresholds_by_model[model_name]
        except KeyError:
            raise KeyError(f"no thresholds configured for model {model_name!r}") from None

    def decide(self, candidates: list[WorkerScore], model_name: str) -> Decision:
        t = self.thresholds_for(model_name)
        if not candidates:
            return Decision("DENY", None, None, None, None, "NO_ENROLLED_WORKERS")
        best = candidates[0]
        second = candidates[1].score if len(candidates) > 1 else None
        margin = best.score - second if second is not None else best.score

        if best.score >= t.accept:
            if second is not None and margin < t.min_margin:
                return Decision("REVIEW", best.worker_id, best.score, second, margin, "AMBIGUOUS")
            return Decision("PASS", best.worker_id, best.score, second, margin, "MATCH")
        if best.score >= t.review:
            return Decision("REVIEW", best.worker_id, best.score, second, margin, "LOW_CONFIDENCE")
        return Decision("DENY", None, best.score, second, margin, "NO_MATCH")
