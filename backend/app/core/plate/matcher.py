"""Compare a read plate with the approved list. Distance counts a look-alike swap (0 vs O) as cheap."""
from __future__ import annotations

from dataclasses import dataclass

from app.core.plate.rules import CONFUSABLE_PAIRS

CONFUSABLE_COST = 0.3


def plate_distance(a: str, b: str) -> float:
    """Weighted Levenshtein: insert/delete/substitute cost 1, look-alike substitution 0.3."""
    if a == b:
        return 0.0
    prev = [float(j) for j in range(len(b) + 1)]
    for i, ca in enumerate(a, 1):
        cur = [float(i)]
        for j, cb in enumerate(b, 1):
            sub = 0.0 if ca == cb else (CONFUSABLE_COST if frozenset((ca, cb)) in CONFUSABLE_PAIRS else 1.0)
            cur.append(min(prev[j] + 1.0, cur[j - 1] + 1.0, prev[j - 1] + sub))
        prev = cur
    return round(prev[-1], 3)


@dataclass(frozen=True)
class PlateMatch:
    plate_id: int
    plate_norm: str
    cost: float


class ApprovedIndex:
    """In-memory view of the plates approved for a given day: {plate_id: normalised text}."""

    def __init__(self, plates: dict[int, str]):
        self._by_text = {t: i for i, t in plates.items()}
        self._plates = dict(plates)

    def __len__(self) -> int:
        return len(self._plates)

    def exact(self, text: str) -> PlateMatch | None:
        i = self._by_text.get(text)
        return PlateMatch(i, text, 0.0) if i is not None else None

    def near(self, text: str, max_cost: float = 1.0, limit: int = 3) -> list[PlateMatch]:
        """Approved plates within `max_cost` (exact match excluded), closest first."""
        out = []
        for i, t in self._plates.items():
            if t == text or abs(len(t) - len(text)) > max_cost:
                continue
            c = plate_distance(text, t)
            if c <= max_cost:
                out.append(PlateMatch(i, t, c))
        return sorted(out, key=lambda m: (m.cost, m.plate_norm))[:limit]
