"""Plate text rules: normalise, fix OCR confusions by position, and classify the country.

Countries for the prototype: ZW (Zimbabwe) and IN (India). A readable plate in another shape is OTHER.
Formats (sources: Wikipedia "Vehicle registration plates of Zimbabwe" and "...of India"):
  ZW current   3 letters + 4 digits            ABC 1234
  ZW legacy    6 digits + 1 letter (1971-2006) 123-456A     (less certain)
  ZW military  3 digits + 2 letters + 2 digits 123 AB 81    (less certain)
  IN standard  state(2 letters, valid code) + district(1-2 digits) + series(0-3 letters) + number(4 digits)
  IN BH        2 digits (year) + BH + 4 digits + 1-2 letters
OCR often confuses 0/O, 1/I, 5/S, 8/B ... so when the text fits a format except for such a character in the
wrong kind of slot, we fix it and remember how many fixes were needed (more fixes = less trust).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

INDIA_STATE_CODES = frozenset(
    "AN AP AR AS BR CG CH DD DL GA GJ HP HR JH JK KA KL LA LD MH ML MN MP MZ NL OD PB PY RJ SK TG TN TR UK UP WB "
    "UA OR DN TS".split())  # last four are former codes still valid on older vehicles

DIGIT_TO_LETTER = {"0": "O", "1": "I", "2": "Z", "4": "A", "5": "S", "6": "G", "7": "T", "8": "B"}
LETTER_TO_DIGIT = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "Z": "2", "S": "5", "B": "8", "G": "6", "T": "7", "A": "4"}
CONFUSABLE_PAIRS = frozenset(
    {frozenset(p) for p in [("0", "O"), ("0", "Q"), ("0", "D"), ("1", "I"), ("1", "L"), ("2", "Z"), ("5", "S"),
                            ("8", "B"), ("6", "G"), ("7", "T"), ("4", "A"), ("U", "V"), ("M", "N")]})


def normalise(text: str | None) -> str:
    """Uppercase and keep only letters and digits: 'ab-c 1234' -> 'ABC1234'."""
    return re.sub(r"[^A-Z0-9]", "", (text or "").upper())


@dataclass(frozen=True)
class Classification:
    country: str                 # ZW | IN | OTHER | UNKNOWN
    rule_id: str | None
    text: str                    # canonical text (after position fixes)
    corrections: tuple = ()      # ((index, from, to), ...)

    @property
    def cost(self) -> int:
        return len(self.corrections)


def _fit(text: str, slots: list[str]) -> tuple[str, tuple] | None:
    """Try to make `text` fit `slots`. A slot is 'L' (letter), 'D' (digit) or a literal capital letter."""
    if len(text) != len(slots):
        return None
    out, fixes = [], []
    for i, (ch, slot) in enumerate(zip(text, slots)):
        want = ch
        if slot == "L":
            if not ch.isalpha():
                want = DIGIT_TO_LETTER.get(ch)
        elif slot == "D":
            if not ch.isdigit():
                want = LETTER_TO_DIGIT.get(ch)
        else:  # literal
            if ch != slot:
                want = slot if DIGIT_TO_LETTER.get(ch) == slot else None
        if want is None:
            return None
        if want != ch:
            fixes.append((i, ch, want))
        out.append(want)
    return "".join(out), tuple(fixes)


def _rules():
    yield "ZW_CURRENT", "ZW", list("LLLDDDD")
    yield "ZW_LEGACY_PRIVATE", "ZW", list("DDDDDDL")
    yield "ZW_MILITARY", "ZW", list("DDDLLDD")
    for d in (1, 2):
        for k in (0, 1, 2, 3):
            yield f"IN_STANDARD_{d}d{k}l", "IN", list("LL" + "D" * d + "L" * k + "DDDD")
    for tail in (1, 2):
        yield "IN_BH", "IN", list("DD") + ["B", "H"] + list("DDDD") + ["L"] * tail


def _district_ok(rule_id: str, canon: str) -> bool:
    """Indian district numbers start at 1 ('00' and '0' do not exist)."""
    if not rule_id.startswith("IN_STANDARD"):
        return True
    n = 1 if "_1d" in rule_id else 2
    return int(canon[2:2 + n]) >= 1


def _best_fits(t: str, max_corrections: int, extra: int = 0) -> list[Classification]:
    out: list[Classification] = []
    for rule_id, country, slots in _rules():
        fit = _fit(t, slots)
        if fit is None or len(fit[1]) + extra > max_corrections:
            continue
        canon, fixes = fit
        if rule_id.startswith("IN_STANDARD") and canon[:2] not in INDIA_STATE_CODES:
            continue
        if not _district_ok(rule_id, canon):
            continue
        out.append(Classification(country, rule_id, canon, tuple(fixes) + (("edge", "", ""),) * extra))
    return out


def classify(text: str, max_corrections: int = 2) -> Classification:
    """Pick the best fitting format. Fewest fixes wins; two countries tied -> UNKNOWN.
    If nothing fits, try dropping one stray edge character (counts as one correction)."""
    t = normalise(text)
    best = _best_fits(t, max_corrections)
    if not best and len(t) > 6:
        best = _best_fits(t[1:], max_corrections, 1) + _best_fits(t[:-1], max_corrections, 1)
    if best:
        lowest = min(c.cost for c in best)
        top = [c for c in best if c.cost == lowest]
        if len({c.country for c in top}) > 1 or len({c.text for c in top}) > 1:
            return Classification("UNKNOWN", None, t)
        return top[0]
    if 5 <= len(t) <= 10 and any(c.isalpha() for c in t) and any(c.isdigit() for c in t):
        return Classification("OTHER", None, t)
    return Classification("UNKNOWN", None, t)
