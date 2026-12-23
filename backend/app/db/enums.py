"""Allowed string values. Stored as plain strings with CHECK constraints (portable to Postgres)."""

GATE_KINDS = ("face", "plate")
WORKER_STATUS = ("active", "inactive")
PHOTO_STATUS = ("accepted", "rejected")
FACE_OUTCOMES = ("PASS", "REVIEW", "DENY", "NO_FACE", "LOW_QUALITY")
PLATE_OUTCOMES = ("APPROVED", "REVIEW", "NOT_APPROVED", "NO_PLATE", "UNREADABLE")
LIVENESS = ("not_checked", "live", "spoof", "uncertain")
REVIEW_STATUS = ("none", "pending", "confirmed", "rejected")
COUNTRIES = ("ZW", "IN", "OTHER", "UNKNOWN")
PLATE_SOURCE = ("manual", "csv")
AUDIT_ACTIONS = ("create", "update", "deactivate", "import")
EVAL_KINDS = ("face", "plate")


def in_list(column: str, values: tuple[str, ...]) -> str:
    """SQL text for a CHECK constraint: column IN ('a','b')."""
    quoted = ", ".join(f"'{v}'" for v in values)
    return f"{column} IN ({quoted})"
