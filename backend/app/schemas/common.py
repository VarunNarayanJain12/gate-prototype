"""Shared field types."""
from datetime import datetime, timezone
from typing import Annotated

from pydantic import AfterValidator

# SQLite drops the time zone, so a stored UTC time comes back unmarked and a browser would read it as local time.
UtcTime = Annotated[datetime, AfterValidator(lambda t: t if t.tzinfo else t.replace(tzinfo=timezone.utc))]
