"""allow country IN (India) on plate events

Revision ID: 7c1d2e3f4a5b
Revises: 49b1ea92df28
Create Date: 2026-12-23 09:00:00

"""
from typing import Sequence, Union

from alembic import op

revision: str = '7c1d2e3f4a5b'
down_revision: Union[str, Sequence[str], None] = '49b1ea92df28'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

OLD = "country IN ('ZW', 'OTHER', 'UNKNOWN')"
NEW = "country IN ('ZW', 'IN', 'OTHER', 'UNKNOWN')"


def upgrade() -> None:
    with op.batch_alter_table('plate_event', recreate='always') as b:
        b.drop_constraint(op.f('ck_plate_event_country'), type_='check')
        b.create_check_constraint(op.f('ck_plate_event_country'), NEW)


def downgrade() -> None:
    op.execute("UPDATE plate_event SET country = 'OTHER' WHERE country = 'IN'")
    with op.batch_alter_table('plate_event', recreate='always') as b:
        b.drop_constraint(op.f('ck_plate_event_country'), type_='check')
        b.create_check_constraint(op.f('ck_plate_event_country'), OLD)
