"""plate_event.reason_code: why the decision was made

Revision ID: 8d2e3f4a5b6c
Revises: 7c1d2e3f4a5b
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = '8d2e3f4a5b6c'
down_revision: Union[str, Sequence[str], None] = '7c1d2e3f4a5b'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    with op.batch_alter_table('plate_event') as b:
        b.add_column(sa.Column('reason_code', sa.String(length=40), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table('plate_event') as b:
        b.drop_column('reason_code')
