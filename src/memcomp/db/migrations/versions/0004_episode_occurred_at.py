"""episode occurred_at

Revision ID: 0004
Revises: 0003
Create Date: 2026-11-06 21:34:05.324914

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import mysql

# revision identifiers, used by Alembic.
revision: str = '0004'
down_revision: Union[str, Sequence[str], None] = '0003'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Add the nullable source timestamp. Native ADD COLUMN (no batch table rebuild), so the
    write-once triggers on ``episodes`` are preserved and no existing row is rewritten."""
    op.add_column("episodes", sa.Column("occurred_at", sa.DateTime().with_variant(mysql.DATETIME(fsp=6), "mysql"),
                                        nullable=True))


def downgrade() -> None:
    """Refuse: dropping the column would rewrite immutable episodes."""
    raise RuntimeError("Downgrading below 0004 is disabled to protect research history.")
