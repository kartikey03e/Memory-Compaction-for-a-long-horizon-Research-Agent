"""Alembic environment. Uses a connection passed via ``config.attributes['connection']``
(see ``memcomp.db.engine.init_db``) or falls back to the configured database."""
from __future__ import annotations

from alembic import context

from memcomp.db.models import Base

target_metadata = Base.metadata
config = context.config


def _run(connection) -> None:  # noqa: ANN001
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        render_as_batch=connection.dialect.name == "sqlite",
        compare_type=True,
    )
    with context.begin_transaction():
        context.run_migrations()


conn = config.attributes.get("connection")
if conn is not None:
    _run(conn)
else:
    from memcomp.db.engine import connect

    db = connect()
    with db.engine.begin() as c:
        _run(c)
