"""MySQL 8 / Neo4j 5 tests. Skipped unless the servers are reachable with credentials
from the developer's real environment (MEMCOMP_LIVE_MYSQL=1 / MEMCOMP_LIVE_NEO4J=1)."""
import os

import pytest

from memcomp.config import Settings

LIVE_ENV = {k: v for k, v in os.environ.items() if k.startswith(("MYSQL_", "NEO4J_"))}


@pytest.mark.mysql
@pytest.mark.skipif(os.environ.get("MEMCOMP_LIVE_MYSQL") != "1", reason="set MEMCOMP_LIVE_MYSQL=1 with a running MySQL")
def test_mysql_schema_and_triggers(tok):
    from sqlalchemy import text
    from sqlalchemy.exc import DatabaseError

    from memcomp.db.engine import connect, init_db
    from memcomp.repository import Repository

    s = Settings(db_backend="mysql", **{k.lower(): v for k, v in LIVE_ENV.items() if k.startswith("MYSQL_")})
    db = connect(s)
    assert db.backend == "mysql" and not db.fell_back
    init_db(db)
    repo = Repository(db, tok)
    sess = repo.create_session("mysql-live")
    ep = repo.record_episode(sess.session_id, "user", "mysql immutability check")
    with pytest.raises(DatabaseError):
        with db.engine.begin() as c:
            c.execute(text(f"UPDATE episodes SET content='x' WHERE episode_id='{ep.episode_id}'"))


@pytest.mark.neo4j
@pytest.mark.skipif(os.environ.get("MEMCOMP_LIVE_NEO4J") != "1", reason="set MEMCOMP_LIVE_NEO4J=1 with a running Neo4j")
def test_neo4j_projection(repo):
    from memcomp.graph import Neo4jGraphStore
    from tests.test_graph import build

    s = Settings(**{k.lower(): v for k, v in LIVE_ENV.items() if k.startswith("NEO4J_")})
    g = Neo4jGraphStore(s.neo4j_uri, s.neo4j_user, s.neo4j_password.get_secret_value())
    v, _ = build(repo)
    try:
        repo.finalize_version(v.version_id, [g])
        assert g.has(v.version_id)
    finally:
        g.drop(v.version_id)  # derived test data: never leave it in the developer's Neo4j
        g.close()
