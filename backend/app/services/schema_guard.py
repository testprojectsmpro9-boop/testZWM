"""
Startup schema policy (v1.1.0 Block A7.1 migration reconciliation).

Alembic is the only mechanism that creates or changes the database schema.
Application startup therefore never runs ``Base.metadata.create_all()``: that
silently created tables for new models in whatever database the server pointed
at (it created the A7.1 batch tables in a live database ahead of their migration).

At startup this module only
  * reports when the database is not at the latest Alembic revision (the server
    keeps running; the operator runs ``alembic -c migrations/alembic.ini upgrade head``),
  * creates ``system_settings`` if it is missing — the one legacy table that has
    no Alembic migration yet (checkfirst: an existing table is never altered).
"""
import logging
import os

from sqlalchemy import inspect, text

logger = logging.getLogger(__name__)

_MIGRATIONS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                               "migrations")
UPGRADE_HINT = "run: alembic -c migrations/alembic.ini upgrade head (from the backend directory)"


def expected_heads() -> set:
    from alembic.script import ScriptDirectory
    return set(ScriptDirectory(_MIGRATIONS_DIR).get_heads())


def current_revisions(engine) -> set:
    with engine.connect() as conn:
        if not inspect(conn).has_table("alembic_version"):
            return set()
        return {row[0] for row in conn.execute(text("SELECT version_num FROM alembic_version"))}


def check_schema_revision(engine) -> bool:
    """True when the database is at the latest migration; otherwise logs why not."""
    heads, current = expected_heads(), current_revisions(engine)
    if current == heads:
        return True
    if not current:
        logger.error("DATABASE_NOT_MIGRATED | the database has no Alembic revision; %s", UPGRADE_HINT)
    else:
        logger.error("DATABASE_SCHEMA_OUTDATED | revision %s, latest %s; %s",
                     ",".join(sorted(current)), ",".join(sorted(heads)), UPGRADE_HINT)
    return False


def prepare_schema(engine) -> bool:
    """Startup hook: check the revision and create only the unmigrated legacy table."""
    from app.models.setting import SystemSetting
    at_head = check_schema_revision(engine)
    SystemSetting.__table__.create(bind=engine, checkfirst=True)
    return at_head
