"""
ZWM v1.1.0 A7.1 migration reconciliation — startup schema policy.

Startup must never create migrated tables (Alembic owns the schema). It only
reports an outdated/unmigrated database and creates the unmigrated legacy
system_settings table when missing. Uses throwaway SQLite files under tmp_path.
"""
import inspect as pyinspect
import logging

import pytest
from sqlalchemy import create_engine, inspect, text

import app.main as main
import app.models  # noqa: F401  (registers every model on Base.metadata)
from app.database import Base
from app.services import schema_guard


@pytest.fixture()
def engine(tmp_path):
    eng = create_engine(f"sqlite:///{tmp_path / 'startup.db'}")
    yield eng
    eng.dispose()


def _tables(eng):
    return set(inspect(eng).get_table_names())


def _stamp(eng, revision):
    with eng.begin() as c:
        c.execute(text("CREATE TABLE alembic_version (version_num VARCHAR(32) NOT NULL PRIMARY KEY)"))
        c.execute(text("INSERT INTO alembic_version VALUES (:r)"), {"r": revision})


def test_startup_code_no_longer_calls_create_all():
    source = pyinspect.getsource(main.init_db_and_seed)
    assert "create_all(" not in source and "prepare_schema(" in source


def test_expected_head_is_the_a71_batch_migration():
    assert schema_guard.expected_heads() == {"b8c9d0e1f2a3"}


def test_empty_database_gets_only_system_settings(engine, caplog):
    assert len(Base.metadata.tables) > 20                       # create_all would have made all of these
    with caplog.at_level(logging.ERROR, logger="app.services.schema_guard"):
        assert schema_guard.prepare_schema(engine) is False
    assert _tables(engine) == {"system_settings"}
    assert "DATABASE_NOT_MIGRATED" in caplog.text and "upgrade head" in caplog.text


def test_outdated_database_is_reported_and_left_alone(engine, caplog):
    _stamp(engine, "a7b8c9d0e1f2")
    with caplog.at_level(logging.ERROR, logger="app.services.schema_guard"):
        assert schema_guard.prepare_schema(engine) is False
    assert _tables(engine) == {"alembic_version", "system_settings"}
    assert "DATABASE_SCHEMA_OUTDATED" in caplog.text and "a7b8c9d0e1f2" in caplog.text and "b8c9d0e1f2a3" in caplog.text


def test_database_at_head_is_quiet(engine, caplog):
    _stamp(engine, "b8c9d0e1f2a3")
    with caplog.at_level(logging.ERROR, logger="app.services.schema_guard"):
        assert schema_guard.prepare_schema(engine) is True
    assert "DATABASE_" not in caplog.text


def test_existing_system_settings_is_never_altered(engine):
    from app.models.setting import SystemSetting
    SystemSetting.__table__.create(bind=engine)
    with engine.begin() as c:
        c.execute(text("INSERT INTO system_settings (id) VALUES (1)"))
    schema_guard.prepare_schema(engine)
    schema_guard.prepare_schema(engine)
    with engine.connect() as c:
        assert c.execute(text("SELECT count(*) FROM system_settings")).scalar() == 1
