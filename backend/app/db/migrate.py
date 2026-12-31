"""Alembic-compatible asynchronous database migration runner."""

from __future__ import annotations

import asyncio
from pathlib import Path

from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from app.core.config import get_settings

MIGRATIONS = Path(__file__).resolve().parents[1] / "migrations"


async def upgrade() -> None:
    settings = get_settings()
    engine = create_async_engine(settings.database_url, pool_pre_ping=True, connect_args={"timeout": 10})
    try:
        async with engine.begin() as connection:
            await connection.execute(text("""
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version VARCHAR(32) PRIMARY KEY,
                    applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
            """))
            for migration in sorted(MIGRATIONS.glob("*.sql")):
                version = migration.stem
                applied = await connection.execute(text("SELECT 1 FROM schema_migrations WHERE version=:version"), {"version": version})
                if applied.scalar_one_or_none():
                    continue
                sql = migration.read_text(encoding="utf-8")
                for statement in sql.split(";"):
                    if statement.strip():
                        await connection.execute(text(statement))
                await connection.execute(text("INSERT INTO schema_migrations(version) VALUES (:version)"), {"version": version})
    finally:
        await engine.dispose()


if __name__ == "__main__":
    asyncio.run(upgrade())
