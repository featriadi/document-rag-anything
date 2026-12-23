"""Check that PostgreSQL has the extensions the Postgres storage backend needs.

Connects using POSTGRES_* from .env and reports whether `vector` (pgvector) and
`age` are available/installed, with actionable remediation.

    .venv/bin/python scripts/check_postgres.py
"""

import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import asyncpg

from app.config import get_settings

REQUIRED = {"vector": "PGVectorStorage"}
OPTIONAL = {"age": "PGGraphStorage (graph store)"}


async def check() -> int:
    s = get_settings()
    dsn = (
        f"postgresql://{s.postgres_user}:{s.postgres_password}"
        f"@{s.postgres_host}:{s.postgres_port}/{s.postgres_database}"
    )
    try:
        conn = await asyncpg.connect(dsn)
    except Exception as exc:  # noqa: BLE001 - surface any connection failure
        print(f"[x] cannot connect to {s.postgres_host}:{s.postgres_port}/{s.postgres_database}")
        print(f"    {type(exc).__name__}: {exc}")
        print("    - is PostgreSQL running? are POSTGRES_* in .env correct?")
        return 1

    try:
        rows = await conn.fetch(
            "SELECT name, installed_version FROM pg_available_extensions "
            "WHERE name = ANY($1::text[])",
            list(REQUIRED) + list(OPTIONAL),
        )
        found = {r["name"]: r["installed_version"] for r in rows}

        ok = True
        for name, purpose in REQUIRED.items():
            if name not in found:
                ok = False
                print(f"[x] {name} NOT available (needed by {purpose})")
                print(f"    install: sudo apt install postgresql-17-{name}")
            elif found[name] is None:
                ok = False
                print(f"[x] {name} available but NOT installed (needed by {purpose})")
                print(f"    run: CREATE EXTENSION {name};")
            else:
                print(f"[ok] {name} installed (v{found[name]}) — {purpose}")

        for name, purpose in OPTIONAL.items():
            if name in found and found[name] is not None:
                print(f"[ok] {name} installed (v{found[name]}) — {purpose}")
            else:
                print(f"[!] {name} missing — {purpose} unavailable; use the hybrid "
                      "layout (graph_storage=NetworkXStorage) or install AGE")

        return 0 if ok else 1
    finally:
        await conn.close()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(check()))
