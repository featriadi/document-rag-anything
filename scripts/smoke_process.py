"""Manual end-to-end smoke test: real RAGAnything, real model calls.

Guarded by SMOKE=1 so it never runs in CI. Needs real API creds in .env and a
sample document path passed as argv[1].

    SMOKE=1 .venv/bin/python scripts/smoke_process.py /path/to/sample.pdf
"""

import asyncio
import os
import sys
import uuid

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.config import get_settings
from app.service import RAGService


async def main() -> int:
    if os.environ.get("SMOKE") != "1":
        print("Refusing to run: set SMOKE=1 to enable the live smoke test.")
        return 2

    if len(sys.argv) < 2:
        print("usage: SMOKE=1 python scripts/smoke_process.py <file>")
        return 2

    path = sys.argv[1]
    if not os.path.exists(path):
        print(f"no such file: {path}")
        return 2

    settings = get_settings()
    service = RAGService(settings)
    await service.startup()
    try:
        print("health:", service.health())
        doc_id = uuid.uuid4().hex
        print(f"processing {path} as {doc_id} ...")
        await service.process(path, doc_id)
        print("status:", await service.status(doc_id))
        answer = await service.query("Summarize the document in one sentence.")
        print("answer:", answer)
    finally:
        await service.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
