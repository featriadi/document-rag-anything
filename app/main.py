"""FastAPI application entrypoint (Step 4)."""

from fastapi import FastAPI

app = FastAPI(title="RAG-Anything Backend")


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}
