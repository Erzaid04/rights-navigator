"""
Rights Navigator — MVP backend.

Two demo flows, both RAG over data/corpus.json:
  POST /api/explain     -> plain-language explanation of a rights question, with citations
  POST /api/draft-rti   -> a ready-to-submit RTI application

Run:
    uvicorn app.main:app --reload --port 8000

Then open frontend/index.html (or GET / once static mounting is set up).
"""

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app.retriever import get_retriever
from app.generator import generate, GenerationError
from app.prompts import (
    build_context_block,
    EXPLAIN_SYSTEM_PROMPT,
    EXPLAIN_USER_TEMPLATE,
    RTI_SYSTEM_PROMPT,
    RTI_USER_TEMPLATE,
)

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"

app = FastAPI(title="Rights Navigator")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # fine for a hackathon demo; tighten before anything real
    allow_methods=["*"],
    allow_headers=["*"],
)


class ExplainRequest(BaseModel):
    query: str


class RTIDraftRequest(BaseModel):
    query: str
    applicant_name: str = "[Your Name]"
    applicant_address: str = "[Your Address]"
    department: str = "[Public Authority / Department Name]"


@app.get("/")
def serve_frontend():
    return FileResponse(FRONTEND_DIR / "index.html")


app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.post("/api/explain")
def explain(req: ExplainRequest):
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="query cannot be empty")

    retriever = get_retriever()
    chunks = retriever.search(req.query, top_k=4)
    context = build_context_block(chunks)

    user_prompt = EXPLAIN_USER_TEMPLATE.format(context=context, query=req.query)

    try:
        answer = generate(EXPLAIN_SYSTEM_PROMPT, user_prompt)
    except GenerationError as e:
        raise HTTPException(status_code=503, detail=str(e))

    return {
        "answer": answer,
        "sources": [
            {"title": c["title"], "source": c["source"], "score": round(c["score"], 3)}
            for c in chunks
        ],
    }


@app.post("/api/draft-rti")
def draft_rti(req: RTIDraftRequest):
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="query cannot be empty")

    retriever = get_retriever()
    chunks = retriever.search(req.query, top_k=4)
    context = build_context_block(chunks)

    user_prompt = RTI_USER_TEMPLATE.format(
        context=context,
        applicant_name=req.applicant_name,
        applicant_address=req.applicant_address,
        department=req.department,
        query=req.query,
    )

    try:
        draft = generate(RTI_SYSTEM_PROMPT, user_prompt)
    except GenerationError as e:
        raise HTTPException(status_code=503, detail=str(e))

    return {
        "draft": draft,
        "sources": [
            {"title": c["title"], "source": c["source"], "score": round(c["score"], 3)}
            for c in chunks
        ],
    }
