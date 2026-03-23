import os
import json
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from dotenv import load_dotenv
from rag_pipeline import ResumeRAG

load_dotenv()

# Global RAG instance
rag_instance = None


# ── Lifespan replaces deprecated @app.on_event("startup") ──────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    global rag_instance
    resume_path = "resume.pdf"

    if not os.path.exists(resume_path):
        raise RuntimeError(f"Resume not found: {resume_path}")

    print("🚀 Initializing RAG system...")
    rag_instance = ResumeRAG(resume_path)
    print("✓ RAG system ready!")

    yield  # ← app runs here

    # Cleanup on shutdown (optional)
    rag_instance = None
    print("RAG system shut down.")
# ───────────────────────────────────────────────────────────────────────────


app = FastAPI(
    title="Resume RAG API",
    description="Query your resume using AI with local vector database",
    version="1.0.0",
    lifespan=lifespan      # ← pass lifespan here
)


# ── Pydantic models ─────────────────────────────────────────────────────────
class QueryRequest(BaseModel):
    question: str


class QueryResponse(BaseModel):
    answer: str
    sources: list[dict]
# ───────────────────────────────────────────────────────────────────────────


@app.get("/")
async def root():
    return {
        "app": "Resume RAG API",
        "version": "1.0.0",
        "endpoints": {
            "GET  /health":  "Check if API is healthy",
            "GET  /info":    "Get RAG system information",
            "POST /query":   "Query the resume (returns full answer)",
            "POST /stream":  "Stream query response token by token",
            "POST /reload":  "Rebuild vector database from resume"
        },
        "docs":   "/docs",
        "redoc":  "/redoc"
    }


@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "rag_ready": rag_instance is not None
    }


@app.get("/info")
async def get_info():
    if rag_instance is None:
        raise HTTPException(status_code=503, detail="RAG system not initialized")

    return {
        "chunks_loaded":   len(rag_instance.documents),
        "vectorstore_type": type(rag_instance.vectorstore).__name__,
        "embedding_model": "all-MiniLM-L6-v2",
        "llm_model":       "meta/llama-3.1-8b-instruct"
    }


@app.post("/query", response_model=QueryResponse)
async def query_resume(request: QueryRequest):
    """Returns the full answer at once (no streaming)"""
    if rag_instance is None:
        raise HTTPException(status_code=503, detail="RAG system not initialized")
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    try:
        result = rag_instance.query(request.question)   # ← uses .invoke() internally

        sources = [
            {
                "content": doc.page_content[:200],
                "source":  doc.metadata.get("source", "Unknown"),
                "page":    doc.metadata.get("page", None)
            }
            for doc in result["sources"]
        ]
        return QueryResponse(answer=result["answer"], sources=sources)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/stream")
async def stream_query(request: QueryRequest):
    """Streams the answer token by token"""
    if rag_instance is None:
        raise HTTPException(status_code=503, detail="RAG system not initialized")
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    async def generate():
        try:
            for chunk in rag_instance.stream_query(request.question):  # ← uses .stream() internally
                yield chunk.encode()
        except Exception as e:
            yield json.dumps({"error": str(e)}).encode()

    return StreamingResponse(generate(), media_type="text/plain")


@app.post("/reload")
async def reload_database():
    """Rebuild vector database from resume"""
    global rag_instance
    resume_path = "resume.pdf"

    if not os.path.exists(resume_path):
        raise HTTPException(status_code=400, detail=f"Resume not found: {resume_path}")

    try:
        print("\n🔄 Rebuilding vector database...")
        rag_instance = ResumeRAG(resume_path)
        print("✓ Database rebuilt!")
        return {
            "status":  "success",
            "message": "Vector database rebuilt",
            "chunks":  len(rag_instance.documents)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)