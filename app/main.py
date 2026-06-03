"""Minimal RAG service exposed over a FastAPI/console interface."""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app import llm, vectorstore
from app.config import get_settings

app = FastAPI(title="minrag", description="A minimal RAG system")


# --- Request/response models ---


class ChatRequest(BaseModel):
    message: str = Field(..., description="User message sent directly to the LLM.")


class ChatResponse(BaseModel):
    answer: str


class IngestRequest(BaseModel):
    texts: list[str] = Field(..., description="Text chunks to store in the vector DB.")


class IngestResponse(BaseModel):
    ids: list[str]


class QueryRequest(BaseModel):
    question: str = Field(..., description="Question answered using retrieved context.")
    top_k: int | None = Field(None, description="Override the number of chunks to retrieve.")


class QueryResponse(BaseModel):
    answer: str
    sources: list[dict]


# --- Endpoints ---


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    """Talk to the LLM directly, without retrieval."""
    answer = await llm.complete([{"role": "user", "content": request.message}])
    return ChatResponse(answer=answer)


@app.post("/documents", response_model=IngestResponse)
async def ingest(request: IngestRequest) -> IngestResponse:
    """Embed texts and write them into the vector DB."""
    if not request.texts:
        raise HTTPException(status_code=400, detail="No texts provided.")
    vectors = await llm.embed(request.texts)
    await vectorstore.ensure_collection(vector_size=len(vectors[0]))
    ids = await vectorstore.upsert(request.texts, vectors)
    return IngestResponse(ids=ids)


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest) -> QueryResponse:
    """Retrieve relevant context and let the LLM answer the question."""
    settings = get_settings()
    top_k = request.top_k or settings.top_k

    query_vector = (await llm.embed([request.question]))[0]
    try:
        sources = await vectorstore.search(query_vector, top_k=top_k)
    except Exception:
        # Collection does not exist yet (nothing ingested).
        sources = []

    context = "\n\n".join(f"- {s['text']}" for s in sources)
    prompt = (
        "Answer the question using only the context below. "
        "If the context is insufficient, say so.\n\n"
        f"Context:\n{context}\n\nQuestion: {request.question}"
    )
    answer = await llm.complete([{"role": "user", "content": prompt}])
    return QueryResponse(answer=answer, sources=sources)
