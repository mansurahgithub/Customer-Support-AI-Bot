from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import logging
import json
import os
from retrieval import BM25Retriever
from llm import generate_response

# Setup logging
os.makedirs("../logs", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler("../logs/app.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

app = FastAPI(title="AI Customer Support Response Generator", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load retriever at startup
retriever = BM25Retriever("../dataset/Complaint Dataset.csv")
logger.info(f"BM25 Retriever loaded with {len(retriever.documents)} policy documents")


class QueryRequest(BaseModel):
    complaint: str
    mode: str = "strict"  # "strict" | "friendly"
    top_k: int = 3


class QueryResponse(BaseModel):
    response: str
    mode: str
    retrieved_docs: list
    bm25_scores: list
    fallback: bool
    prompt_used: str
    parameters: dict


@app.get("/")
def root():
    return {"status": "ok", "message": "Customer Support AI Backend Running"}


@app.get("/policies")
def get_policies():
    return {"policies": retriever.documents}


@app.post("/generate", response_model=QueryResponse)
def generate(request: QueryRequest):
    complaint = request.complaint.strip()
    mode = request.mode.lower()
    top_k = max(1, min(request.top_k, 5))

    if not complaint:
        raise HTTPException(status_code=400, detail="Complaint cannot be empty")

    logger.info(f"Query: '{complaint}' | Mode: {mode}")

    # BM25 retrieval
    results = retriever.search(complaint, top_k=top_k)
    scores = [r["score"] for r in results]
    top_score = scores[0] if scores else 0

    logger.info(f"Retrieved {len(results)} docs | Top BM25 score: {top_score:.4f}")

    # Determine if fallback
    FALLBACK_THRESHOLD = 0.5
    fallback = top_score < FALLBACK_THRESHOLD

    # Generate response via LLM
    try:
        result = generate_response(
            complaint=complaint,
            retrieved_docs=results,
            mode=mode,
            fallback=fallback
        )
    except RuntimeError as e:
        logger.error(f"LLM configuration/auth error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

    logger.info(f"Mode: {mode} | Fallback: {fallback} | Temp: {result['parameters']['temperature']}")
    logger.info(f"Response generated successfully")

    return QueryResponse(
        response=result["response"],
        mode=mode,
        retrieved_docs=results,
        bm25_scores=scores,
        fallback=fallback,
        prompt_used=result["prompt_used"],
        parameters=result["parameters"]
    )


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "documents_loaded": len(retriever.documents),
        "categories": [d["category"] for d in retriever.documents]
    }
