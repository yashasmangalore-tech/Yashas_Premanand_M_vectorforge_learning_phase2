"""
backend.py  -  Stage 3: the RAG backend (FastAPI + a hosted LLM)

Nothing is ever downloaded by this file: the LLM runs on a provider's server and
we only send it HTTP requests. (retriever.py separately uses the small
all-MiniLM-L6-v2 embedding model for search, which is downloaded once.)

Endpoints
  GET  /       health check
  POST /ask    {"query": "...", "search_mode": "keyword|semantic|hybrid|none"}

Flow of /ask
  1. If search_mode is not "none": retrieve the top-3 chunks (retriever.py).
  2. Put the chunks (with their Chunk IDs) into a strict prompt.
  3. Send it to the LLM.
  4. Return the answer + the chunks that were used.

Choose the LLM with environment variables (PowerShell syntax):

  LLM_MODE=openai  (default) Any hosted provider with an OpenAI-style API:
                   Groq, Google Gemini, Cerebras, OpenRouter, ...
      LLM_API_KEY            your key for that provider        (required)
      LLM_BASE_URL           provider's base URL     (default: Groq)
      LLM_MODEL              model name              (default: llama-3.1-8b-instant)
      LLM_MAX_TOKENS         answer length limit     (default: 1024)
      LLM_TEMPERATURE        randomness              (default: 0.1)
      LLM_REASONING_EFFORT   optional; for "thinking" models, e.g. low / minimal

  LLM_MODE=api     Hugging Face Inference API (needs HF_TOKEN + HF credits)
      HF_TOKEN, HF_MODEL

Examples:
  # Groq
  $env:LLM_API_KEY = "your_groq_key"
  uvicorn backend:app --reload

  # Google Gemini
  $env:LLM_API_KEY  = "your_gemini_key"
  $env:LLM_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
  $env:LLM_MODEL    = "gemini-3.1-flash-lite"
  uvicorn backend:app --reload

Environment variables are read when the server starts, so after changing one,
stop uvicorn (Ctrl+C) and start it again. Then open http://localhost:8000/docs
"""

import os
from typing import List, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

import retriever

LLM_MODE = os.environ.get("LLM_MODE", "openai").lower()       # "openai" or "api"

# Settings for LLM_MODE=openai (defaults are for Groq)
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "https://api.groq.com/openai/v1")
LLM_API_KEY = os.environ.get("LLM_API_KEY")
LLM_MODEL = os.environ.get("LLM_MODEL", "llama-3.1-8b-instant")
LLM_MAX_TOKENS = int(os.environ.get("LLM_MAX_TOKENS", "1024"))
LLM_TEMPERATURE = float(os.environ.get("LLM_TEMPERATURE", "0.1"))
LLM_REASONING_EFFORT = os.environ.get("LLM_REASONING_EFFORT")  # optional

# Settings for LLM_MODE=api (Hugging Face Inference API)
HF_MODEL = os.environ.get("HF_MODEL", "Qwen/Qwen2.5-7B-Instruct")

# The strict instruction from the assignment.
SYSTEM_PROMPT = (
    "You are CampusHelp AI. Answer the student's question using ONLY the provided "
    "context. Cite the Chunk ID(s) used. If the answer is not in the context, reply: "
    "'I could not find this information in the campus handbook.'"
)

app = FastAPI(title="CampusHelp AI")


# ---------------------------------------------------------------------------
# Request / response shapes (FastAPI uses these to validate input and to build
# the /docs page)
# ---------------------------------------------------------------------------
class AskRequest(BaseModel):
    query: str
    search_mode: Literal["keyword", "semantic", "hybrid", "none"] = "hybrid"


class Source(BaseModel):
    id: str
    text: str


class AskResponse(BaseModel):
    answer: str
    sources: List[Source]


# ---------------------------------------------------------------------------
# LLM option 1 (default): any hosted provider with an OpenAI-style API.
# Plain HTTP with the "requests" library, nothing to download.
# ---------------------------------------------------------------------------
def openai_chat(messages):
    import requests

    if not LLM_API_KEY:
        raise HTTPException(
            status_code=500,
            detail="LLM_API_KEY is not set. In PowerShell run: $env:LLM_API_KEY = 'your_key'",
        )
    url = LLM_BASE_URL.rstrip("/") + "/chat/completions"
    payload = {
        "model": LLM_MODEL,
        "messages": messages,
        "max_tokens": LLM_MAX_TOKENS,
        "temperature": LLM_TEMPERATURE,
    }
    if LLM_REASONING_EFFORT:
        payload["reasoning_effort"] = LLM_REASONING_EFFORT

    response = requests.post(
        url, headers={"Authorization": f"Bearer {LLM_API_KEY}"}, json=payload, timeout=90
    )
    if response.status_code != 200:
        raise RuntimeError(f"{response.status_code}: {response.text[:300]}")

    try:
        content = response.json()["choices"][0]["message"].get("content")
    except (KeyError, IndexError, ValueError):
        raise RuntimeError(f"unexpected response from provider: {response.text[:300]}")
    if not content or not content.strip():
        raise RuntimeError(
            "the model returned no text (a 'thinking' model may have used up all "
            "its tokens). Try a larger LLM_MAX_TOKENS or set LLM_REASONING_EFFORT=low."
        )
    return content.strip()


# ---------------------------------------------------------------------------
# LLM option 2: Hugging Face Inference API (needs HF credits)
# ---------------------------------------------------------------------------
def api_chat(messages):
    from huggingface_hub import InferenceClient

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise HTTPException(
            status_code=500,
            detail="HF_TOKEN is not set. In PowerShell run: $env:HF_TOKEN = 'hf_...'",
        )
    client = InferenceClient(model=HF_MODEL, token=token)
    response = client.chat_completion(messages=messages, max_tokens=400, temperature=0.1)
    return response.choices[0].message.content.strip()


def run_llm(messages):
    if LLM_MODE == "openai":
        return openai_chat(messages)
    if LLM_MODE == "api":
        return api_chat(messages)
    raise HTTPException(
        status_code=500, detail=f"Unknown LLM_MODE '{LLM_MODE}'. Use 'openai' or 'api'."
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def build_context(chunks):
    """Turn the retrieved chunks into text the model can read."""
    if not chunks:
        return "(no relevant passages were found in the handbook)"
    parts = [f"[Chunk ID: {c['id']}]\n{c['text']}" for c in chunks]
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/")
def health():
    model = HF_MODEL if LLM_MODE == "api" else LLM_MODEL
    return {
        "status": "ok",
        "llm_mode": LLM_MODE,
        "model": model,
        "chunks_indexed": len(retriever.CHUNKS),
    }


# A normal "def" (not async) is deliberate: FastAPI runs it in a worker thread,
# so the slow LLM call does not block the whole server.
@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    query = req.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="query must not be empty")

    if req.search_mode == "none":
        # Plain LLM, no retrieval and no grounding: this is the baseline
        # you compare RAG against.
        chunks = []
        messages = [{"role": "user", "content": query}]
    else:
        chunks = retriever.search(query, req.search_mode, k=3)
        user_message = (
            f"Context:\n{build_context(chunks)}\n\n"
            f"Student question: {query}\n\n"
            "Answer using only the context above and cite the Chunk ID(s)."
        )
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ]

    try:
        answer = run_llm(messages)
    except HTTPException:
        raise
    except Exception as e:  # network error, bad key, model unavailable, ...
        raise HTTPException(status_code=502, detail=f"LLM request failed: {e}")

    return AskResponse(
        answer=answer,
        sources=[Source(id=c["id"], text=c["text"]) for c in chunks],
    )
