# CampusHelp AI

A RAG chatbot that answers questions only from a college rulebook.

- `retriever.py`: chunking, ChromaDB (semantic) + BM25 (keyword) indexes, hybrid search with RRF
- `compare_search.py`: runs the Stage 2 comparison experiment (keyword vs semantic vs hybrid)
- `backend.py`: FastAPI `/ask` endpoint + a hosted LLM (OpenAI-compatible API)
- `app.py`: Streamlit frontend
- `test_llm.py`: checks your LLM key, URL and model before starting the backend
- `campus_handbook.txt` or `campus_handbook.pdf`: the knowledge base
- `lab_log.md`: observations and analysis

## Setup

```powershell
python -m venv venv --system-site-packages     # reuses an existing PyTorch install
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

The embedding model (all-MiniLM-L6-v2, about 90 MB) is downloaded automatically
the first time `retriever.py` runs. No language model is downloaded: the LLM runs
on a provider's server.

## Choose an LLM

`backend.py` talks to any hosted provider with an OpenAI-style API. Set these in the
same PowerShell window that runs the backend (never put keys in code or git):

```powershell
# Google Gemini (free tier)
$env:LLM_API_KEY  = "your_key"
$env:LLM_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
$env:LLM_MODEL    = "gemini-3.1-flash-lite"

# Groq (the default if LLM_BASE_URL and LLM_MODEL are not set)
$env:LLM_API_KEY  = "your_groq_key"
```

Optional: `LLM_MAX_TOKENS` (default 1024), `LLM_TEMPERATURE` (default 0.1),
`LLM_REASONING_EFFORT` (for thinking models, e.g. `low`).

Check the settings first:

```powershell
python test_llm.py
```

A Hugging Face Inference API mode also exists (`$env:LLM_MODE = "api"`, with `HF_TOKEN`
and `HF_MODEL`), but it needs Hugging Face inference credits.

## Run

```powershell
python retriever.py            # Stage 1: prints the number of chunks
python compare_search.py       # Stage 2: keyword vs semantic vs hybrid

uvicorn backend:app --reload   # Stage 3: terminal 1, API docs at http://localhost:8000/docs
streamlit run app.py           # Stage 4: terminal 2 (activate the venv first)
```

Environment variables are read when the backend starts, so restart uvicorn after
changing one.

## Demo video

A screen recording of CampusHelp AI running (No RAG vs Hybrid comparison, retrieved sources panel, and an unanswerable question):

[Watch the demo on Google Drive](https://drive.google.com/file/d/1mX2ViqaVAxKgP8AvuI7Gmag2RBuRw3Kv/view?usp=sharing)
