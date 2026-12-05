import os
import re
import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

HERE = os.path.dirname(os.path.abspath(__file__))
HANDBOOK_TXT = os.path.join(HERE, "campus_handbook.txt")
HANDBOOK_PDF = os.path.join(HERE, "campus_handbook.pdf")

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RRF_C = 60
CANDIDATES = 10

# Very common words. Removing them stops BM25 from matching on "the", "is", ...
STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "am",
    "of", "to", "in", "on", "at", "for", "and", "or", "if", "it", "its",
    "do", "does", "did", "i", "my", "me", "we", "you", "your",
    "what", "which", "who", "how", "when", "where", "why", "can", "will",
    "by", "with", "as", "that", "this", "from", "has", "have", "had",
}


# ---------------------------------------------------------------------------
# Stage 1a: load and chunk the handbook
# ---------------------------------------------------------------------------
def load_handbook_text():
    """Read campus_handbook.txt (or campus_handbook.pdf if there is no .txt)."""
    if os.path.exists(HANDBOOK_TXT):
        with open(HANDBOOK_TXT, "r", encoding="utf-8") as f:
            return f.read()
    if os.path.exists(HANDBOOK_PDF):
        from pypdf import PdfReader  # only needed for the PDF case

        reader = PdfReader(HANDBOOK_PDF)
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    raise FileNotFoundError(
        "Put your handbook next to retriever.py as campus_handbook.txt (or .pdf)"
    )


def make_chunks(text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    return splitter.split_text(text)

def tokenize(text):
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w for w in words if w not in STOPWORDS]


# ---------------------------------------------------------------------------
# Stage 2: Reciprocal Rank Fusion
#   score(chunk) = sum over lists of 1 / (c + rank)      (rank starts at 1)
#   A chunk that is missing from a list gets nothing from that list.
# ---------------------------------------------------------------------------
def rrf_fuse(rankings, k=3, c=RRF_C):
    """rankings = list of ranked ID lists (best first). Returns the top-k IDs."""
    scores = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (c + rank)
    best_first = sorted(scores, key=lambda cid: scores[cid], reverse=True)
    return best_first[:k]

CHUNKS = make_chunks(load_handbook_text())
CHUNK_IDS = [f"chunk_{i}" for i in range(len(CHUNKS))]
CHUNK_BY_ID = dict(zip(CHUNK_IDS, CHUNKS))

_embedder = SentenceTransformer(EMBED_MODEL)
_embeddings = _embedder.encode(CHUNKS, normalize_embeddings=True).tolist()

_chroma = chromadb.Client()
_collection = _chroma.get_or_create_collection(
    name="campus_handbook", metadata={"hnsw:space": "cosine"}
)
if _collection.count() == 0:
    _collection.add(ids=CHUNK_IDS, documents=CHUNKS, embeddings=_embeddings)

_bm25 = BM25Okapi([tokenize(chunk) for chunk in CHUNKS])

def _keyword_ranking(query, n):
    scores = _bm25.get_scores(tokenize(query))
    order = sorted(range(len(CHUNKS)), key=lambda i: scores[i], reverse=True)
    return [CHUNK_IDS[i] for i in order[:n] if scores[i] > 0]


def _semantic_ranking(query, n):
    q_emb = _embedder.encode([query], normalize_embeddings=True).tolist()
    result = _collection.query(query_embeddings=q_emb, n_results=min(n, len(CHUNKS)))
    return result["ids"][0]


def _as_results(ids):
    return [{"id": cid, "text": CHUNK_BY_ID[cid]} for cid in ids]

def keyword_search(query, k=3):
    """BM25: matches exact words."""
    return _as_results(_keyword_ranking(query, k))


def semantic_search(query, k=3):
    """Embeddings + ChromaDB: matches meaning."""
    return _as_results(_semantic_ranking(query, k))


def hybrid_search(query, k=3):
    """Merge the keyword and semantic rankings with RRF."""
    keyword_ids = _keyword_ranking(query, CANDIDATES)
    semantic_ids = _semantic_ranking(query, CANDIDATES)
    return _as_results(rrf_fuse([keyword_ids, semantic_ids], k=k))


def search(query, mode, k=3):
    """Pick a search function by name (used by the backend)."""
    if mode == "keyword":
        return keyword_search(query, k)
    if mode == "semantic":
        return semantic_search(query, k)
    if mode == "hybrid":
        return hybrid_search(query, k)
    raise ValueError(f"unknown search mode: {mode}")

if __name__ == "__main__":
    print(f"Total chunks created: {len(CHUNKS)}")
    for cid in CHUNK_IDS[:3]:
        print(f"\n--- {cid} ({len(CHUNK_BY_ID[cid])} chars) ---")
        print(CHUNK_BY_ID[cid])
