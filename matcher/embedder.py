"""
embedder.py
-----------
Manages all embedding operations using the Google Gemini Embedding API.
Requires GEMINI_API_KEY in your .env file.

Model: models/gemini-embedding-001
  - 3072-dim embeddings
  - Asymmetric task types: RETRIEVAL_QUERY (JD) vs RETRIEVAL_DOCUMENT (resumes)
  - Disk cache: .cache/embeddings/ keyed by sha256(task_type + text)
    so warm runs skip all API calls entirely
"""

import os
import ssl
import hashlib
import numpy as np
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()

# Corporate proxy SSL workaround
os.environ.setdefault("CURL_CA_BUNDLE", "")
os.environ.setdefault("REQUESTS_CA_BUNDLE", "")
ssl._create_default_https_context = ssl._create_unverified_context

_api_key = os.environ.get("GEMINI_API_KEY")
if not _api_key:
    raise EnvironmentError(
        "GEMINI_API_KEY not set. Add it to your .env file: GEMINI_API_KEY=your_key_here"
    )
_client = genai.Client(api_key=_api_key)

GEMINI_MODEL = "models/gemini-embedding-001"
EMBEDDING_DIM = 3072
MAX_CHARS = 2000  # ~400 tokens — captures all signal; beyond this is boilerplate

# ---------------------------------------------------------------------------
# Disk cache
# ---------------------------------------------------------------------------

_CACHE_DIR = Path(__file__).parent.parent / ".cache" / "embeddings"
_CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _cache_key(text: str, task_type: str) -> str:
    return hashlib.sha256(f"{task_type}::{text}".encode("utf-8")).hexdigest()


def _cache_get(key: str) -> np.ndarray | None:
    path = _CACHE_DIR / f"{key}.npy"
    if path.exists():
        return np.load(str(path))
    return None


def _cache_set(key: str, vec: np.ndarray) -> None:
    np.save(str(_CACHE_DIR / f"{key}.npy"), vec)


def _normalise(vec: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def embed_text(text: str, task_type: str = "RETRIEVAL_DOCUMENT") -> np.ndarray:
    """
    Embed a single text string. Returns a 1D numpy array (3072-dim), L2-normalised.
    Cached to disk — repeated calls with the same text+task_type are instant.
    """
    if not text or not text.strip():
        return np.zeros(EMBEDDING_DIM, dtype=np.float32)

    truncated = text[:MAX_CHARS]
    key = _cache_key(truncated, task_type)
    cached = _cache_get(key)
    if cached is not None:
        return cached

    result = _client.models.embed_content(
        model=GEMINI_MODEL,
        contents=truncated,
        config=types.EmbedContentConfig(task_type=task_type),
    )
    vec = _normalise(np.array(result.embeddings[0].values, dtype=np.float32))
    _cache_set(key, vec)
    return vec


def embed_batch(texts: list, task_type: str = "RETRIEVAL_DOCUMENT") -> np.ndarray:
    """
    Embed a list of texts. Cache-hits resolved instantly; only uncached texts
    go to the API — chunked at 20 to stay within Gemini batch limits.
    Returns 2D array of shape (n_texts, 3072), each row L2-normalised.
    """
    if not texts:
        return np.zeros((0, EMBEDDING_DIM), dtype=np.float32)

    result_array = np.zeros((len(texts), EMBEDDING_DIM), dtype=np.float32)

    uncached_indices, uncached_texts = [], []
    for i, t in enumerate(texts):
        if not t or not t.strip():
            continue
        truncated = t[:MAX_CHARS]
        key = _cache_key(truncated, task_type)
        cached = _cache_get(key)
        if cached is not None:
            result_array[i] = cached
        else:
            uncached_indices.append(i)
            uncached_texts.append(truncated)

    CHUNK = 20
    for start in range(0, len(uncached_texts), CHUNK):
        chunk_texts   = uncached_texts[start:start + CHUNK]
        chunk_indices = uncached_indices[start:start + CHUNK]
        response = _client.models.embed_content(
            model=GEMINI_MODEL,
            contents=chunk_texts,
            config=types.EmbedContentConfig(task_type=task_type),
        )
        for pos, txt, emb in zip(chunk_indices, chunk_texts, response.embeddings):
            vec = _normalise(np.array(emb.values, dtype=np.float32))
            result_array[pos] = vec
            _cache_set(_cache_key(txt, task_type), vec)

    return result_array


def semantic_similarity(embedding_a: np.ndarray, embedding_b: np.ndarray) -> float:
    """Cosine similarity between two embeddings. Returns float in [0.0, 1.0]."""
    a = embedding_a.reshape(1, -1)
    b = embedding_b.reshape(1, -1)
    score = cosine_similarity(a, b)[0][0]
    return float(np.clip(score, 0.0, 1.0))


def section_weighted_embedding(sections: dict, weights: dict = None) -> np.ndarray:
    """
    Weighted average embedding from named resume/JD sections.
    Makes one API call per section (cached), then combines with weights.

    Default weights: skills 40%, experience 35%, summary 15%, education 10%.
    Falls back to full text if no sections found.
    """
    if weights is None:
        weights = {
            "skills":     0.40,
            "experience": 0.35,
            "summary":    0.15,
            "education":  0.10,
        }

    weighted_sum = None
    total_weight = 0.0

    for section_name, weight in weights.items():
        text = sections.get(section_name, "").strip()
        if not text:
            continue
        embedding = embed_text(text, task_type="RETRIEVAL_DOCUMENT")
        if weighted_sum is None:
            weighted_sum = weight * embedding
        else:
            weighted_sum += weight * embedding
        total_weight += weight

    if weighted_sum is None or total_weight == 0:
        return embed_text(sections.get("full", ""), task_type="RETRIEVAL_DOCUMENT")

    result = weighted_sum / total_weight
    norm = np.linalg.norm(result)
    if norm > 0:
        result = result / norm
    return result
