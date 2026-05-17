"""
Настройки stage_2: пути, Qdrant, URL эмбеддера/генерации, веса fusion.

Переопределение через переменные окружения (см. README_retrieval_ru.md).
"""
import os

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
DATASET_ROOT = os.getenv("DATASET_ROOT", "collected_dataset")

# ---------------------------------------------------------------------------
# Qdrant  (embedded local by default — no Docker / no separate binary)
# ---------------------------------------------------------------------------
# QDRANT_MODE:
#   local  — QdrantClient(path=...) or QdrantClient(":memory:")  [default]
#   server — QdrantClient(url=QDRANT_URL)
QDRANT_MODE = os.getenv("QDRANT_MODE", "local")
# Persistent local storage (shared across build_index / evaluate / demo).
# Set to ":memory:" for notebook-style ephemeral use (single process only).
QDRANT_STORAGE = os.getenv("QDRANT_STORAGE", os.path.join("stage_2", "qdrant_local"))
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "stickers_and_postcards")

# ---------------------------------------------------------------------------
# Embedding service  (Qwen3-VL-Embedding-8B via vLLM)
# ---------------------------------------------------------------------------
EMBED_URL = os.getenv("EMBED_URL", "http://localhost:8015/v1/embeddings")
EMBED_MODEL = os.getenv("EMBED_MODEL", "Qwen/Qwen3-VL-Embedding-8B")
EMBED_INSTRUCTION = os.getenv("EMBED_INSTRUCTION", "Represent the user's input.")
EMBED_TIMEOUT = int(os.getenv("EMBED_TIMEOUT", "60"))

# ---------------------------------------------------------------------------
# Reranker service  (Qwen3-VL-Reranker-8B via vLLM)
# ---------------------------------------------------------------------------
RERANK_URL = os.getenv("RERANK_URL", "http://localhost:8016/v1/rerank")
RERANK_MODEL = os.getenv("RERANK_MODEL", "Qwen/Qwen3-VL-Reranker-8B")
RERANK_TIMEOUT = int(os.getenv("RERANK_TIMEOUT", "120"))

# ---------------------------------------------------------------------------
# Image generation service  (OpenRouter)
# ---------------------------------------------------------------------------
# OpenRouter is OpenAI-compatible. Defaulting to a low-cost image model:
# Sourceful Riverflow V2 Fast Preview (~$0.03/image).
# Set OPENROUTER_BASE_URL to a proxy, e.g. http://host:9090/openrouter/v1
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "").rstrip("/")
_default_gen_url = (
    f"{OPENROUTER_BASE_URL}/images/generations"
    if OPENROUTER_BASE_URL
    else "https://openrouter.ai/api/v1/images/generations"
)
GEN_URL = os.getenv("GEN_URL", _default_gen_url)
GEN_MODEL = os.getenv("GEN_MODEL", "sourceful/riverflow-v2-fast-preview")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_REFERER = os.getenv("OPENROUTER_REFERER", "")
OPENROUTER_TITLE = os.getenv("OPENROUTER_TITLE", "vk-hw-stage2")
GEN_TIMEOUT = int(os.getenv("GEN_TIMEOUT", "120"))
GEN_SIZE = os.getenv("GEN_SIZE", "512x512")

# ---------------------------------------------------------------------------
# Search / fusion weights
# ---------------------------------------------------------------------------
W_TXT = float(os.getenv("W_TXT", "0.6"))
W_IMG = float(os.getenv("W_IMG", "0.4"))
W_BM25 = float(os.getenv("W_BM25", "0.3"))

# Number of results returned to user
TOP_K = int(os.getenv("TOP_K", "9"))

# Candidate pool sizes
VECTOR_CANDIDATES = int(os.getenv("VECTOR_CANDIDATES", "50"))   # per vector search (v1/v2)
BM25_CANDIDATES = int(os.getenv("BM25_CANDIDATES", "50"))       # BM25 top-N (v2)
RERANK_CANDIDATES = int(os.getenv("RERANK_CANDIDATES", "100"))  # passed to reranker (v3)
ENABLE_RERANK = os.getenv("ENABLE_RERANK", "0").lower() in {"1", "true", "yes", "on"}

# ---------------------------------------------------------------------------
# Chroma key removal
# ---------------------------------------------------------------------------
# Hue in degrees [0, 360). 120 = green.
CHROMAKEY_HUE = int(os.getenv("CHROMAKEY_HUE", "120"))
CHROMAKEY_TOL = int(os.getenv("CHROMAKEY_TOL", "35"))    # hue tolerance in degrees
CHROMAKEY_SAT_MIN = float(os.getenv("CHROMAKEY_SAT_MIN", "0.30"))  # minimum saturation
CHROMAKEY_VAL_MIN = float(os.getenv("CHROMAKEY_VAL_MIN", "0.20"))  # minimum value

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
INDEX_DIR = os.path.join("stage_2", "indices")
BM25_PICKLE = os.path.join(INDEX_DIR, "bm25.pkl")
BM25_META = os.path.join(INDEX_DIR, "bm25_meta.json")
TEST_QUERIES_FILE = os.path.join("stage_2", "test_queries.json")
MANUAL_QUERIES_FILE = os.path.join("stage_2", "manual_queries.json")
OUTPUTS_DIR = "outputs_stage2"
MANUAL_VALIDATION_FILE = os.path.join(OUTPUTS_DIR, "manual_validation.json")
MANUAL_GRIDS_DIR = os.path.join(OUTPUTS_DIR, "manual_grids")
DEMO_DIR = "demo"
DEMO_SEARCH_DIR = os.path.join(OUTPUTS_DIR, "demo_search")
DEMO_GENERATE_DIR = os.path.join(OUTPUTS_DIR, "demo_generate")


def require_openrouter_api_key():
    """Завершить процесс, если для генерации не задан OPENROUTER_API_KEY."""
    if not OPENROUTER_API_KEY:
        raise SystemExit(
            "OPENROUTER_API_KEY is required for image generation.\n"
            "Set OPENROUTER_API_KEY and optionally OPENROUTER_BASE_URL "
            "(proxy, e.g. http://host:9090/openrouter/v1)."
        )
