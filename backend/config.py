import os
import shutil
from pathlib import Path
from dotenv import load_dotenv

# Base project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load environment variables from .env if present
load_dotenv(BASE_DIR / ".env")

# Detect Vercel serverless environment (read-only code dir, writable /tmp)
IS_VERCEL = bool(os.getenv("VERCEL") or os.getenv("VERCEL_ENV"))

# API Keys & Model configurations
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")

# Embedding & Search configurations
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "gemini-embedding-001")
DEFAULT_TOP_K = int(os.getenv("DEFAULT_TOP_K", "5"))
SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.35"))
CANDIDATE_POOL_MULTIPLIER = int(os.getenv("CANDIDATE_POOL_MULTIPLIER", "3"))

# Data and Index Paths
REPO_DATA_DIR = BASE_DIR / "data"
DATA_DIR = Path("/tmp/reviewiq_data") if IS_VERCEL else REPO_DATA_DIR
REVIEWS_CSV_PATH = DATA_DIR / "reviews.csv"
FAISS_INDEX_DIR = DATA_DIR / "faiss_index"
FAISS_INDEX_PATH = FAISS_INDEX_DIR / "reviews.index"
EMBEDDINGS_NPY_PATH = FAISS_INDEX_DIR / "embeddings.npy"
DOCUMENTS_PICKLE_PATH = FAISS_INDEX_DIR / "documents.pkl"

# Dataset fallback source URL
DATASET_URL = "https://raw.githubusercontent.com/DataScience75/Top_mentor_projects_Datasets/refs/heads/main/customer_reviews.csv"


def ensure_writable_data_dir() -> None:
    """Seed writable data directory (especially /tmp on Vercel) from bundled repo data."""
    try:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        FAISS_INDEX_DIR.mkdir(parents=True, exist_ok=True)

        default_seed = REPO_DATA_DIR / "reviews_default.csv"
        fallback_seed = REPO_DATA_DIR / "reviews.csv"

        if IS_VERCEL:
            target_default = DATA_DIR / "reviews_default.csv"
            if default_seed.exists() and not target_default.exists():
                shutil.copy(default_seed, target_default)
            if not REVIEWS_CSV_PATH.exists():
                if target_default.exists():
                    shutil.copy(target_default, REVIEWS_CSV_PATH)
                elif fallback_seed.exists():
                    shutil.copy(fallback_seed, REVIEWS_CSV_PATH)
        else:
            if not REVIEWS_CSV_PATH.exists() and default_seed.exists():
                shutil.copy(default_seed, REVIEWS_CSV_PATH)
    except Exception as e:
        print(f"[Config] Warning seeding data directory: {e}")


ensure_writable_data_dir()
