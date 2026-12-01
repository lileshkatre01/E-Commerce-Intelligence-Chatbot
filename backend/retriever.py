import hashlib
import os
import pickle
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import requests

from backend.config import (
    CANDIDATE_POOL_MULTIPLIER,
    DATASET_URL,
    DOCUMENTS_PICKLE_PATH,
    EMBEDDING_MODEL_NAME,
    EMBEDDINGS_NPY_PATH,
    FAISS_INDEX_DIR,
    FAISS_INDEX_PATH,
    GEMINI_API_KEY,
    REVIEWS_CSV_PATH,
    SIMILARITY_THRESHOLD,
    ensure_writable_data_dir,
)


class ReviewMatch:
    """Represents a retrieved review with metadata and similarity score."""

    def __init__(
        self,
        review_id: str,
        product_id: str,
        rating: int,
        review_text: str,
        similarity: float,
        source: str,
    ):
        self.review_id = str(review_id)
        self.product_id = str(product_id)
        self.rating = int(rating) if str(rating).isdigit() else rating
        self.review_text = review_text
        self.similarity = round(float(similarity), 4)
        self.source = source

    def to_dict(self) -> Dict[str, Any]:
        return {
            "review_id": self.review_id,
            "product_id": self.product_id,
            "rating": self.rating,
            "review_text": self.review_text,
            "similarity": self.similarity,
            "source": self.source,
        }

    def format_for_llm(self) -> str:
        return (
            f"[{self.source}]\n"
            f"Product: {self.product_id}\n"
            f"Rating : {self.rating}/5 stars\n"
            f"Review : {self.review_text}"
        )


def extract_product_id_from_query(
    query: str,
    known_products: Optional[List[str]] = None,
) -> Optional[str]:
    """Auto-detect product or entity ID mentioned in text (supports any uploaded dataset)."""
    if known_products:
        candidates = sorted(
            {str(p).strip() for p in known_products if p and str(p).strip() not in ("CATALOG-ITEM", "N/A")},
            key=len,
            reverse=True,
        )
        for prod in candidates:
            if len(prod) < 2:
                continue
            if re.search(rf"(?<!\w){re.escape(prod)}(?!\w)", query, re.IGNORECASE):
                return prod.upper()

    match = re.search(r"\b(P\d{3})\b", query, re.IGNORECASE)
    return match.group(1).upper() if match else None


class ReviewRetriever:
    """Lightweight serverless-ready vector retriever using L2-normalized embeddings

    and Cosine Similarity via NumPy (backed by Gemini Embeddings with TF-IDF fallback).
    """

    TFIDF_DIM = 512

    def __init__(
        self,
        model_name: str = EMBEDDING_MODEL_NAME,
        csv_path: Path = REVIEWS_CSV_PATH,
        index_path: Path = FAISS_INDEX_PATH,
        docs_path: Path = DOCUMENTS_PICKLE_PATH,
        embeddings_path: Path = EMBEDDINGS_NPY_PATH,
    ):
        self.model_name = model_name
        self.csv_path = Path(csv_path)
        self.index_path = Path(index_path)
        self.docs_path = Path(docs_path)
        self.embeddings_path = Path(embeddings_path)

        self._client = None
        self._embeddings: Optional[np.ndarray] = None
        self._embedding_backend: str = "unknown"
        self.documents: List[str] = []
        self.metadata: List[Dict[str, Any]] = []

    @property
    def genai_client(self):
        """Lazy-initialize Google GenAI client if GEMINI_API_KEY is available."""
        if self._client is None:
            key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or GEMINI_API_KEY or ""
            if key and key.strip() not in ("", "your_gemini_api_key_here"):
                try:
                    from google import genai

                    self._client = genai.Client(api_key=key.strip())
                except Exception as e:
                    print(f"[ReviewRetriever] GenAI client init notice: {e}")
        return self._client

    @property
    def index(self):
        """Lazy access to embedding matrix."""
        if self._embeddings is None:
            self.build_or_load_index()
        return self._embeddings

    def ensure_data_exists(self) -> None:
        """Seed or download reviews.csv if missing."""
        ensure_writable_data_dir()
        if not self.csv_path.exists():
            self.csv_path.parent.mkdir(parents=True, exist_ok=True)
            print(f"Downloading reviews dataset from {DATASET_URL}...")
            response = requests.get(DATASET_URL, timeout=30)
            response.raise_for_status()
            self.csv_path.write_text(response.text, encoding="utf-8")
            print(f"Saved dataset to {self.csv_path}")

    def load_documents_from_csv(self) -> Tuple[List[str], List[Dict[str, Any]]]:
        """Load review documents and metadata from CSV."""
        self.ensure_data_exists()
        df = pd.read_csv(self.csv_path)
        docs = []
        meta = []
        for idx, row in df.iterrows():
            review_id = str(row.get("review_id", idx + 1)).strip()
            product_id = str(row.get("product_id", "N/A")).strip().upper()
            raw_rating = pd.to_numeric(row.get("rating", 0), errors="coerce")
            rating = int(raw_rating) if pd.notna(raw_rating) else 0
            review_text = str(row.get("review_text", "")).strip()

            source_label = f"Review {review_id}" if review_id else f"Review for {product_id}"

            text = (
                f"Source: {source_label}\n"
                f"Product: {product_id}\n"
                f"Rating : {rating}/5 stars\n"
                f"Review : {review_text}"
            )
            docs.append(text.strip())
            meta.append(
                {
                    "source": source_label,
                    "review_id": review_id,
                    "product_id": product_id,
                    "rating": rating,
                    "review_text": review_text,
                }
            )
        return docs, meta

    @staticmethod
    def _normalize_rows(vectors: np.ndarray) -> np.ndarray:
        """L2-normalize embedding rows for exact Cosine Similarity via dot product."""
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return (vectors / norms).astype(np.float32)

    @classmethod
    def _encode_tfidf_hash(cls, texts: List[str]) -> np.ndarray:
        """Zero-dependency deterministic feature-hashed vector encoder (offline fallback)."""
        mat = np.zeros((len(texts), cls.TFIDF_DIM), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            tokens = re.findall(r"[a-z0-9]{2,}", text.lower())
            if not tokens:
                continue
            # Include unigrams + character 4-grams for partial word matching
            features = list(tokens)
            for tok in tokens:
                if len(tok) >= 4:
                    for i in range(len(tok) - 3):
                        features.append(tok[i : i + 4])
            for feat in features:
                bucket = int(hashlib.md5(feat.encode("utf-8")).hexdigest(), 16) % cls.TFIDF_DIM
                mat[row_idx, bucket] += 1.0
        # Sublinear TF scaling
        mat = np.log1p(mat)
        return cls._normalize_rows(mat)

    def _encode_texts(self, texts: List[str]) -> Tuple[np.ndarray, str]:
        """Encode texts using Gemini Embeddings API, falling back to local hash vectors if unavailable."""
        client = self.genai_client
        if client is not None:
            model_candidates = [
                self.model_name if "embed" in self.model_name.lower() else "gemini-embedding-001",
                "gemini-embedding-001",
            ]
            # Deduplicate preserving order
            seen = set()
            models_to_try = [m for m in model_candidates if not (m in seen or seen.add(m))]

            for emb_model in models_to_try:
                try:
                    all_vecs: List[List[float]] = []
                    batch_size = 100
                    for start in range(0, len(texts), batch_size):
                        batch = texts[start : start + batch_size]
                        resp = client.models.embed_content(
                            model=emb_model,
                            contents=batch,
                        )
                        all_vecs.extend([e.values for e in resp.embeddings])
                    arr = np.array(all_vecs, dtype=np.float32)
                    return self._normalize_rows(arr), emb_model
                except Exception as emb_err:
                    print(f"[ReviewRetriever] Gemini embedding ({emb_model}) notice: {emb_err}")

        return self._encode_tfidf_hash(texts), "tfidf-hash"

    def build_or_load_index(self, force_rebuild: bool = False):
        """Build or load L2-normalized embedding matrix for Cosine Similarity search."""
        ensure_writable_data_dir()

        if (
            not force_rebuild
            and self.embeddings_path.exists()
            and self.docs_path.exists()
        ):
            try:
                with open(self.docs_path, "rb") as f:
                    data = pickle.load(f)
                cached_docs = data.get("documents", []) if isinstance(data, dict) else data
                cached_meta = data.get("metadata", []) if isinstance(data, dict) else []
                cached_backend = data.get("backend", "unknown") if isinstance(data, dict) else "unknown"
                loaded_emb = np.load(str(self.embeddings_path))

                # Rebuild automatically if API key is now available and cached index was offline fallback
                if not (cached_backend == "tfidf-hash" and self.genai_client is not None):
                    if len(cached_docs) == loaded_emb.shape[0] and len(cached_docs) > 0:
                        self.documents = cached_docs
                        self.metadata = cached_meta
                        self._embedding_backend = cached_backend
                        self._embeddings = loaded_emb
                        print(f"Loaded {len(self.documents)} indexed documents ({cached_backend}).")
                        return self._embeddings
            except Exception as load_err:
                print(f"[ReviewRetriever] Cache reload notice: {load_err}")

        print("Building new Cosine Similarity index from records...")
        self.documents, self.metadata = self.load_documents_from_csv()
        if not self.documents:
            raise ValueError("No review documents found to build index.")

        self._embeddings, self._embedding_backend = self._encode_texts(self.documents)

        try:
            self.embeddings_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(str(self.embeddings_path), self._embeddings)
            with open(self.docs_path, "wb") as f:
                pickle.dump(
                    {
                        "documents": self.documents,
                        "metadata": self.metadata,
                        "backend": self._embedding_backend,
                    },
                    f,
                )
            print(f"Index built ({self._embedding_backend}) and persisted at {self.embeddings_path}")
        except Exception as save_err:
            print(f"[ReviewRetriever] Persist warning (continuing in memory): {save_err}")

        return self._embeddings

    def _encode_query(self, query: str) -> np.ndarray:
        """Encode query vector matching the active index backend dimension."""
        if self._embedding_backend != "tfidf-hash" and self.genai_client is not None:
            try:
                resp = self.genai_client.models.embed_content(
                    model=self._embedding_backend,
                    contents=[query],
                )
                q_arr = np.array([resp.embeddings[0].values], dtype=np.float32)
                q_norm = self._normalize_rows(q_arr)
                if self._embeddings is not None and q_norm.shape[1] == self._embeddings.shape[1]:
                    return q_norm[0]
            except Exception as q_err:
                print(f"[ReviewRetriever] Query embed notice: {q_err}")

        if self._embeddings is not None and self._embeddings.shape[1] == self.TFIDF_DIM:
            return self._encode_tfidf_hash([query])[0]

        # Dimension mismatch recovery: rebuild index with current active backend
        self.build_or_load_index(force_rebuild=True)
        if self._embedding_backend == "tfidf-hash":
            return self._encode_tfidf_hash([query])[0]
        return self._encode_query(query)

    def retrieve_matches(
        self,
        query: str,
        k: int = 5,
        product_id: Optional[str] = None,
        min_rating: Optional[int] = None,
        max_rating: Optional[int] = None,
        similarity_threshold: Optional[float] = SIMILARITY_THRESHOLD,
    ) -> List[ReviewMatch]:
        """Retrieve top k reviews matching query, filters, and similarity threshold."""
        if self._embeddings is None:
            self.build_or_load_index()

        known_products = [m.get("product_id", "") for m in self.metadata]
        target_product = (
            product_id.upper().strip()
            if product_id
            else extract_product_id_from_query(query, known_products=known_products)
        )

        query_vec = self._encode_query(query)
        sims = self._embeddings @ query_vec

        has_filters = bool(target_product or min_rating is not None or max_rating is not None)
        if has_filters:
            candidate_indices = np.argsort(sims)[::-1]
        else:
            candidate_count = min(len(self.documents), max(k * CANDIDATE_POOL_MULTIPLIER, 20))
            candidate_indices = np.argsort(sims)[::-1][:candidate_count]

        matches: List[ReviewMatch] = []
        # Adaptive lower floor when offline TF-IDF hash vectors are used
        effective_thresh = similarity_threshold if similarity_threshold is not None else -1.0
        if self._embedding_backend == "tfidf-hash" and effective_thresh > 0.15:
            effective_thresh = 0.08

        for idx in candidate_indices:
            idx = int(idx)
            sim = float(sims[idx])

            if sim < effective_thresh:
                continue

            meta = self.metadata[idx] if idx < len(self.metadata) else {}
            item_product = str(meta.get("product_id", "")).upper()
            item_rating = meta.get("rating", 0)

            if target_product and item_product != target_product:
                continue

            if min_rating is not None and item_rating < min_rating:
                continue
            if max_rating is not None and item_rating > max_rating:
                continue

            match = ReviewMatch(
                review_id=meta.get("review_id", str(idx + 1)),
                product_id=meta.get("product_id", "Unknown"),
                rating=item_rating,
                review_text=meta.get("review_text", self.documents[idx]),
                similarity=sim,
                source=meta.get("source", f"Review {idx + 1}"),
            )
            matches.append(match)

            if len(matches) >= k:
                break

        return matches

    def retrieve_context_and_sources(
        self,
        query: str,
        k: int = 5,
        product_id: Optional[str] = None,
        min_rating: Optional[int] = None,
        max_rating: Optional[int] = None,
        similarity_threshold: Optional[float] = SIMILARITY_THRESHOLD,
    ) -> Tuple[str, List[str], List[ReviewMatch]]:
        """Returns: (formatted_context, source_strings, list_of_matches)."""
        matches = self.retrieve_matches(
            query=query,
            k=k,
            product_id=product_id,
            min_rating=min_rating,
            max_rating=max_rating,
            similarity_threshold=similarity_threshold,
        )

        if not matches:
            return "", [], []

        formatted_docs = [m.format_for_llm() for m in matches]
        context = "\n\n".join(formatted_docs)
        sources = [f"{m.source} ({m.product_id}, {m.rating} stars)" for m in matches]
        return context, sources, matches

    def retrieve_context(self, query: str, k: int = 5) -> str:
        """Simple helper for concatenated review context."""
        context, _, _ = self.retrieve_context_and_sources(query, k=k)
        return context


_default_retriever: Optional[ReviewRetriever] = None


def get_retriever() -> ReviewRetriever:
    """Get or initialize the default ReviewRetriever instance."""
    global _default_retriever
    if _default_retriever is None:
        _default_retriever = ReviewRetriever()
    return _default_retriever


def retrieve_reviews(query: str, k: int = 5) -> str:
    """Convenience function: Query the vector index for top k relevant reviews."""
    return get_retriever().retrieve_context(query, k=k)


def retrieve_reviews_and_sources(
    query: str,
    k: int = 5,
    product_id: Optional[str] = None,
    min_rating: Optional[int] = None,
    max_rating: Optional[int] = None,
    similarity_threshold: Optional[float] = SIMILARITY_THRESHOLD,
) -> Tuple[str, List[str]]:
    """Retrieve both formatted context and source labels with filtering."""
    context, sources, _ = get_retriever().retrieve_context_and_sources(
        query=query,
        k=k,
        product_id=product_id,
        min_rating=min_rating,
        max_rating=max_rating,
        similarity_threshold=similarity_threshold,
    )
    return context, sources
