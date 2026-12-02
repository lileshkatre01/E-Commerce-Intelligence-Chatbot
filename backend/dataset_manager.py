import csv
import io
import json
import os
import re
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd

from backend.config import (
    DATA_DIR,
    DOCUMENTS_PICKLE_PATH,
    FAISS_INDEX_PATH,
    IS_VERCEL,
    REPO_DATA_DIR,
    REVIEWS_CSV_PATH,
    ensure_writable_data_dir,
)


class DatasetManager:
    """Handles dataset validation, universal schema adaptation, sanitization,

    and active dataset swapping for RAG & Analytics.
    """

    # Synonyms for auto-detecting column headers
    COLUMN_SYNONYMS = {
        "review_text": [
            "review_text", "review", "reviews", "comment", "comments",
            "feedback", "body", "text", "description", "desc", "details",
            "content", "review_body", "customer_review", "review_content",
            "opinion", "message", "remarks", "note", "notes", "summary",
            "review_title", "title"
        ],
        "rating": [
            "rating", "ratings", "stars", "star_rating", "star", "score",
            "scores", "rate", "overall", "overall_rating", "review_rating",
            "product_rating", "customer_rating", "grade", "points", "mark",
            "marks", "sentiment", "sentiment_score", "condition", "quality"
        ],
        "product_id": [
            "product_id", "product", "item_id", "asin", "sku",
            "product_name", "manufacturer", "brand", "make", "model",
            "phone", "device", "item", "item_name", "product_title",
            "category", "type", "department", "region", "title"
        ],
        "review_id": [
            "review_id", "id", "index", "uid", "row_id"
        ]
    }

    SUBSTRING_HINTS = {
        "review_text": ["review", "comment", "feedback", "text", "body", "desc", "opinion", "detail"],
        "rating": ["rating", "star", "score", "rate", "overall", "sentiment", "condition", "quality"],
        "product_id": ["product", "item", "asin", "sku", "manufacturer", "brand", "model", "category", "device"],
        "review_id": ["review_id", "uid"]
    }

    DEFAULT_BACKUP_PATH = DATA_DIR / "reviews_default.csv"
    CUSTOM_CSV_PATH = DATA_DIR / "reviews_custom.csv"
    DATASET_METADATA_PATH = DATA_DIR / "active_dataset.json"

    MAX_INDEX_ROWS = 400 if IS_VERCEL else 1000

    def __init__(self):
        # Ensure writable data directory is seeded and default backup exists
        ensure_writable_data_dir()
        try:
            if REVIEWS_CSV_PATH.exists() and not self.DEFAULT_BACKUP_PATH.exists():
                shutil.copy(REVIEWS_CSV_PATH, self.DEFAULT_BACKUP_PATH)
        except Exception as e:
            print(f"[DatasetManager] Init backup notice: {e}")

    @staticmethod
    def _recover_truncated_csv(text: str, max_rows: Optional[int] = 2500) -> pd.DataFrame:
        """Recover complete rows from a sliced/truncated multi-line CSV chunk."""
        rows: List[List[str]] = []
        reader = csv.reader(io.StringIO(text))
        try:
            for row in reader:
                rows.append(row)
                if max_rows and len(rows) > max_rows + 1:
                    break
        except csv.Error:
            # Drop the incomplete trailing row caused by slicing mid-quote
            pass

        if len(rows) < 2:
            raise ValueError("CSV contains insufficient valid rows.")

        header = rows[0]
        expected_len = len(header)
        valid_rows = [r for r in rows[1:] if len(r) == expected_len]
        if not valid_rows:
            # Keep non-empty rows padded/trimmed if column count varies slightly
            valid_rows = [
                (r + [""] * expected_len)[:expected_len]
                for r in rows[1:-1]
                if any(cell.strip() for cell in r)
            ]
        return pd.DataFrame(valid_rows, columns=header)

    @classmethod
    def read_csv_bytes(cls, contents: bytes, max_rows: Optional[int] = 2500) -> pd.DataFrame:
        """Read CSV bytes safely across common encodings, delimiters, and sliced large files."""
        for encoding in ("utf-8-sig", "utf-8", "latin-1"):
            try:
                text = contents.decode(encoding, errors="ignore" if encoding == "latin-1" else "strict")
            except UnicodeDecodeError:
                continue

            try:
                df = pd.read_csv(io.StringIO(text), nrows=max_rows, on_bad_lines="skip")
                # Retry with delimiter sniffing if everything collapsed into 1 column
                if len(df.columns) == 1 and any(sep in text[:500] for sep in (";", "\t", "|")):
                    df_alt = pd.read_csv(
                        io.StringIO(text),
                        sep=None,
                        engine="python",
                        nrows=max_rows,
                        on_bad_lines="skip",
                    )
                    if len(df_alt.columns) > 1:
                        return df_alt
                return df
            except pd.errors.ParserError:
                return cls._recover_truncated_csv(text, max_rows=max_rows)
        raise ValueError("Unable to decode CSV file. Please save as UTF-8 CSV.")

    @classmethod
    def detect_columns(cls, df: pd.DataFrame) -> Dict[str, Optional[str]]:
        """Map DataFrame columns to standard columns with universal fallbacks."""
        detected: Dict[str, Optional[str]] = {
            "review_text": None,
            "rating": None,
            "product_id": None,
            "review_id": None,
        }
        lower_cols = {str(col).strip().lower(): col for col in df.columns}
        normalized_cols = {
            re.sub(r"[^a-z0-9]+", "_", str(col).strip().lower()).strip("_"): col
            for col in df.columns
        }

        # Pass 1: exact synonym match
        for standard_key, synonyms in cls.COLUMN_SYNONYMS.items():
            for syn in synonyms:
                if syn in lower_cols:
                    detected[standard_key] = lower_cols[syn]
                    break
                if syn in normalized_cols:
                    detected[standard_key] = normalized_cols[syn]
                    break

        # Pass 2: partial substring match for anything still missing
        used_cols = {v for v in detected.values() if v is not None}
        for standard_key, hints in cls.SUBSTRING_HINTS.items():
            if detected[standard_key] is not None:
                continue
            for col in df.columns:
                if col in used_cols:
                    continue
                col_l = str(col).strip().lower()
                if any(hint in col_l for hint in hints):
                    detected[standard_key] = col
                    used_cols.add(col)
                    break

        # Pass 3: heuristic fallbacks so ANY CSV works out-of-the-box
        if detected["review_text"] is None:
            # Find longest average non-URL string column
            best_col = None
            best_len = 0.0
            for col in df.columns:
                col_l = str(col).lower()
                if "url" in col_l or "link" in col_l or "image" in col_l:
                    continue
                if df[col].dtype == object or str(df[col].dtype) == "string":
                    avg_len = df[col].dropna().astype(str).str.len().mean()
                    if pd.notna(avg_len) and avg_len > 20 and avg_len > best_len:
                        best_len = float(avg_len)
                        best_col = col
            detected["review_text"] = best_col if best_col else "__AUTO_SYNTHESIZE__"

        if detected["rating"] is None:
            detected["rating"] = "__AUTO_SENTIMENT__"

        if detected["product_id"] is None:
            # Pick a useful categorical grouping column (2..100 unique values) if available
            best_cat = None
            for col in df.columns:
                if col in (detected["review_text"], detected["rating"], detected["review_id"]):
                    continue
                col_l = str(col).lower()
                if any(skip in col_l for skip in ("url", "link", "image", "date", "time", "lat", "long")):
                    continue
                if df[col].dtype == object or str(df[col].dtype) == "string":
                    nunique = df[col].dropna().nunique()
                    if 2 <= nunique <= 100:
                        best_cat = col
                        break
            detected["product_id"] = best_cat if best_cat else "__DEFAULT_PRODUCT__"

        return detected

    @classmethod
    def inspect_csv(cls, df: pd.DataFrame) -> Dict[str, Any]:
        """Return CSV headers, row count, detected column mapping, and sample values."""
        detected = cls.detect_columns(df)
        columns = [str(c) for c in df.columns]
        sample_rows = df.head(3).fillna("").astype(str).to_dict(orient="records")
        return {
            "columns": columns,
            "row_count": len(df),
            "detected_columns": detected,
            "sample_rows": sample_rows,
        }

    @staticmethod
    def _parse_rating_value(val: Any) -> Optional[float]:
        """Parse numeric ratings, star strings, condition tiers, or sentiment labels."""
        if pd.isna(val):
            return None
        if isinstance(val, (int, float)):
            return float(val)
        s = str(val).strip()
        if not s:
            return None

        # Check star symbols
        star_count = s.count("★") + s.count("⭐")
        if star_count > 0:
            return float(min(5, star_count))

        # Check sentiment & condition text labels
        sl = s.lower()
        label_map = {
            "positive": 5.0, "pos": 5.0, "excellent": 5.0, "amazing": 5.0,
            "great": 5.0, "new": 5.0, "like new": 5.0, "mint": 5.0,
            "good": 4.0, "very good": 4.0, "nice": 4.0,
            "neutral": 3.0, "mixed": 3.0, "average": 3.0, "fair": 3.0, "ok": 3.0, "used": 3.0,
            "negative": 1.0, "neg": 1.0, "bad": 2.0, "poor": 2.0,
            "terrible": 1.0, "salvage": 1.0, "broken": 1.0,
        }
        if sl in label_map:
            return label_map[sl]

        # Extract first number (handles '4.0 out of 5', '5 stars', '8/10', etc.)
        m = re.search(r"(\d+(?:\.\d+)?)", s)
        if m:
            return float(m.group(1))
        return None

    @staticmethod
    def _estimate_rating_from_text(text: str) -> int:
        """Fallback heuristic rating when a CSV has no rating column."""
        t = text.lower()
        neg_words = (
            "terrible", "worst", "bad", "poor", "broken", "hate", "disappointed",
            "refund", "slow", "lag", "overheat", "waste", "defective", "useless",
            "salvage", "damage", "issue", "problem", "scratch"
        )
        pos_words = (
            "great", "excellent", "amazing", "love", "best", "awesome", "fantastic",
            "perfect", "good", "fast", "happy", "recommend", "solid", "clean",
            "mint", "like new", "reliable"
        )
        neg_hits = sum(1 for w in neg_words if w in t)
        pos_hits = sum(1 for w in pos_words if w in t)
        if neg_hits > pos_hits:
            return 1 if neg_hits >= 2 else 2
        if pos_hits > neg_hits:
            return 5 if pos_hits >= 2 else 4
        return 3

    @staticmethod
    def _build_record_text(
        df: pd.DataFrame,
        text_col: str,
        include_extra_attrs: bool = True,
    ) -> pd.Series:
        """Build clean, searchable record text (preserving pure review text or enriching tabular records)."""
        if not include_extra_attrs and text_col != "__AUTO_SYNTHESIZE__" and text_col in df.columns:
            return df[text_col].fillna("").astype(str).str.strip()

        # Select concise informative non-URL columns to include as context
        skip_keywords = ("url", "link", "image", "img", "thumb", "lat", "long", "posting_date")
        attr_cols = [
            col for col in df.columns
            if col != text_col
            and not any(k in str(col).lower() for k in skip_keywords)
        ][:10]

        records: List[str] = []
        for idx, row in df.iterrows():
            parts = []
            for col in attr_cols:
                val = row[col]
                if pd.notna(val):
                    val_s = str(val).strip()
                    if val_s and val_s.lower() != "nan" and len(val_s) <= 80:
                        parts.append(f"{col}: {val_s}")

            main_text = ""
            if text_col != "__AUTO_SYNTHESIZE__" and text_col in df.columns:
                val = row[text_col]
                if pd.notna(val):
                    main_text = str(val).strip()
                    if len(main_text) > 500:
                        main_text = main_text[:497] + "..."

            if parts and main_text:
                records.append(f"[{' | '.join(parts)}] {main_text}")
            elif main_text:
                records.append(main_text)
            elif parts:
                records.append(" | ".join(parts))
            else:
                records.append("")

        return pd.Series(records, index=df.index)

    @classmethod
    def _build_dataset_metadata(
        cls,
        raw_df: pd.DataFrame,
        clean_df: pd.DataFrame,
        filename: str,
        detected: Dict[str, Optional[str]],
        is_default: bool = False,
    ) -> Dict[str, Any]:
        """Extract dynamic dataset schema & numeric/categorical summaries for analytics & chatbot."""
        numeric_summary: Dict[str, Dict[str, float]] = {}
        for col in raw_df.columns:
            col_l = str(col).lower()
            if col_l in ("id", "review_id", "lat", "long", "vin"):
                continue
            if pd.api.types.is_numeric_dtype(raw_df[col]):
                s = raw_df[col].dropna()
                if len(s) > 0:
                    numeric_summary[str(col)] = {
                        "min": round(float(s.min()), 2),
                        "max": round(float(s.max()), 2),
                        "avg": round(float(s.mean()), 2),
                    }
            if len(numeric_summary) >= 5:
                break

        return {
            "active_dataset": filename,
            "is_default": is_default,
            "original_columns": [str(c) for c in raw_df.columns],
            "detected_columns": detected,
            "total_rows": len(clean_df),
            "unique_products_count": int(clean_df["product_id"].nunique()),
            "numeric_summary": numeric_summary,
        }

    @classmethod
    def get_active_metadata(cls) -> Dict[str, Any]:
        """Read saved active dataset metadata if present."""
        if cls.DATASET_METADATA_PATH.exists():
            try:
                return json.loads(cls.DATASET_METADATA_PATH.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {
            "active_dataset": "Default Catalog (P101-P110)",
            "is_default": True,
            "original_columns": ["review_id", "product_id", "rating", "review_text"],
            "numeric_summary": {},
        }

    @classmethod
    def clean_and_normalize(
        cls,
        df: pd.DataFrame,
        column_mapping: Optional[Dict[str, Optional[str]]] = None,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Validate, normalize column names, scale ratings, and clean dirty rows."""
        if df.empty:
            raise ValueError("Uploaded CSV contains no rows.")

        total_incoming = len(df)
        detected = cls.detect_columns(df)

        # Apply explicit overrides if provided
        if column_mapping:
            for key in ("review_text", "rating", "product_id", "review_id"):
                val = column_mapping.get(key)
                if val is not None and val != "":
                    detected[key] = val

        text_col = detected["review_text"] or "__AUTO_SYNTHESIZE__"
        rating_col = detected["rating"] or "__AUTO_SENTIMENT__"

        # Check if this is a standard pure-review CSV or a richer multi-column dataset
        standard_cols = {"review_id", "product_id", "rating", "review_text"}
        has_extra_columns = not set(str(c).lower() for c in df.columns).issubset(standard_cols)

        # Build clean standard DataFrame
        clean_df = pd.DataFrame(index=df.index)

        # 1. Review / Record Text
        clean_df["review_text"] = cls._build_record_text(
            df,
            text_col=text_col,
            include_extra_attrs=(has_extra_columns or text_col == "__AUTO_SYNTHESIZE__"),
        )

        # 2. Rating & Normalization
        use_auto_rating = rating_col == "__AUTO_SENTIMENT__" or rating_col not in df.columns
        if use_auto_rating:
            detected["rating"] = "__AUTO_SENTIMENT__"
            clean_df["rating"] = clean_df["review_text"].apply(cls._estimate_rating_from_text).astype("Int64")
        else:
            raw_ratings = df[rating_col].apply(cls._parse_rating_value)
            raw_ratings = pd.to_numeric(raw_ratings, errors="coerce")
            valid_rate_count = int(raw_ratings.notna().sum())

            if valid_rate_count == 0:
                # Fallback gracefully if selected rating column couldn't be parsed
                detected["rating"] = "__AUTO_SENTIMENT__"
                clean_df["rating"] = clean_df["review_text"].apply(cls._estimate_rating_from_text).astype("Int64")
            else:
                max_rate = float(raw_ratings.max())
                min_rate = float(raw_ratings.min())
                if max_rate > 10:
                    # Normalize arbitrary numeric scale (e.g. 0-100) to 1-5
                    span = max(max_rate - min_rate, 1.0)
                    scaled = 1.0 + ((raw_ratings - min_rate) / span) * 4.0
                    clean_df["rating"] = scaled.round().clip(1, 5).astype("Int64")
                elif max_rate > 5:
                    clean_df["rating"] = (raw_ratings / 2.0).round().clip(1, 5).astype("Int64")
                else:
                    clean_df["rating"] = raw_ratings.round().clip(1, 5).astype("Int64")

        # 3. Product / Entity ID
        prod_col = detected["product_id"]
        if prod_col and prod_col != "__DEFAULT_PRODUCT__" and prod_col in df.columns:
            clean_df["product_id"] = (
                df[prod_col]
                .fillna("CATALOG-ITEM")
                .astype(str)
                .str.upper()
                .str.strip()
                .str.slice(0, 40)
            )
            clean_df.loc[clean_df["product_id"].isin(["", "NAN", "NONE"]), "product_id"] = "CATALOG-ITEM"
        else:
            clean_df["product_id"] = "CATALOG-ITEM"

        # 4. Review ID
        rev_id_col = detected["review_id"]
        if rev_id_col and rev_id_col in df.columns:
            clean_df["review_id"] = df[rev_id_col].astype(str).str.strip()
        else:
            clean_df["review_id"] = [str(i + 1) for i in range(len(clean_df))]

        # Filter out invalid / dirty rows
        initial_len = len(clean_df)
        clean_df = clean_df.dropna(subset=["rating", "review_text"])
        clean_df = clean_df[(clean_df["rating"] >= 1) & (clean_df["rating"] <= 5)]
        clean_df = clean_df[clean_df["review_text"].str.len() >= 5]
        clean_df = clean_df.drop_duplicates(subset=["review_text"]).reset_index(drop=True)

        dropped_count = initial_len - len(clean_df)

        # Guardrail: Cap rows for fast local CPU embedding generation
        if len(clean_df) > cls.MAX_INDEX_ROWS:
            clean_df = clean_df.sample(n=cls.MAX_INDEX_ROWS, random_state=42).reset_index(drop=True)

        # Sequential clean IDs
        clean_df["review_id"] = [str(i + 1) for i in range(len(clean_df))]

        unique_products = sorted(clean_df["product_id"].unique().tolist())

        stats = {
            "incoming_rows": total_incoming,
            "valid_rows": len(clean_df),
            "dropped_rows": dropped_count,
            "unique_products": unique_products,
            "product_count": len(unique_products),
            "avg_rating": round(float(clean_df["rating"].mean()), 2) if len(clean_df) > 0 else 0.0,
            "detected_columns": detected,
            "rating_mode": "auto_estimated" if detected["rating"] == "__AUTO_SENTIMENT__" else "mapped",
        }

        if len(clean_df) == 0:
            raise ValueError("All rows were filtered out because no valid text records were found.")

        return clean_df, stats

    def activate_custom_dataset(
        self,
        df: pd.DataFrame,
        filename: str,
        retriever,
        analytics,
        chatbot,
        column_mapping: Optional[Dict[str, Optional[str]]] = None,
    ) -> Dict[str, Any]:
        """Clean, save as active reviews.csv, rebuild FAISS index, and reload analytics."""
        clean_df, stats = self.clean_and_normalize(df, column_mapping=column_mapping)

        # 1. Save active dataset metadata
        meta = self._build_dataset_metadata(
            raw_df=df,
            clean_df=clean_df,
            filename=filename,
            detected=stats["detected_columns"],
            is_default=False,
        )
        self.DATASET_METADATA_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")

        # 2. Write clean CSV to REVIEWS_CSV_PATH
        clean_df.to_csv(REVIEWS_CSV_PATH, index=False)

        # 3. Rebuild FAISS index
        retriever.build_or_load_index(force_rebuild=True)

        # 4. Reload Analytics
        analytics.reload()

        # 5. Clear Chatbot History
        chatbot.clear_history()

        stats["active_dataset"] = filename
        stats["is_default"] = False
        stats["original_columns"] = meta["original_columns"]
        return stats

    def restore_default_dataset(
        self,
        retriever,
        analytics,
        chatbot
    ) -> Dict[str, Any]:
        """Restore the original pre-packaged reviews dataset."""
        ensure_writable_data_dir()
        repo_default = REPO_DATA_DIR / "reviews_default.csv"
        if self.DEFAULT_BACKUP_PATH.exists():
            shutil.copy(self.DEFAULT_BACKUP_PATH, REVIEWS_CSV_PATH)
        elif repo_default.exists():
            shutil.copy(repo_default, REVIEWS_CSV_PATH)
        else:
            retriever.ensure_data_exists()

        if self.DATASET_METADATA_PATH.exists():
            self.DATASET_METADATA_PATH.unlink()

        # Rebuild FAISS index from restored default
        retriever.build_or_load_index(force_rebuild=True)
        analytics.reload()
        chatbot.clear_history()

        df = analytics.get_df()
        products = sorted(df["product_id"].unique().tolist())

        return {
            "active_dataset": "Default Catalog (P101-P110)",
            "is_default": True,
            "valid_rows": len(df),
            "product_count": len(products),
            "unique_products": products,
            "avg_rating": round(float(df["rating"].mean()), 2),
        }
