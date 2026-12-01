import os
from typing import Any, Dict, List, Optional
from google import genai

from backend.analytics import ReviewAnalytics, get_analytics
from backend.config import (
    DEFAULT_TOP_K,
    GEMINI_API_KEY,
    GEMINI_MODEL,
    SIMILARITY_THRESHOLD,
)
from backend.retriever import ReviewRetriever, extract_product_id_from_query


def is_catalog_or_general_query(query: str) -> bool:
    """Detect if query is asking about available entities, dataset overview, or general stats."""
    q = query.lower().strip()
    catalog_keywords = [
        "product", "products", "avail", "catalog", "item", "items",
        "phone", "phones", "device", "devices", "list", "what do you have",
        "what can you", "overview", "summary", "summarize", "sentiment",
        "complaint", "complaints", "store", "buy", "sell", "help", "hello",
        "hi", "who are you", "what is this", "csat", "ratings", "reviews",
        "dataset", "data", "column", "columns", "average", "avg", "top",
        "best", "worst", "count", "how many", "price", "show", "tell me about",
        "compare", "insight", "insights", "trend", "trends", "stats", "statistics"
    ]
    return any(k in q for k in catalog_keywords)



class ReviewChatbot:
    """Manages conversational review analysis combining:

    1. Qualitative RAG retrieval with Cosine Similarity & citations
    2. Quantitative E-commerce Analytics (Sentiment %, ratings, complaint topics)
    3. Gemini LLM prompt orchestration & strict grounding rules
    """

    def __init__(
        self,
        retriever: Optional[ReviewRetriever] = None,
        analytics: Optional[ReviewAnalytics] = None,
        api_key: Optional[str] = None,
        model: str = GEMINI_MODEL,
    ):
        self.retriever = retriever or ReviewRetriever()
        self.analytics = analytics or get_analytics()
        self.api_key = api_key or os.getenv("GEMINI_API_KEY") or GEMINI_API_KEY
        self.model = model or os.getenv("GEMINI_MODEL", "gemini-3.6-flash")
        self.chat_history: List[Dict[str, str]] = []
        self._client = None

    @property
    def client(self) -> Optional[genai.Client]:
        """Lazy-initialize Google GenAI client."""
        if self._client is None:
            key = self.api_key or os.getenv("GEMINI_API_KEY") or ""
            if not key or key.strip() in ("", "your_gemini_api_key_here"):
                return None
            try:
                from google.genai import types

                self._client = genai.Client(
                    api_key=key.strip(),
                    http_options=types.HttpOptions(
                        retry_options=types.HttpRetryOptions(attempts=1)
                    ),
                )
            except Exception:
                try:
                    self._client = genai.Client(api_key=key.strip())
                except Exception as init_err:
                    print(f"[ReviewChatbot] GenAI client init error: {init_err}")
                    return None
        return self._client

    def _format_history(self) -> str:
        """Format accumulated conversation history for the prompt."""
        if not self.chat_history:
            return "None"
        history_lines = []
        for entry in self.chat_history:
            history_lines.append(f"Question: {entry['question']}")
            history_lines.append(f"Answer: {entry['answer']}")
        return "\n".join(history_lines)

    def ask(
        self,
        question: str,
        top_k: int = DEFAULT_TOP_K,
        product_id: Optional[str] = None,
        min_rating: Optional[int] = None,
        max_rating: Optional[int] = None,
        similarity_threshold: Optional[float] = SIMILARITY_THRESHOLD,
    ) -> Dict[str, Any]:
        """Synthesize answers using both quantitative analytics and qualitative RAG context."""
        from backend.dataset_manager import DatasetManager

        _ = self.retriever.index

        known_products = [m.get("product_id", "") for m in self.retriever.metadata]
        detected_product = product_id or extract_product_id_from_query(question, known_products=known_products)

        dataset_meta = DatasetManager.get_active_metadata()
        dataset_name = dataset_meta.get("active_dataset", "Active Dataset")
        is_default = dataset_meta.get("is_default", True)

        # 1. RAG Search (Qualitative Reviews / Records)
        context, sources, matches = self.retriever.retrieve_context_and_sources(
            query=question,
            k=top_k,
            product_id=detected_product,
            min_rating=min_rating,
            max_rating=max_rating,
            similarity_threshold=similarity_threshold,
        )

        # Fallback retrieval without strict similarity cutoff for broad or custom-dataset queries
        if (not matches or not context.strip()) and (not is_default or is_catalog_or_general_query(question)):
            context, sources, matches = self.retriever.retrieve_context_and_sources(
                query=question,
                k=top_k,
                product_id=detected_product,
                min_rating=min_rating,
                max_rating=max_rating,
                similarity_threshold=0.0,
            )

        # 2. Analytics Engine (Quantitative Metrics)
        analytics_text = self.analytics.generate_analytics_context(product_id=detected_product)
        analytics_payload = (
            self.analytics.get_sentiment_summary(product_id=detected_product)
            if detected_product
            else self.analytics.get_executive_summary()
        )

        p_stats = self.analytics.get_product_stats()
        total_records = sum(p["total_reviews"] for p in p_stats)
        available_entities = [p["product_id"] for p in p_stats[:15]]

        # GUARDRAIL: If still no matches pass explicit filters:
        if not matches or not context.strip():
            if is_catalog_or_general_query(question) or not is_default:
                top_entities = sorted(p_stats, key=lambda x: x["total_reviews"], reverse=True)[:15]
                catalog_lines = [
                    f"- {p['product_id']}: Avg Score {p['avg_rating']}/5.0 ({p['total_reviews']} records, {p['positive_pct']}% positive, status: {p['status']})"
                    for p in top_entities
                ]
                context = (
                    f"Active Dataset '{dataset_name}' Overview:\n"
                    + "\n".join(catalog_lines)
                    + f"\n\nTotal entities/categories: {len(p_stats)}, Total records analyzed: {total_records}."
                )
                sources = [p["product_id"] for p in top_entities]
            else:
                filter_note = f" for {detected_product}" if detected_product else ""
                rating_note = ""
                if min_rating or max_rating:
                    rating_note = f" with rating criteria (min: {min_rating}, max: {max_rating})"

                refusal_message = (
                    f"Based on the dataset '{dataset_name}', there are no matching records{filter_note}{rating_note} "
                    f"to answer this question. Sample entities in this dataset: {', '.join(available_entities[:8])}."
                )
                return {
                    "question": question,
                    "answer": refusal_message,
                    "sources": [],
                    "source_details": [],
                    "context": "",
                    "product_filter_applied": detected_product,
                    "analytics": analytics_payload,
                }

        history_str = self._format_history()

        prompt = f"""You are ReviewIQ, an AI Data & Customer Intelligence Assistant analyzing the currently loaded dataset: "{dataset_name}".

STRICT GROUNDING RULES:
1. Answer using BOTH the Quantitative Dataset Analytics and the Retrieved Records / Overview Context below.
2. Adapt naturally to the domain of the loaded dataset (e.g., product reviews, vehicles/listings, sales, support tickets, etc.) while relying strictly on the provided facts.
3. Incorporate exact numbers and statistics from the context when relevant (e.g. counts, averages, prices, ratings, percentages).
4. When citing specific retrieved records, reference them inline using their bracketed citation tag exactly as shown, e.g. [Review 7] or [Review 12]. When summarizing groups/entities, refer to their exact names/IDs.
5. DO NOT invent or extrapolate facts not present in the provided analytics or records.
6. If the provided records do not contain enough information to answer a specific detail, state clearly what is missing and summarize what the dataset *does* show.
7. Keep your answer clear, structured, and analytical.

Conversation history:
{history_str}

Quantitative Dataset Analytics:
{analytics_text}

Retrieved Records / Dataset Context:
{context}

User Question:
{question}
"""

        answer = ""
        if self.client is not None:
            models_to_try = [self.model] + [m for m in ["gemini-3.6-flash", "gemini-3.5-flash-lite", "gemini-flash-latest"] if m != self.model]
            for m in models_to_try:
                try:
                    response = self.client.models.generate_content(
                        model=m,
                        contents=prompt,
                    )
                    if response.text:
                        answer = response.text
                        break
                except Exception as gen_err:
                    print(f"[ReviewChatbot] Model {m} notice: {gen_err}")

        # Fallback to grounded rule-based synthesis if Gemini is unavailable or not configured
        if not answer:
            lines = [
                f"**Grounded Summary ({dataset_name}):**",
            ]
            if not self.api_key or self.api_key.strip() in ("", "your_gemini_api_key_here"):
                lines.append("*(Note: Running in local grounded mode. To activate Gemini 3.6 Flash, insert your key in `.env`)*\n")

            if not matches:
                top_entities = sorted(p_stats, key=lambda x: x["total_reviews"], reverse=True)[:10]
                lines.append(f"Dataset contains **{total_records} records** across **{len(p_stats)} entities/categories**:\n")
                for p in top_entities:
                    lines.append(f"• **{p['product_id']}**: {p['avg_rating']}/5.0 ({p['total_reviews']} records, {p['positive_pct']}% positive) — {p['status']}")
            else:
                if detected_product:
                    summary = self.analytics.get_sentiment_summary(detected_product)
                    lines.append(
                        f"• **{detected_product}:** Score **{summary.get('avg_rating', 0)}/5** on average "
                        f"({summary.get('positive_pct', 0)}% positive, {summary.get('negative_pct', 0)}% negative)."
                    )

                if matches:
                    lines.append("\n**Key Grounded Findings from Retrieved Records:**")
                    for m in matches[:4]:
                        lines.append(f"• [{m.source}] (Score {m.rating}/5, Cosine relevance {m.similarity:.2f}): \"{m.review_text}\"")

            answer = "\n".join(lines)

        # Update conversation history
        self.chat_history.append({"question": question, "answer": answer})

        return {
            "question": question,
            "answer": answer,
            "sources": sources,
            "source_details": [m.to_dict() for m in matches],
            "context": context,
            "product_filter_applied": detected_product,
            "analytics": analytics_payload,
        }

    def clear_history(self) -> None:
        """Clear conversation history."""
        self.chat_history.clear()

    def get_history(self) -> List[Dict[str, str]]:
        """Return current conversation history."""
        return list(self.chat_history)


# Global singleton instance and functional interface
_default_chatbot: Optional[ReviewChatbot] = None


def get_chatbot() -> ReviewChatbot:
    """Get or initialize default ReviewChatbot instance."""
    global _default_chatbot
    if _default_chatbot is None:
        _default_chatbot = ReviewChatbot()
    return _default_chatbot


def ask_chatbot(
    question: str,
    top_k: int = DEFAULT_TOP_K,
    product_id: Optional[str] = None,
    min_rating: Optional[int] = None,
    max_rating: Optional[int] = None,
    similarity_threshold: Optional[float] = SIMILARITY_THRESHOLD,
) -> str:
    """Send question through the hybrid RAG + Analytics pipeline and return the answer string."""
    bot = get_chatbot()
    result = bot.ask(
        question=question,
        top_k=top_k,
        product_id=product_id,
        min_rating=min_rating,
        max_rating=max_rating,
        similarity_threshold=similarity_threshold,
    )
    return result["answer"]


def ask_chatbot_with_sources(
    question: str,
    top_k: int = DEFAULT_TOP_K,
    product_id: Optional[str] = None,
    min_rating: Optional[int] = None,
    max_rating: Optional[int] = None,
    similarity_threshold: Optional[float] = SIMILARITY_THRESHOLD,
) -> Dict[str, Any]:
    """Send question through the pipeline and return answer, sources, details, and analytics."""
    bot = get_chatbot()
    return bot.ask(
        question=question,
        top_k=top_k,
        product_id=product_id,
        min_rating=min_rating,
        max_rating=max_rating,
        similarity_threshold=similarity_threshold,
    )
