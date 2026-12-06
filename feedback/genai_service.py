"""Generative AI services: summarization, root cause analysis, reply drafting,
conversational analytics, RAG policy assistant, and improvement recommendations."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import requests
from django.conf import settings
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from feedback.models import FeedbackAnalysis, KnowledgeDocument
from feedback.services import compute_dashboard_stats

ROOT_CAUSE_TAXONOMY = [
    {
        "id": "defects",
        "category": "Product Quality & Defects",
        "department": "Product & QA",
        "keywords": (
            "broken",
            "defective",
            "damaged",
            "stopped working",
            "cheap",
            "flimsy",
            "scratched",
            "leaking",
            "dead on arrival",
            "poorly built",
            "unusable",
        ),
        "recommendation": "Tighten pre-shipment QA inspections and audit supplier batch defects.",
    },
    {
        "id": "support",
        "category": "Customer Support & Refund Friction",
        "department": "Customer Experience",
        "keywords": (
            "support",
            "service",
            "reply",
            "replied",
            "ignored",
            "refund",
            "ticket",
            "tickets",
            "email",
            "emails",
            "return",
            "returning",
            "waited",
        ),
        "recommendation": "Enforce 2-hour first-response SLA on refund/defect tickets and automate return labels.",
    },
    {
        "id": "shipping",
        "category": "Shipping, Fulfillment & Missing Items",
        "department": "Logistics & Operations",
        "keywords": (
            "shipping",
            "delivery",
            "late",
            "weeks",
            "forever",
            "wrong",
            "missing",
            "size",
            "incomplete",
            "arrived",
        ),
        "recommendation": "Add barcode pick-pack verification and proactive 72-hour transit delay alerts.",
    },
    {
        "id": "software",
        "category": "Software Stability & App Bugs",
        "department": "Engineering",
        "keywords": (
            "app",
            "crash",
            "crashes",
            "crashing",
            "bug",
            "buggy",
            "error",
            "export",
            "disconnect",
            "disconnecting",
            "slow",
            "portal",
        ),
        "recommendation": "Prioritize crash telemetry triage on export/portal flows in the next sprint.",
    },
    {
        "id": "pricing",
        "category": "Pricing & Value Perception",
        "department": "Product Marketing",
        "keywords": (
            "expensive",
            "price",
            "waste",
            "money",
            "worth",
            "value",
            "overpriced",
        ),
        "recommendation": "Clarify product tier value upfront and introduce quality guarantees on premium SKUs.",
    },
]


def _genai_mode_label() -> str:
    return "Gemini LLM" if getattr(settings, "GEMINI_API_KEY", "") else "Local NLP Engine"


def _call_gemini(prompt: str) -> str | None:
    """Optionally call Google Gemini API when GEMINI_API_KEY is configured."""
    api_key = getattr(settings, "GEMINI_API_KEY", "").strip()
    if not api_key:
        return None
    model = getattr(settings, "GEMINI_MODEL", "gemini-2.5-flash")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    try:
        resp = requests.post(
            url,
            json={"contents": [{"parts": [{"text": prompt}]}]},
            timeout=15,
        )
        if resp.status_code != 200:
            return None
        data = resp.json()
        candidates = data.get("candidates") or []
        if not candidates:
            return None
        parts = candidates[0].get("content", {}).get("parts") or []
        text = "\n".join(p.get("text", "") for p in parts).strip()
        return text or None
    except Exception:
        return None


def ensure_knowledge_base_seeded() -> int:
    """Ensure default policy documents from knowledge_docs/ exist in SQL."""
    docs_dir: Path = getattr(settings, "KNOWLEDGE_DOCS_DIR", settings.BASE_DIR / "knowledge_docs")
    if not docs_dir.exists():
        return KnowledgeDocument.objects.count()

    category_map = {
        "refund": "Returns & Refunds",
        "shipping": "Logistics & SLA",
        "support": "Support Operations",
        "warranty": "Warranty & Technical",
    }

    for md_file in sorted(docs_dir.glob("*.md")):
        content = md_file.read_text(encoding="utf-8").strip()
        if not content:
            continue
        first_line = content.splitlines()[0].lstrip("#").strip()
        title = first_line or md_file.stem.replace("_", " ").title()
        category = "Policy"
        stem_lower = md_file.stem.lower()
        for key, cat_name in category_map.items():
            if key in stem_lower:
                category = cat_name
                break
        KnowledgeDocument.objects.get_or_create(
            title=title,
            defaults={"category": category, "content": content},
        )
    return KnowledgeDocument.objects.count()


def _extract_top_terms(texts: list[str], top_k: int = 6) -> list[str]:
    clean_texts = [t.strip() for t in texts if t and t.strip()]
    if not clean_texts:
        return []
    try:
        vec = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            max_features=200,
        )
        matrix = vec.fit_transform(clean_texts)
        scores = np.asarray(matrix.mean(axis=0)).ravel()
        names = vec.get_feature_names_out()
        ranked_idx = np.argsort(scores)[::-1]
        terms: list[str] = []
        for idx in ranked_idx:
            if scores[idx] <= 0:
                continue
            term = str(names[idx])
            if not any(term != t and term in t for t in terms):
                terms.append(term)
            if len(terms) >= top_k:
                break
        return terms
    except ValueError:
        return []


def _chunk_knowledge_documents() -> list[dict[str, str]]:
    ensure_knowledge_base_seeded()
    chunks: list[dict[str, str]] = []
    for doc in KnowledgeDocument.objects.all():
        current_section = "Overview"
        buffer: list[str] = []
        for line in doc.content.splitlines():
            stripped = line.strip()
            if stripped.startswith("## "):
                if buffer:
                    chunks.append(
                        {
                            "doc_id": str(doc.id),
                            "doc_title": doc.title,
                            "category": doc.category,
                            "section": current_section,
                            "text": " ".join(buffer).strip(),
                        }
                    )
                    buffer = []
                current_section = stripped[3:].strip()
            elif stripped.startswith("# "):
                continue
            elif stripped:
                buffer.append(stripped)
        if buffer:
            chunks.append(
                {
                    "doc_id": str(doc.id),
                    "doc_title": doc.title,
                    "category": doc.category,
                    "section": current_section,
                    "text": " ".join(buffer).strip(),
                }
            )
    return chunks


def _retrieve_rag_chunks(query: str, top_k: int = 3) -> list[dict[str, Any]]:
    chunks = _chunk_knowledge_documents()
    if not chunks or not query.strip():
        return []

    corpus = [f"{c['doc_title']} {c['section']} {c['text']}" for c in chunks]
    try:
        vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        matrix = vec.fit_transform(corpus + [query])
        sims = cosine_similarity(matrix[-1:], matrix[:-1]).ravel()
    except ValueError:
        return []

    ranked_indices = np.argsort(sims)[::-1]
    results: list[dict[str, Any]] = []
    for idx in ranked_indices[:top_k]:
        score = float(sims[idx])
        if score <= 0.01 and results:
            continue
        chunk = chunks[int(idx)]
        results.append(
            {
                "doc_title": chunk["doc_title"],
                "category": chunk["category"],
                "section": chunk["section"],
                "excerpt": chunk["text"],
                "relevance_score": round(score, 4),
            }
        )
    return results


# 1. AI Review Summarization
def summarize_reviews(sentiment_filter: str = "", limit: int = 500) -> dict[str, Any]:
    queryset = FeedbackAnalysis.objects.all()
    if sentiment_filter in {"Positive", "Neutral", "Negative"}:
        queryset = queryset.filter(sentiment=sentiment_filter)

    rows = list(queryset[:limit])
    if not rows:
        return {
            "engine": _genai_mode_label(),
            "total_analyzed": 0,
            "sentiment_breakdown": {"Positive": 0, "Neutral": 0, "Negative": 0},
            "executive_summary": "No customer feedback records are available to summarize yet. Submit a review or upload a CSV batch first.",
            "positive_themes": [],
            "negative_themes": [],
            "representative_quotes": [],
        }

    pos_texts = [r.review_text for r in rows if r.sentiment == "Positive"]
    neu_texts = [r.review_text for r in rows if r.sentiment == "Neutral"]
    neg_texts = [r.review_text for r in rows if r.sentiment == "Negative"]

    total = len(rows)
    breakdown = {
        "Positive": len(pos_texts),
        "Neutral": len(neu_texts),
        "Negative": len(neg_texts),
    }
    avg_conf = round(sum(r.confidence for r in rows) / total * 100.0, 1)
    pos_themes = _extract_top_terms(pos_texts, top_k=5)
    neg_themes = _extract_top_terms(neg_texts, top_k=5)

    representative_quotes = []
    for cls_name in ("Positive", "Negative", "Neutral"):
        cls_rows = sorted(
            [r for r in rows if r.sentiment == cls_name],
            key=lambda item: item.confidence,
            reverse=True,
        )
        if cls_rows:
            top_row = cls_rows[0]
            representative_quotes.append(
                {
                    "sentiment": cls_name,
                    "confidence_pct": top_row.confidence_pct,
                    "review_text": top_row.review_text,
                }
            )

    pos_pct = round(breakdown["Positive"] / total * 100.0, 1)
    neg_pct = round(breakdown["Negative"] / total * 100.0, 1)
    neu_pct = round(breakdown["Neutral"] / total * 100.0, 1)

    local_summary = (
        f"Across {total} analyzed customer reviews (mean model confidence {avg_conf}%), "
        f"sentiment is {pos_pct}% Positive ({breakdown['Positive']}), "
        f"{neu_pct}% Neutral ({breakdown['Neutral']}), and "
        f"{neg_pct}% Negative ({breakdown['Negative']}). "
    )
    if pos_themes:
        local_summary += f"Customers consistently highlight {', '.join(pos_themes[:4])}. "
    if neg_themes:
        local_summary += f"Primary friction points center on {', '.join(neg_themes[:4])}."

    gemini_prompt = (
        "You are an executive Customer Experience analyst. Summarize these customer review metrics "
        "in 3 concise sentences focusing on overall sentiment, strengths, and key risks.\n"
        f"Counts: {breakdown}, Avg Confidence: {avg_conf}%\n"
        f"Positive themes: {pos_themes}\nNegative themes: {neg_themes}\n"
        f"Sample quotes: {representative_quotes}"
    )
    llm_summary = _call_gemini(gemini_prompt)

    return {
        "engine": "Gemini LLM" if llm_summary else "Local NLP Engine",
        "total_analyzed": total,
        "avg_confidence_pct": avg_conf,
        "sentiment_breakdown": breakdown,
        "executive_summary": llm_summary or local_summary,
        "positive_themes": pos_themes,
        "negative_themes": neg_themes,
        "representative_quotes": representative_quotes,
    }


# 2. AI Root Cause Analysis
def analyze_root_causes() -> dict[str, Any]:
    neg_rows = list(FeedbackAnalysis.objects.filter(sentiment="Negative"))
    total_neg = len(neg_rows)

    if total_neg == 0:
        return {
            "engine": _genai_mode_label(),
            "total_negative_reviews": 0,
            "summary": "No negative customer reviews are currently stored in SQL.",
            "root_causes": [],
        }

    clusters: list[dict[str, Any]] = []
    matched_ids: set[int] = set()

    for bucket in ROOT_CAUSE_TAXONOMY:
        matched_rows: list[FeedbackAnalysis] = []
        for row in neg_rows:
            text_lower = row.review_text.lower()
            if any(re.search(rf"\b{re.escape(kw)}\b", text_lower) for kw in bucket["keywords"]):
                matched_rows.append(row)
                matched_ids.add(row.id)

        if matched_rows:
            share_pct = round((len(matched_rows) / total_neg) * 100.0, 1)
            avg_conf = round(sum(r.confidence for r in matched_rows) / len(matched_rows) * 100.0, 1)
            severity = "Critical" if share_pct >= 35 else ("High" if share_pct >= 20 else "Moderate")
            clusters.append(
                {
                    "id": bucket["id"],
                    "category": bucket["category"],
                    "department": bucket["department"],
                    "count": len(matched_rows),
                    "share_of_negative_pct": share_pct,
                    "avg_confidence_pct": avg_conf,
                    "severity": severity,
                    "top_keywords": _extract_top_terms([r.review_text for r in matched_rows], top_k=4),
                    "sample_reviews": [r.review_text for r in matched_rows[:3]],
                    "recommended_fix": bucket["recommendation"],
                }
            )

    unmatched_rows = [r for r in neg_rows if r.id not in matched_ids]
    if unmatched_rows:
        share_pct = round((len(unmatched_rows) / total_neg) * 100.0, 1)
        clusters.append(
            {
                "id": "other",
                "category": "General Dissatisfaction / Other",
                "department": "Operations",
                "count": len(unmatched_rows),
                "share_of_negative_pct": share_pct,
                "avg_confidence_pct": round(
                    sum(r.confidence for r in unmatched_rows) / len(unmatched_rows) * 100.0, 1
                ),
                "severity": "Moderate",
                "top_keywords": _extract_top_terms([r.review_text for r in unmatched_rows], top_k=4),
                "sample_reviews": [r.review_text for r in unmatched_rows[:2]],
                "recommended_fix": "Audit miscellaneous tickets for emerging product or experience issues.",
            }
        )

    clusters.sort(key=lambda item: item["count"], reverse=True)
    top_cause = clusters[0]
    local_summary = (
        f"Analyzed {total_neg} negative reviews. The leading root cause is "
        f"{top_cause['category']} ({top_cause['count']} reviews, {top_cause['share_of_negative_pct']}% of negative feedback)."
    )

    llm_summary = _call_gemini(
        "Summarize the top recurring root causes behind negative customer reviews in 2 concise sentences:\n"
        f"Total negative: {total_neg}\nClusters: {[{k: v for k, v in c.items() if k != 'sample_reviews'} for c in clusters]}"
    )

    return {
        "engine": "Gemini LLM" if llm_summary else "Local NLP Engine",
        "total_negative_reviews": total_neg,
        "summary": llm_summary or local_summary,
        "root_causes": clusters,
    }


# 3. AI Response Generator
def generate_customer_reply(
    review_text: str,
    sentiment: str = "",
    tone: str = "empathetic",
) -> dict[str, Any]:
    cleaned = review_text.strip()
    if not cleaned:
        raise ValueError("review_text cannot be empty.")

    tone = tone if tone in {"empathetic", "concise", "executive"} else "empathetic"
    text_lower = cleaned.lower()
    citations = _retrieve_rag_chunks(cleaned, top_k=2)

    if not sentiment:
        if any(w in text_lower for w in ("broken", "terrible", "awful", "crash", "ignored", "waste", "defective", "wrong")):
            sentiment = "Negative"
        elif any(w in text_lower for w in ("love", "fantastic", "great", "best", "excellent", "amazing", "recommend")):
            sentiment = "Positive"
        else:
            sentiment = "Neutral"

    if sentiment == "Positive":
        body = (
            "Thank you for sharing your positive feedback. We are glad our product and support experience "
            "met your expectations. Your comments have been shared with our team, and we look forward to serving you again."
        )
    elif sentiment == "Neutral":
        body = (
            "Thank you for taking the time to review your experience. We appreciate your candid feedback on what worked "
            "and where we can improve. If there is anything our support team can optimize for your setup, please reply to this thread."
        )
    else:
        resolution_steps = []
        if any(w in text_lower for w in ("broken", "defective", "damaged", "stopped working", "cheap")):
            resolution_steps.append(
                "We are initiating an immediate zero-cost replacement or full refund under our 30-day defective item guarantee, with a prepaid return label issued within 2 business hours."
            )
        if any(w in text_lower for w in ("refund", "ignored", "reply", "ticket", "email", "support", "service")):
            resolution_steps.append(
                "Your case has been escalated to a Tier-2 Customer Experience Lead under our priority 2-hour response protocol, and approved refunds settle within 3 to 5 business days."
            )
        if any(w in text_lower for w in ("shipping", "delivery", "wrong", "missing", "size", "late", "weeks")):
            resolution_steps.append(
                "We are dispatching the corrected item or missing components via Express courier within 24 hours and applying a courtesy credit for the transit inconvenience."
            )
        if any(w in text_lower for w in ("crash", "crashes", "crashing", "export", "bug", "error", "app", "portal")):
            resolution_steps.append(
                "Engineering has logged this export/app stability report for urgent triage. In the meantime, please update to the latest build and use direct CSV export as an immediate workaround."
            )
        if not resolution_steps:
            resolution_steps.append(
                "A senior specialist is reviewing your order details right now to provide either a full refund within 3 to 5 business days or an expedited replacement."
            )

        if tone == "concise":
            body = (
                "We apologize for the inconvenience with your recent experience. "
                + " ".join(resolution_steps)
                + " Please reply with your order ID so we can finalize this today."
            )
        elif tone == "executive":
            body = (
                "Dear Customer,\n\n"
                "On behalf of our Customer Experience leadership team, please accept our sincere apologies for the friction you encountered. "
                + " ".join(resolution_steps)
                + "\n\nPlease share your order reference so I can personally oversee resolution to completion."
            )
        else:
            body = (
                "Thank you for bringing this to our attention, and we sincerely apologize for the frustration this caused. "
                + " ".join(resolution_steps)
                + " Please share your order ID so we can resolve this for you right away."
            )

    policy_context = "\n".join(f"- [{c['doc_title']} / {c['section']}]: {c['excerpt']}" for c in citations)
    llm_reply = _call_gemini(
        f"Draft a professional, {tone}-tone customer support reply grounded strictly in these company policies.\n"
        f"Customer review ({sentiment}): {cleaned}\n"
        f"Relevant policies:\n{policy_context}"
    )

    return {
        "engine": "Gemini LLM" if llm_reply else "Local NLP Engine",
        "sentiment": sentiment,
        "tone": tone,
        "reply_text": llm_reply or body,
        "applied_policies": [
            {"doc_title": c["doc_title"], "section": c["section"]} for c in citations
        ],
    }


# 4. Conversational Analytics Assistant
def ask_analytics_assistant(question: str) -> dict[str, Any]:
    q = question.strip()
    if not q:
        raise ValueError("question cannot be empty.")

    stats = compute_dashboard_stats()
    root_data = analyze_root_causes()
    total = stats["total_reviews"]
    counts = stats["counts"]
    pcts = stats["percentages"]
    sources = stats["source_counts"]

    all_rows = list(FeedbackAnalysis.objects.all()[:1000])
    matched_reviews: list[dict[str, Any]] = []
    if all_rows:
        try:
            vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
            matrix = vec.fit_transform([r.review_text for r in all_rows] + [q])
            sims = cosine_similarity(matrix[-1:], matrix[:-1]).ravel()
            for idx in np.argsort(sims)[::-1][:3]:
                if sims[idx] > 0.05:
                    row = all_rows[int(idx)]
                    matched_reviews.append(
                        {
                            "id": row.id,
                            "sentiment": row.sentiment,
                            "confidence_pct": row.confidence_pct,
                            "review_text": row.review_text,
                        }
                    )
        except ValueError:
            pass

    q_lower = q.lower()
    if total == 0:
        answer = "There are currently 0 feedback records in the SQL database. Submit a review or upload a CSV to run analytics."
    elif any(w in q_lower for w in ("root", "cause", "complaint", "complaining", "problem", "why", "issue", "negative")):
        top_causes = root_data["root_causes"][:3]
        if top_causes:
            cause_lines = "; ".join(
                f"{c['category']} ({c['count']} reviews, {c['share_of_negative_pct']}%)"
                for c in top_causes
            )
            answer = (
                f"There are {counts['Negative']} negative reviews ({pcts['Negative']}% of {total} total). "
                f"Top recurring drivers: {cause_lines}."
            )
        else:
            answer = f"Out of {total} total reviews, 0 are currently classified as Negative."
    elif any(w in q_lower for w in ("source", "csv", "api", "web", "upload")):
        answer = (
            f"Across {total} stored reviews, ingestion sources are: "
            f"CSV Batch ({sources['csv']}), Web Form ({sources['web']}), and REST API ({sources['api']})."
        )
    elif any(w in q_lower for w in ("confidence", "accuracy", "model", "f1", "reliable")):
        meta = stats.get("model_metadata", {}).get("held_out_test_metrics", {})
        acc = meta.get("accuracy", "N/A")
        f1 = meta.get("macro_f1", "N/A")
        answer = (
            f"Mean prediction confidence across all {total} reviews is {stats['avg_confidence_pct']}% "
            f"(Positive: {stats['avg_confidence_by_sentiment']['Positive']}%, "
            f"Neutral: {stats['avg_confidence_by_sentiment']['Neutral']}%, "
            f"Negative: {stats['avg_confidence_by_sentiment']['Negative']}%). "
            f"Held-out LSTM test accuracy is {acc} with macro F1 {f1}."
        )
    elif matched_reviews:
        answer = (
            f"Found {len(matched_reviews)} closely matching reviews out of {total} stored records "
            f"(overall sentiment: {pcts['Positive']}% Positive, {pcts['Neutral']}% Neutral, {pcts['Negative']}% Negative). "
            f"Most relevant match ({matched_reviews[0]['sentiment']}, {matched_reviews[0]['confidence_pct']}%): "
            f"\"{matched_reviews[0]['review_text']}\""
        )
    else:
        top_driver = root_data["root_causes"][0]["category"] if root_data["root_causes"] else "None"
        answer = (
            f"Currently tracking {total} customer reviews with {stats['avg_confidence_pct']}% mean confidence: "
            f"{counts['Positive']} Positive ({pcts['Positive']}%), "
            f"{counts['Neutral']} Neutral ({pcts['Neutral']}%), and "
            f"{counts['Negative']} Negative ({pcts['Negative']}%). "
            f"Top negative driver: {top_driver}."
        )

    llm_answer = _call_gemini(
        "Answer the administrator's analytics question concisely using ONLY these live database facts.\n"
        f"Question: {q}\n"
        f"Stats: total={total}, counts={counts}, pcts={pcts}, avg_conf={stats['avg_confidence_pct']}%, sources={sources}\n"
        f"Root causes: {root_data['root_causes'][:4]}\n"
        f"Matched reviews: {matched_reviews}"
    )

    return {
        "engine": "Gemini LLM" if llm_answer else "Local NLP Engine",
        "question": q,
        "answer": llm_answer or answer,
        "supporting_metrics": {
            "total_reviews": total,
            "counts": counts,
            "percentages": pcts,
            "avg_confidence_pct": stats["avg_confidence_pct"],
        },
        "matched_reviews": matched_reviews,
    }


# 5. RAG-Based Knowledge Assistant
def ask_knowledge_assistant(question: str, top_k: int = 3) -> dict[str, Any]:
    q = question.strip()
    if not q:
        raise ValueError("question cannot be empty.")

    citations = _retrieve_rag_chunks(q, top_k=top_k)
    if not citations:
        return {
            "engine": _genai_mode_label(),
            "question": q,
            "answer": "No matching policy sections were found in the knowledge base for that query.",
            "citations": [],
        }

    top = citations[0]
    local_answer = f"Based on {top['doc_title']} ({top['section']}): {top['excerpt']}"
    if len(citations) > 1 and citations[1]["relevance_score"] >= 0.12:
        second = citations[1]
        local_answer += f" Additionally, per {second['doc_title']} ({second['section']}): {second['excerpt']}"

    context_block = "\n".join(
        f"[{c['doc_title']} - {c['section']}]: {c['excerpt']}" for c in citations
    )
    llm_answer = _call_gemini(
        "Answer the customer/support question accurately using ONLY the retrieved company policy excerpts below. "
        "Cite the policy document title.\n"
        f"Question: {q}\n\nPolicy Excerpts:\n{context_block}"
    )

    return {
        "engine": "Gemini LLM" if llm_answer else "Local NLP Engine",
        "question": q,
        "answer": llm_answer or local_answer,
        "citations": citations,
    }


# 6. AI Improvement Recommendations
def generate_recommendations() -> dict[str, Any]:
    stats = compute_dashboard_stats()
    root_data = analyze_root_causes()
    total = stats["total_reviews"]
    neg_pct = stats["percentages"]["Negative"]
    neu_pct = stats["percentages"]["Neutral"]

    recommendations: list[dict[str, Any]] = []
    for idx, cluster in enumerate(root_data["root_causes"][:4]):
        priority = "P1 · High Impact" if idx == 0 or cluster["share_of_negative_pct"] >= 30 else "P2 · Medium Impact"
        recommendations.append(
            {
                "priority": priority,
                "department": cluster["department"],
                "title": f"Resolve {cluster['category']}",
                "evidence": f"{cluster['count']} negative reviews ({cluster['share_of_negative_pct']}% of negative feedback)",
                "action_plan": cluster["recommended_fix"],
                "expected_impact": f"Addresses up to {cluster['share_of_negative_pct']}% of current negative sentiment volume.",
            }
        )

    if neu_pct >= 20 or not recommendations:
        recommendations.append(
            {
                "priority": "P3 · Optimization",
                "department": "Customer Success",
                "title": "Convert Neutral Customers to Promoters",
                "evidence": f"{stats['counts']['Neutral']} neutral reviews ({neu_pct}% of {total} total)",
                "action_plan": "Follow up with neutral reviewers using setup checklists and proactive onboarding tips.",
                "expected_impact": "Lifts overall positive conversion and repeat purchase retention.",
            }
        )

    summary = (
        f"Generated {len(recommendations)} prioritized recommendations based on {total} analyzed reviews "
        f"({neg_pct}% negative, {neu_pct}% neutral)."
    )

    llm_summary = _call_gemini(
        "Write a crisp 2-sentence executive action summary for these data-driven business recommendations:\n"
        f"{recommendations}"
    )

    return {
        "engine": "Gemini LLM" if llm_summary else "Local NLP Engine",
        "summary": llm_summary or summary,
        "recommendations": recommendations,
    }
