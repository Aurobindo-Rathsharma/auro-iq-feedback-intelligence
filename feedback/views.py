"""Django views and DRF REST API endpoints for Customer Feedback Intelligence."""

from __future__ import annotations

import csv
from pathlib import Path

from django.db.models import Q
from django.http import HttpRequest, HttpResponse
from django.shortcuts import render
from rest_framework import status
from rest_framework.decorators import api_view
from rest_framework.request import Request
from rest_framework.response import Response

from feedback.genai_service import (
    analyze_root_causes,
    ask_analytics_assistant,
    ask_knowledge_assistant,
    ensure_knowledge_base_seeded,
    generate_customer_reply,
    generate_recommendations,
    summarize_reviews,
)
from feedback.models import FeedbackAnalysis, KnowledgeDocument
from feedback.serializers import (
    BatchPredictRequestSerializer,
    FeedbackAnalysisSerializer,
    KnowledgeDocumentSerializer,
    PredictRequestSerializer,
    QuestionSerializer,
    ReplyGeneratorSerializer,
)
from feedback.services import (
    SentimentPredictor,
    compute_dashboard_stats,
    parse_csv_reviews,
    save_predictions,
)


def dashboard_view(request: HttpRequest) -> HttpResponse:
    """Render the main Customer Feedback Intelligence dashboard."""
    sentiment_filter = request.GET.get("sentiment", "").strip()
    search_query = request.GET.get("q", "").strip()

    records = FeedbackAnalysis.objects.all()
    if sentiment_filter in {"Positive", "Neutral", "Negative"}:
        records = records.filter(sentiment=sentiment_filter)
    if search_query:
        records = records.filter(
            Q(review_text__icontains=search_query) | Q(batch_name__icontains=search_query)
        )

    stats = compute_dashboard_stats()
    ensure_knowledge_base_seeded()
    context = {
        "stats": stats,
        "records": records[:100],
        "sentiment_filter": sentiment_filter,
        "search_query": search_query,
        "knowledge_docs": KnowledgeDocument.objects.all(),
        "genai_engine": "Gemini LLM" if getattr(__import__("django.conf").conf.settings, "GEMINI_API_KEY", "") else "Local NLP Engine",
    }
    return render(request, "feedback/dashboard.html", context)


def export_csv_view(request: HttpRequest) -> HttpResponse:
    """Export stored customer feedback analyses from SQL to CSV."""
    response = HttpResponse(content_type="text/csv")
    response["Content-Disposition"] = 'attachment; filename="feedback_analyses.csv"'

    writer = csv.writer(response)
    writer.writerow(
        [
            "id",
            "review_text",
            "sentiment",
            "confidence_pct",
            "prob_positive",
            "prob_neutral",
            "prob_negative",
            "source",
            "batch_name",
            "created_at",
        ]
    )
    for row in FeedbackAnalysis.objects.all().iterator():
        writer.writerow(
            [
                row.id,
                row.review_text,
                row.sentiment,
                row.confidence_pct,
                round(row.prob_positive, 4),
                round(row.prob_neutral, 4),
                round(row.prob_negative, 4),
                row.source,
                row.batch_name,
                row.created_at.isoformat(),
            ]
        )
    return response


@api_view(["POST"])
def api_predict(request: Request) -> Response:
    """Classify a single customer review and optionally persist it in SQL."""
    serializer = PredictRequestSerializer(data=request.data)
    if not serializer.is_valid():
        return Response(
            {"error": "Invalid input.", "details": serializer.errors},
            status=status.HTTP_400_BAD_REQUEST,
        )

    review_text = serializer.validated_data["review_text"]
    should_save = serializer.validated_data["save"]
    source = request.data.get("source", FeedbackAnalysis.Source.API)
    if source not in {
        FeedbackAnalysis.Source.WEB,
        FeedbackAnalysis.Source.API,
    }:
        source = FeedbackAnalysis.Source.API

    try:
        predictor = SentimentPredictor.get_instance()
        result = predictor.predict_single(review_text)
    except ValueError as exc:
        return Response({"error": str(exc)}, status=status.HTTP_400_BAD_REQUEST)
    except FileNotFoundError as exc:
        return Response({"error": str(exc)}, status=status.HTTP_503_SERVICE_UNAVAILABLE)

    payload = result.to_dict()
    if should_save:
        saved = save_predictions([result], source=source)[0]
        payload["id"] = saved.id
        payload["source"] = saved.source
        payload["created_at"] = saved.created_at.isoformat()

    return Response(payload, status=status.HTTP_200_OK)


@api_view(["POST"])
def api_batch_predict(request: Request) -> Response:
    """Classify either a JSON list of reviews or an uploaded CSV file."""
    uploaded_file = request.FILES.get("file")

    if uploaded_file is not None:
        if not uploaded_file.name.lower().endswith(".csv"):
            return Response(
                {"error": "Please upload a valid .csv file."},
                status=status.HTTP_400_BAD_REQUEST,
            )
        try:
            reviews, skipped, detected_column = parse_csv_reviews(uploaded_file)
        except ValueError as exc:
            return Response({"error": str(exc)}, status=status.HTTP_400_BAD_REQUEST)
        batch_name = Path(uploaded_file.name).name
        source = FeedbackAnalysis.Source.CSV
        should_save = True
    else:
        serializer = BatchPredictRequestSerializer(data=request.data)
        if not serializer.is_valid():
            return Response(
                {"error": "Invalid batch payload.", "details": serializer.errors},
                status=status.HTTP_400_BAD_REQUEST,
            )
        raw_reviews = serializer.validated_data["reviews"]
        reviews = [r.strip() for r in raw_reviews if isinstance(r, str) and r.strip()]
        skipped = len(raw_reviews) - len(reviews)
        if not reviews:
            return Response(
                {"error": "All provided reviews were empty."},
                status=status.HTTP_400_BAD_REQUEST,
            )
        detected_column = "reviews"
        batch_name = serializer.validated_data["batch_name"]
        source = FeedbackAnalysis.Source.API
        should_save = serializer.validated_data["save"]

    try:
        predictor = SentimentPredictor.get_instance()
        results = predictor.predict_batch(reviews)
    except ValueError as exc:
        return Response({"error": str(exc)}, status=status.HTTP_400_BAD_REQUEST)
    except FileNotFoundError as exc:
        return Response({"error": str(exc)}, status=status.HTTP_503_SERVICE_UNAVAILABLE)

    saved_records = save_predictions(results, source=source, batch_name=batch_name) if should_save else []

    breakdown = {"Positive": 0, "Neutral": 0, "Negative": 0}
    for res in results:
        breakdown[res.sentiment] += 1

    response_items = []
    for idx, res in enumerate(results[:200]):
        item = res.to_dict()
        if idx < len(saved_records):
            item["id"] = saved_records[idx].id
            item["created_at"] = saved_records[idx].created_at.isoformat()
        response_items.append(item)

    return Response(
        {
            "processed_count": len(results),
            "skipped_empty_count": skipped,
            "detected_column": detected_column,
            "batch_name": batch_name,
            "breakdown": breakdown,
            "results": response_items,
        },
        status=status.HTTP_200_OK,
    )


@api_view(["GET"])
def api_history(request: Request) -> Response:
    """Return historical sentiment analysis records stored in SQL."""
    sentiment_filter = request.query_params.get("sentiment", "").strip()
    search_query = request.query_params.get("q", "").strip()
    try:
        limit = min(max(int(request.query_params.get("limit", 100)), 1), 500)
    except ValueError:
        limit = 100

    queryset = FeedbackAnalysis.objects.all()
    if sentiment_filter in {"Positive", "Neutral", "Negative"}:
        queryset = queryset.filter(sentiment=sentiment_filter)
    if search_query:
        queryset = queryset.filter(
            Q(review_text__icontains=search_query) | Q(batch_name__icontains=search_query)
        )

    serializer = FeedbackAnalysisSerializer(queryset[:limit], many=True)
    return Response(
        {
            "count": queryset.count(),
            "results": serializer.data,
        },
        status=status.HTTP_200_OK,
    )


@api_view(["DELETE"])
def api_delete_record(request: Request, pk: int) -> Response:
    """Delete a single feedback analysis record."""
    deleted, _ = FeedbackAnalysis.objects.filter(pk=pk).delete()
    if not deleted:
        return Response({"error": "Record not found."}, status=status.HTTP_404_NOT_FOUND)
    return Response({"deleted_id": pk}, status=status.HTTP_200_OK)


@api_view(["GET"])
def api_stats(request: Request) -> Response:
    """Return aggregate sentiment analytics and held-out model metrics."""
    return Response(compute_dashboard_stats(), status=status.HTTP_200_OK)


@api_view(["POST", "GET"])
def api_genai_summarize(request: Request) -> Response:
    """GenAI Feature 1: Summarize customer reviews into executive insights."""
    sentiment_filter = str(
        request.data.get("sentiment", request.query_params.get("sentiment", ""))
    ).strip()
    try:
        limit = min(max(int(request.data.get("limit", 500)), 1), 2000)
    except (TypeError, ValueError):
        limit = 500
    return Response(
        summarize_reviews(sentiment_filter=sentiment_filter, limit=limit),
        status=status.HTTP_200_OK,
    )


@api_view(["GET", "POST"])
def api_genai_root_causes(request: Request) -> Response:
    """GenAI Feature 2: Identify recurring drivers behind negative reviews."""
    return Response(analyze_root_causes(), status=status.HTTP_200_OK)


@api_view(["POST"])
def api_genai_generate_reply(request: Request) -> Response:
    """GenAI Feature 3: Draft a professional, policy-grounded response to a review."""
    serializer = ReplyGeneratorSerializer(data=request.data)
    if not serializer.is_valid():
        return Response(
            {"error": "Invalid reply request.", "details": serializer.errors},
            status=status.HTTP_400_BAD_REQUEST,
        )

    data = serializer.validated_data
    review_text = str(data.get("review_text", "")).strip()
    sentiment = str(data.get("sentiment", "")).strip()
    tone = str(data.get("tone", "empathetic"))

    if data.get("feedback_id"):
        record = FeedbackAnalysis.objects.filter(pk=data["feedback_id"]).first()
        if not record:
            return Response({"error": "Feedback record not found."}, status=status.HTTP_404_NOT_FOUND)
        review_text = record.review_text
        sentiment = sentiment or record.sentiment

    result = generate_customer_reply(review_text=review_text, sentiment=sentiment, tone=tone)
    return Response(result, status=status.HTTP_200_OK)


@api_view(["POST"])
def api_genai_ask_analytics(request: Request) -> Response:
    """GenAI Feature 4: Conversational Analytics Assistant for administrators."""
    serializer = QuestionSerializer(data=request.data)
    if not serializer.is_valid():
        return Response(
            {"error": "Invalid question.", "details": serializer.errors},
            status=status.HTTP_400_BAD_REQUEST,
        )
    return Response(
        ask_analytics_assistant(serializer.validated_data["question"]),
        status=status.HTTP_200_OK,
    )


@api_view(["POST"])
def api_genai_rag(request: Request) -> Response:
    """GenAI Feature 5: RAG-Based Knowledge Assistant over company policy documents."""
    serializer = QuestionSerializer(data=request.data)
    if not serializer.is_valid():
        return Response(
            {"error": "Invalid question.", "details": serializer.errors},
            status=status.HTTP_400_BAD_REQUEST,
        )
    return Response(
        ask_knowledge_assistant(serializer.validated_data["question"]),
        status=status.HTTP_200_OK,
    )


@api_view(["GET", "POST"])
def api_genai_knowledge_docs(request: Request) -> Response:
    """List or add company policy documents for the RAG Knowledge Assistant."""
    ensure_knowledge_base_seeded()
    if request.method == "GET":
        docs = KnowledgeDocument.objects.all()
        return Response(KnowledgeDocumentSerializer(docs, many=True).data, status=status.HTTP_200_OK)

    serializer = KnowledgeDocumentSerializer(data=request.data)
    if not serializer.is_valid():
        return Response(
            {"error": "Invalid knowledge document.", "details": serializer.errors},
            status=status.HTTP_400_BAD_REQUEST,
        )
    doc = serializer.save()
    return Response(KnowledgeDocumentSerializer(doc).data, status=status.HTTP_201_CREATED)


@api_view(["GET", "POST"])
def api_genai_recommendations(request: Request) -> Response:
    """GenAI Feature 6: Actionable business improvement recommendations."""
    return Response(generate_recommendations(), status=status.HTTP_200_OK)

