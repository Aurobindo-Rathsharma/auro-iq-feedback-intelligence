"""SQL models for storing customer feedback and sentiment predictions."""

from django.db import models


class FeedbackAnalysis(models.Model):
    class Sentiment(models.TextChoices):
        POSITIVE = "Positive", "Positive"
        NEUTRAL = "Neutral", "Neutral"
        NEGATIVE = "Negative", "Negative"

    class Source(models.TextChoices):
        WEB = "web", "Web Form"
        CSV = "csv", "CSV Upload"
        API = "api", "REST API"

    review_text = models.TextField()
    cleaned_text = models.TextField(blank=True)
    sentiment = models.CharField(max_length=16, choices=Sentiment.choices, db_index=True)
    confidence = models.FloatField()
    prob_negative = models.FloatField(default=0.0)
    prob_neutral = models.FloatField(default=0.0)
    prob_positive = models.FloatField(default=0.0)
    source = models.CharField(
        max_length=16,
        choices=Source.choices,
        default=Source.WEB,
        db_index=True,
    )
    batch_name = models.CharField(max_length=120, blank=True, default="")
    created_at = models.DateTimeField(auto_now_add=True, db_index=True)

    class Meta:
        ordering = ["-created_at", "-id"]
        verbose_name = "Feedback Analysis"
        verbose_name_plural = "Feedback Analyses"

    def __str__(self) -> str:
        snippet = (self.review_text[:45] + "...") if len(self.review_text) > 45 else self.review_text
        return f"[{self.sentiment} {self.confidence:.1%}] {snippet}"

    @property
    def confidence_pct(self) -> float:
        return round(self.confidence * 100.0, 2)


class KnowledgeDocument(models.Model):
    """Company policy and SLA documents indexed by the RAG Knowledge Assistant."""

    title = models.CharField(max_length=160, unique=True)
    category = models.CharField(max_length=60, default="Policy")
    content = models.TextField()
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["title"]
        verbose_name = "Knowledge Document"
        verbose_name_plural = "Knowledge Documents"

    def __str__(self) -> str:
        return f"{self.title} ({self.category})"

