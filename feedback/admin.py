"""Django admin registration for FeedbackAnalysis."""

from django.contrib import admin

from .models import FeedbackAnalysis, KnowledgeDocument


@admin.register(FeedbackAnalysis)
class FeedbackAnalysisAdmin(admin.ModelAdmin):
    list_display = ("id", "sentiment", "confidence_pct", "source", "batch_name", "created_at")
    list_filter = ("sentiment", "source", "created_at")
    search_fields = ("review_text", "batch_name")
    readonly_fields = ("created_at",)


@admin.register(KnowledgeDocument)
class KnowledgeDocumentAdmin(admin.ModelAdmin):
    list_display = ("id", "title", "category", "updated_at")
    list_filter = ("category",)
    search_fields = ("title", "content")

