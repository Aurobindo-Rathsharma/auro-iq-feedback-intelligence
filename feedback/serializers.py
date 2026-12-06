"""Django REST Framework serializers for sentiment prediction and history APIs."""

from rest_framework import serializers

from feedback.models import FeedbackAnalysis, KnowledgeDocument
from ml.preprocess import clean_text


class PredictRequestSerializer(serializers.Serializer):
    review_text = serializers.CharField(
        required=True,
        allow_blank=True,
        trim_whitespace=True,
        help_text="Customer feedback text to classify.",
    )
    save = serializers.BooleanField(
        required=False,
        default=True,
        help_text="Whether to persist this prediction to SQL.",
    )

    def validate_review_text(self, value: str) -> str:
        if not value or not value.strip():
            raise serializers.ValidationError("review_text cannot be empty.")
        if not clean_text(value):
            raise serializers.ValidationError(
                "review_text must contain alphanumeric words."
            )
        return value.strip()


class BatchPredictRequestSerializer(serializers.Serializer):
    reviews = serializers.ListField(
        child=serializers.CharField(allow_blank=True),
        required=True,
        allow_empty=False,
        max_length=5000,
    )
    batch_name = serializers.CharField(required=False, allow_blank=True, default="api-batch")
    save = serializers.BooleanField(required=False, default=True)


class FeedbackAnalysisSerializer(serializers.ModelSerializer):
    confidence_pct = serializers.FloatField(read_only=True)
    probabilities = serializers.SerializerMethodField()

    class Meta:
        model = FeedbackAnalysis
        fields = [
            "id",
            "review_text",
            "sentiment",
            "confidence",
            "confidence_pct",
            "probabilities",
            "source",
            "batch_name",
            "created_at",
        ]

    def get_probabilities(self, obj: FeedbackAnalysis) -> dict[str, float]:
        return {
            "Negative": round(obj.prob_negative, 4),
            "Neutral": round(obj.prob_neutral, 4),
            "Positive": round(obj.prob_positive, 4),
        }


class ReplyGeneratorSerializer(serializers.Serializer):
    feedback_id = serializers.IntegerField(required=False)
    review_text = serializers.CharField(required=False, allow_blank=True)
    sentiment = serializers.CharField(required=False, allow_blank=True, default="")
    tone = serializers.ChoiceField(
        choices=["empathetic", "concise", "executive"],
        required=False,
        default="empathetic",
    )

    def validate(self, attrs: dict) -> dict:
        if not attrs.get("feedback_id") and not str(attrs.get("review_text", "")).strip():
            raise serializers.ValidationError("Provide either feedback_id or non-empty review_text.")
        return attrs


class QuestionSerializer(serializers.Serializer):
    question = serializers.CharField(required=True, allow_blank=True, trim_whitespace=True)

    def validate_question(self, value: str) -> str:
        if not value or not value.strip():
            raise serializers.ValidationError("question cannot be empty.")
        return value.strip()


class KnowledgeDocumentSerializer(serializers.ModelSerializer):
    class Meta:
        model = KnowledgeDocument
        fields = ["id", "title", "category", "content", "updated_at"]

