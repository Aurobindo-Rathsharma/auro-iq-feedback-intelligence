"""Automated tests for ML sentiment prediction, REST APIs, CSV upload, and dashboard."""

from __future__ import annotations

from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase
from django.urls import reverse

from feedback.models import FeedbackAnalysis, KnowledgeDocument


class SentimentApiAndDashboardTests(TestCase):
    def test_dashboard_renders_successfully(self) -> None:
        response = self.client.get(reverse("dashboard"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Auro IQ")
        self.assertContains(response, "Sentiment Distribution")

    def test_predict_positive_review(self) -> None:
        response = self.client.post(
            reverse("api_predict"),
            data={"review_text": "Absolutely fantastic product! Fast shipping and great quality."},
            content_type="application/json",
        )
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["sentiment"], "Positive")
        self.assertGreater(payload["confidence"], 0.5)
        self.assertEqual(FeedbackAnalysis.objects.count(), 1)

    def test_predict_negative_review(self) -> None:
        response = self.client.post(
            reverse("api_predict"),
            data={"review_text": "Terrible quality. It arrived broken and support ignored my refund request."},
            content_type="application/json",
        )
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["sentiment"], "Negative")
        self.assertGreater(payload["confidence"], 0.5)

    def test_predict_neutral_review(self) -> None:
        response = self.client.post(
            reverse("api_predict"),
            data={"review_text": "The product is okay, nothing special. It works as described."},
            content_type="application/json",
        )
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["sentiment"], "Neutral")
        self.assertGreater(payload["confidence"], 0.5)

    def test_predict_empty_input_rejected(self) -> None:
        for bad_input in ["", "   ", "!!!"]:
            response = self.client.post(
                reverse("api_predict"),
                data={"review_text": bad_input},
                content_type="application/json",
            )
            self.assertEqual(response.status_code, 400)
        self.assertEqual(FeedbackAnalysis.objects.count(), 0)

    def test_csv_batch_upload_and_stats(self) -> None:
        csv_content = (
            b"id,review_text\n"
            b"1,Amazing quality and fast delivery love it!\n"
            b"2,Awful service completely broken on arrival.\n"
            b"3,Average item works fine for basic use.\n"
            b"4,\n"
            b'5,"   "\n'
        )
        uploaded = SimpleUploadedFile("test_reviews.csv", csv_content, content_type="text/csv")
        response = self.client.post(reverse("api_batch_predict"), {"file": uploaded})
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["processed_count"], 3)
        self.assertEqual(payload["skipped_empty_count"], 2)
        self.assertEqual(FeedbackAnalysis.objects.count(), 3)

        stats_res = self.client.get(reverse("api_stats"))
        self.assertEqual(stats_res.status_code, 200)
        stats = stats_res.json()
        self.assertEqual(stats["total_reviews"], 3)

    def test_history_filtering_and_delete(self) -> None:
        self.client.post(
            reverse("api_predict"),
            data={"review_text": "Excellent product and amazing support!"},
            content_type="application/json",
        )
        self.client.post(
            reverse("api_predict"),
            data={"review_text": "Terrible waste of money, completely useless."},
            content_type="application/json",
        )

        hist_res = self.client.get(reverse("api_history"), {"sentiment": "Positive"})
        self.assertEqual(hist_res.status_code, 200)
        hist_data = hist_res.json()
        self.assertEqual(hist_data["count"], 1)
        record_id = hist_data["results"][0]["id"]

        del_res = self.client.delete(reverse("api_delete_record", kwargs={"pk": record_id}))
        self.assertEqual(del_res.status_code, 200)
        self.assertEqual(FeedbackAnalysis.objects.count(), 1)


class GenAIFeaturesTests(TestCase):
    def setUp(self) -> None:
        FeedbackAnalysis.objects.create(
            review_text="Absolutely love this product! Setup took two minutes and support was great.",
            cleaned_text="absolutely love this product setup took two minutes and support was great",
            sentiment="Positive",
            confidence=0.98,
            prob_positive=0.98,
            prob_neutral=0.01,
            prob_negative=0.01,
            source="web",
        )
        self.neg_record = FeedbackAnalysis.objects.create(
            review_text="The item arrived broken and customer support ignored my refund emails.",
            cleaned_text="the item arrived broken and customer support ignored my refund emails",
            sentiment="Negative",
            confidence=0.96,
            prob_positive=0.01,
            prob_neutral=0.03,
            prob_negative=0.96,
            source="csv",
            batch_name="batch.csv",
        )
        FeedbackAnalysis.objects.create(
            review_text="Mobile app crashes whenever I try to export a report.",
            cleaned_text="mobile app crashes whenever i try to export a report",
            sentiment="Negative",
            confidence=0.93,
            prob_positive=0.02,
            prob_neutral=0.05,
            prob_negative=0.93,
            source="api",
        )

    def test_genai_review_summarization(self) -> None:
        res = self.client.post(
            reverse("api_genai_summarize"),
            data={},
            content_type="application/json",
        )
        self.assertEqual(res.status_code, 200)
        payload = res.json()
        self.assertEqual(payload["total_analyzed"], 3)
        self.assertIn("Positive", payload["executive_summary"])
        self.assertTrue(len(payload["representative_quotes"]) >= 2)

    def test_genai_root_cause_analysis(self) -> None:
        res = self.client.get(reverse("api_genai_root_causes"))
        self.assertEqual(res.status_code, 200)
        payload = res.json()
        self.assertEqual(payload["total_negative_reviews"], 2)
        categories = {c["id"] for c in payload["root_causes"]}
        self.assertIn("defects", categories)
        self.assertIn("software", categories)

    def test_genai_reply_generator_from_record_and_text(self) -> None:
        res = self.client.post(
            reverse("api_genai_generate_reply"),
            data={"feedback_id": self.neg_record.id, "tone": "empathetic"},
            content_type="application/json",
        )
        self.assertEqual(res.status_code, 200)
        payload = res.json()
        self.assertEqual(payload["sentiment"], "Negative")
        self.assertIn("refund", payload["reply_text"].lower())
        self.assertTrue(len(payload["applied_policies"]) >= 1)

        bad_res = self.client.post(
            reverse("api_genai_generate_reply"),
            data={"review_text": "   "},
            content_type="application/json",
        )
        self.assertEqual(bad_res.status_code, 400)

    def test_genai_conversational_analytics_assistant(self) -> None:
        res = self.client.post(
            reverse("api_genai_ask"),
            data={"question": "What are the main negative complaints?"},
            content_type="application/json",
        )
        self.assertEqual(res.status_code, 200)
        payload = res.json()
        self.assertIn("negative", payload["answer"].lower())
        self.assertEqual(payload["supporting_metrics"]["total_reviews"], 3)

        empty_res = self.client.post(
            reverse("api_genai_ask"),
            data={"question": ""},
            content_type="application/json",
        )
        self.assertEqual(empty_res.status_code, 400)

    def test_genai_rag_knowledge_assistant_and_doc_indexing(self) -> None:
        res = self.client.post(
            reverse("api_genai_rag"),
            data={"question": "How long do refunds take and what happens for damaged items?"},
            content_type="application/json",
        )
        self.assertEqual(res.status_code, 200)
        payload = res.json()
        self.assertTrue(len(payload["citations"]) >= 1)
        self.assertIn("refund", payload["answer"].lower())

        add_res = self.client.post(
            reverse("api_genai_knowledge_docs"),
            data={
                "title": "VIP Priority Shipping Policy",
                "category": "Logistics & SLA",
                "content": "## VIP Tier\nVIP members receive complimentary overnight courier replacement.",
            },
            content_type="application/json",
        )
        self.assertEqual(add_res.status_code, 201)
        self.assertTrue(KnowledgeDocument.objects.filter(title="VIP Priority Shipping Policy").exists())

    def test_genai_improvement_recommendations(self) -> None:
        res = self.client.get(reverse("api_genai_recommendations"))
        self.assertEqual(res.status_code, 200)
        payload = res.json()
        self.assertTrue(len(payload["recommendations"]) >= 1)
        self.assertIn("priority", payload["recommendations"][0])

