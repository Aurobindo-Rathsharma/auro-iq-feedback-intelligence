"""URL routes for web dashboard and REST API endpoints."""

from django.urls import path

from feedback import views

urlpatterns = [
    path("", views.dashboard_view, name="dashboard"),
    path("export/csv/", views.export_csv_view, name="export_csv"),
    path("api/predict/", views.api_predict, name="api_predict"),
    path("api/batch-predict/", views.api_batch_predict, name="api_batch_predict"),
    path("api/history/", views.api_history, name="api_history"),
    path("api/history/<int:pk>/", views.api_delete_record, name="api_delete_record"),
    path("api/stats/", views.api_stats, name="api_stats"),
    path("api/genai/summarize/", views.api_genai_summarize, name="api_genai_summarize"),
    path("api/genai/root-causes/", views.api_genai_root_causes, name="api_genai_root_causes"),
    path("api/genai/generate-reply/", views.api_genai_generate_reply, name="api_genai_generate_reply"),
    path("api/genai/ask/", views.api_genai_ask_analytics, name="api_genai_ask"),
    path("api/genai/rag/", views.api_genai_rag, name="api_genai_rag"),
    path("api/genai/knowledge-docs/", views.api_genai_knowledge_docs, name="api_genai_knowledge_docs"),
    path("api/genai/recommendations/", views.api_genai_recommendations, name="api_genai_recommendations"),
]
