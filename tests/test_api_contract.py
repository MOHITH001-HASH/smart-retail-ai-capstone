from fastapi.testclient import TestClient

from app.main import app


def test_health_route_exists_without_models():
    # Route registration can be checked without entering FastAPI's model-loading lifespan.
    paths = {route.path for route in app.routes}
    assert "/health" in paths
    assert "/classify-product" in paths
    assert "/analyze-sentiment" in paths
    assert "/chatbot" in paths
    assert "/recognize-face" in paths
    assert "/dashboard/stats" in paths
    assert "/chatbot/feedback" in paths
    assert "/monitoring/summary" in paths
    assert "/ws/recognize-face" in paths
