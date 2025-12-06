"""Tests for AI Detector API and components."""

from fastapi.testclient import TestClient

from app.main import app
from app.preprocessing import normalize_text
from app.modules.stylometry import StylometryAnalyst


client = TestClient(app)


class TestPreprocessing:
    """Tests for text preprocessing/sanitization."""

    def test_removes_zero_width_characters(self):
        """Verify zero-width characters are stripped from text."""
        raw = "Hello\u200bWorld"
        cleaned = normalize_text(raw)
        assert cleaned == "HelloWorld"


class TestStylometry:
    """Tests for stylometric feature extraction."""

    def test_type_token_ratio(self):
        """TTR should equal unique words / total words."""
        analyst = StylometryAnalyst()
        text = "Word word word."
        ttr = analyst.calculate_ttr(text)
        # 1 unique word ("word") / 3 total words = 0.333...
        assert ttr == 1.0 / 3.0

    def test_burstiness_with_constant_perplexity(self):
        """Burstiness should be 0 when all sentences have equal perplexity."""
        analyst = StylometryAnalyst()
        scorer = lambda x: 10.0
        burstiness = analyst.calculate_burstiness("Sentence one. Sentence two.", scorer)
        assert burstiness == 0.0


class TestAPI:
    """Tests for API endpoints."""

    def test_detect_endpoint_returns_expected_fields(self, mocker):
        """Verify /detect returns required response fields."""
        mock_detector = mocker.Mock()
        mock_detector.predict.return_value = {
            "final_score": 0.88,
            "verdict": "AI-Generated",
            "details": {
                "binoculars_score": 0.85,
                "neural_score": 0.9,
                "stylometric_score": 0.8,
                "metrics": {},
                "perplexity": 50.0,
            },
        }
        mocker.patch("app.main.detector", mock_detector)

        response = client.post("/detect", json={"text": "This is a test text."})

        assert response.status_code == 200
        data = response.json()
        assert "final_score" in data
        assert "verdict" in data
        assert data["details"]["binoculars_score"] == 0.85
        assert data["details"]["neural_score"] == 0.9

    def test_empty_text_returns_400(self):
        """Empty or whitespace-only text should return 400 error."""
        response = client.post("/detect", json={"text": "   "})
        assert response.status_code == 400

