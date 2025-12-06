"""Pytest configuration and shared fixtures for AI Detector tests."""

import pytest


@pytest.fixture
def mock_transformers(mocker):
    """Mock transformers to prevent model loading during tests."""
    mocker.patch("transformers.AutoTokenizer.from_pretrained")
    mocker.patch("transformers.AutoModelForCausalLM.from_pretrained")
    mocker.patch("transformers.AutoModelForSequenceClassification.from_pretrained")


@pytest.fixture
def sample_text_human():
    """Sample human-written text with varied sentence structure."""
    return "The quick brown fox jumps over the lazy dog. This is a very varied sentence structure! Indeed."


@pytest.fixture
def sample_text_ai():
    """Sample AI-like text with repetitive patterns."""
    return "The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog."

