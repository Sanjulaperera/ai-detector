"""
Ensemble detector combining multiple AI detection approaches.

This module orchestrates three detection paths:
- Statistical (Binoculars): Zero-shot perplexity-based detection
- Neural (DeBERTa): Supervised classification
- Stylometric: Linguistic feature analysis
"""

from typing import Any

import numpy as np

from app.modules.statistical import BinocularsDetector
from app.modules.stylometry import StylometryAnalyst
from app.modules.classifier import NeuralDiscriminator


# Detection threshold for AI classification
DETECTION_THRESHOLD = 0.5

# Burstiness threshold for stylometric scoring
BURSTINESS_THRESHOLD = 10.0

# High perplexity threshold for weight adjustment
HIGH_PERPLEXITY_THRESHOLD = 100.0

# Default ensemble weights
DEFAULT_WEIGHTS = {
    "binoculars": 0.4,
    "neural": 0.4,
    "stylometry": 0.2,
}


def _sanitize_float(value: float, default: float = 0.0) -> float:
    """Sanitize a float value to ensure JSON compatibility."""
    if np.isnan(value) or np.isinf(value):
        return default
    return float(value)


class EnsembleDetector:
    """
    Hybrid ensemble detector for AI-generated text.

    Combines statistical, neural, and stylometric analysis with
    dynamic weighting based on text perplexity.
    """

    def __init__(self):
        self.statistical = BinocularsDetector()
        self.stylometry = StylometryAnalyst()
        self.neural = NeuralDiscriminator()

    def _calculate_stylometric_score(self, burstiness: float) -> float:
        """
        Convert burstiness to an AI probability score.

        Low burstiness (uniform sentence complexity) suggests AI generation.
        """
        if burstiness < BURSTINESS_THRESHOLD:
            return 0.8
        return 0.2

    def _get_adjusted_weights(self, perplexity: float) -> dict[str, float]:
        """
        Adjust ensemble weights based on text perplexity.

        High perplexity reduces neural discriminator weight since
        the model may be less reliable on unusual text.
        """
        weights = DEFAULT_WEIGHTS.copy()

        if perplexity > HIGH_PERPLEXITY_THRESHOLD:
            weights["neural"] *= 0.5
            weights["binoculars"] *= 1.2
            total = sum(weights.values())
            weights = {k: v / total for k, v in weights.items()}

        return weights

    def predict(self, text: str) -> dict[str, Any]:
        """
        Run the full ensemble detection pipeline.

        Args:
            text: Input text to analyze.

        Returns:
            Dictionary containing:
                - final_score: Weighted ensemble score (0=human, 1=AI)
                - verdict: Human-readable classification
                - details: Component scores and metrics
        """
        # Path A: Statistical detection (Binoculars)
        binoculars_score = self.statistical.score(text)

        # Path B: Stylometric analysis
        ppl_scorer = lambda sent: self.statistical._calculate_perplexity(
            sent, self.statistical.observer_model, self.statistical.observer_tokenizer
        )

        burstiness = self.stylometry.calculate_burstiness(text, ppl_scorer)
        metrics = {
            "ttr": self.stylometry.calculate_ttr(text),
            "entropy": self.stylometry.calculate_entropy(text),
            "burstiness": burstiness,
        }
        stylometric_score = self._calculate_stylometric_score(burstiness)

        # Path C: Neural discriminator
        neural_score = self.neural.predict(text)

        # Calculate perplexity for weight adjustment
        text_ppl_log = self.statistical._calculate_perplexity(
            text, self.statistical.observer_model, self.statistical.observer_tokenizer
        )
        text_ppl = _sanitize_float(np.exp(text_ppl_log), default=100000.0)

        # Get adjusted weights and sanitize component scores
        weights = self._get_adjusted_weights(text_ppl)
        binoculars_score = _sanitize_float(binoculars_score)
        neural_score = _sanitize_float(neural_score)

        # Weighted fusion
        final_score = (
            weights["binoculars"] * binoculars_score +
            weights["neural"] * neural_score +
            weights["stylometry"] * stylometric_score
        )
        final_score = _sanitize_float(final_score)

        # Sanitize metrics for JSON serialization
        metrics = {k: _sanitize_float(v) for k, v in metrics.items()}

        return {
            "final_score": final_score,
            "verdict": "AI-Generated" if final_score > DETECTION_THRESHOLD else "Human-Written",
            "details": {
                "binoculars_score": binoculars_score,
                "neural_score": neural_score,
                "stylometric_score": stylometric_score,
                "metrics": metrics,
                "perplexity": text_ppl,
            },
        }

