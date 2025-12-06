"""Detection modules for the AI Detector ensemble system."""

from app.modules.classifier import NeuralDiscriminator
from app.modules.statistical import BinocularsDetector
from app.modules.stylometry import StylometryAnalyst

__all__ = ["BinocularsDetector", "NeuralDiscriminator", "StylometryAnalyst"]

