"""
Binoculars statistical detector for AI-generated text.

Implements the Binoculars algorithm (Hans et al., 2024) which compares
perplexity ratios between an observer and performer language model.

Reference: https://arxiv.org/abs/2401.12070
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class BinocularsDetector:
    """
    Zero-shot AI text detector using dual language model perplexity comparison.

    The Binoculars score is calculated as:
        Score = log(PPL_observer) / log(PPL_performer)

    AI-generated text typically has lower perplexity on larger models,
    resulting in distinctive score patterns.
    """

    def __init__(
        self,
        observer_model_name: str = "gpt2",
        performer_model_name: str = "gpt2-medium",
        device: str | None = None,
    ):
        """
        Initialize the Binoculars detector.

        Args:
            observer_model_name: HuggingFace model ID for the observer (smaller model).
            performer_model_name: HuggingFace model ID for the performer (larger model).
            device: Compute device ('cuda', 'cpu', 'mps'). Auto-detected if None.
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.observer_model_name = observer_model_name
        self.performer_model_name = performer_model_name

        self.observer_model = None
        self.observer_tokenizer = None
        self.performer_model = None
        self.performer_tokenizer = None

    def load_models(self) -> None:
        """Load models and tokenizers if not already loaded (lazy initialization)."""
        if self.observer_model is None:
            self.observer_tokenizer = AutoTokenizer.from_pretrained(self.observer_model_name)
            if self.observer_tokenizer.pad_token is None:
                self.observer_tokenizer.pad_token = self.observer_tokenizer.eos_token
            self.observer_model = AutoModelForCausalLM.from_pretrained(
                self.observer_model_name
            ).to(self.device)
            self.observer_model.eval()

        if self.performer_model is None:
            self.performer_tokenizer = AutoTokenizer.from_pretrained(self.performer_model_name)
            if self.performer_tokenizer.pad_token is None:
                self.performer_tokenizer.pad_token = self.performer_tokenizer.eos_token
            self.performer_model = AutoModelForCausalLM.from_pretrained(
                self.performer_model_name
            ).to(self.device)
            self.performer_model.eval()

    def _calculate_perplexity(self, text: str, model, tokenizer) -> float:
        """
        Calculate log perplexity (cross-entropy loss) for text under a model.

        Args:
            text: Input text to evaluate.
            model: Language model for evaluation.
            tokenizer: Tokenizer corresponding to the model.

        Returns:
            Log perplexity (cross-entropy loss) value.
        """
        encodings = tokenizer(text, return_tensors="pt")
        input_ids = encodings.input_ids.to(self.device)

        with torch.no_grad():
            outputs = model(input_ids, labels=input_ids)

        return outputs.loss.item()

    def score(self, text: str) -> float:
        """
        Calculate the Binoculars score for input text.

        Args:
            text: Input text to analyze.

        Returns:
            Binoculars score (ratio of observer to performer log perplexity).
        """
        if not text:
            return 0.0

        self.load_models()

        loss_observer = self._calculate_perplexity(
            text, self.observer_model, self.observer_tokenizer
        )
        loss_performer = self._calculate_perplexity(
            text, self.performer_model, self.performer_tokenizer
        )

        if loss_performer == 0:
            return 0.0

        return loss_observer / loss_performer

