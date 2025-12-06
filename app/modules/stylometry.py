"""
Stylometric analysis for AI text detection.

Provides linguistic feature extraction including:
- Type-Token Ratio (TTR): Lexical diversity measure
- Shannon Entropy: Word distribution randomness
- Burstiness: Variance in sentence-level complexity

These features capture writing patterns that differ between
human and AI-generated text.
"""

import re
from collections import Counter
from typing import Callable

import numpy as np
import scipy.stats


class StylometryAnalyst:
    """Extracts stylometric features for AI detection."""

    def _tokenize_words(self, text: str) -> list[str]:
        """Tokenize text into lowercase words."""
        return re.findall(r'\b\w+\b', text.lower())

    def _split_sentences(self, text: str) -> list[str]:
        """Split text into sentences using punctuation boundaries."""
        return re.split(r'(?<=[.!?])\s+', text)

    def calculate_ttr(self, text: str) -> float:
        """
        Calculate Type-Token Ratio (lexical diversity).

        TTR = unique_words / total_words

        Higher values indicate greater vocabulary diversity.
        AI text often shows lower TTR due to repetitive patterns.
        """
        words = self._tokenize_words(text)
        if not words:
            return 0.0
        return len(set(words)) / len(words)

    def calculate_entropy(self, text: str) -> float:
        """
        Calculate Shannon entropy of word distribution.

        Higher entropy indicates more uniform word usage.
        AI text may show different entropy patterns than human writing.
        """
        words = self._tokenize_words(text)
        if not words:
            return 0.0

        counts = Counter(words)
        total_count = len(words)
        probs = [count / total_count for count in counts.values()]

        return scipy.stats.entropy(probs)

    def calculate_burstiness(
        self,
        text: str,
        perplexity_scorer: Callable[[str], float],
    ) -> float:
        """
        Calculate burstiness as coefficient of variation of sentence perplexity.

        B = std(surprisal) / mean(surprisal)

        Human writing typically shows higher burstiness (varied sentence complexity),
        while AI tends toward uniform complexity across sentences.

        Args:
            text: Input text to analyze.
            perplexity_scorer: Function that returns log perplexity for a sentence.

        Returns:
            Burstiness score (coefficient of variation).
        """
        sentences = [s for s in self._split_sentences(text) if s.strip()]

        if not sentences:
            return 0.0

        surprisals = []
        for sentence in sentences:
            try:
                surprisals.append(perplexity_scorer(sentence))
            except Exception:
                continue

        if not surprisals:
            return 0.0

        mean_surprisal = np.mean(surprisals)
        if mean_surprisal == 0:
            return 0.0

        return np.std(surprisals) / mean_surprisal

