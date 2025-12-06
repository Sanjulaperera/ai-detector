"""
Text preprocessing utilities for AI detection.

Provides sanitization functions to normalize input text and remove
adversarial characters that could affect detection accuracy.
"""

import re
import unicodedata


# Pattern matching invisible/zero-width characters used in adversarial attacks
INVISIBLE_CHARS_PATTERN = re.compile(r'[\u200b\u200c\u200d\u2060\ufeff]')


def normalize_text(text: str) -> str:
    """
    Sanitize input text for AI detection analysis.

    Performs:
    1. Unicode NFKC normalization (handles homoglyph attacks)
    2. Removal of invisible/zero-width characters
    3. Whitespace trimming

    Args:
        text: Raw input text to sanitize.

    Returns:
        Sanitized text safe for analysis.
    """
    # NFKC normalization converts compatible characters to canonical form
    text = unicodedata.normalize('NFKC', text)

    # Remove invisible characters that could evade detection
    text = INVISIBLE_CHARS_PATTERN.sub('', text)

    return text.strip()

