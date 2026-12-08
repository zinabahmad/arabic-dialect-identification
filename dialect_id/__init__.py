"""Arabic dialect identification: MSA, Hijazi, Najdi and Egyptian."""

from .classifier import DIALECT_NAMES, DialectIdentifier, build_model
from .mixed_text import analyze_mixed_text, colored_html, split_sentences
from .preprocessing import clean_arabic_text

__all__ = [
    "DIALECT_NAMES", "DialectIdentifier", "build_model",
    "analyze_mixed_text", "colored_html", "split_sentences", "clean_arabic_text",
]
