"""Mixed-text analysis.

For a long text:
  1. split it into sentences (before cleaning, because cleaning removes punctuation)
  2. predict the dialect of each sentence with the same classifier
  3. colour each sentence by its dialect
  4. compute the share of each dialect in the whole text (e.g. 60% Najdi, 40% MSA)
"""

import re
from collections import Counter
from html import escape

from .classifier import DIALECT_NAMES
from .preprocessing import clean_arabic_text

# One colour per dialect (sentence highlights and the legend)
DIALECT_COLORS = {
    "MSA": "#9ecae1",   # blue
    "JED": "#fdd0a2",   # orange
    "RIY": "#a1d99b",   # green
    "CAI": "#fcbba1",   # red
}

# Sentence ends: . ! ? Arabic question mark ؟ Arabic semicolon ؛ and new lines
SENTENCE_END = re.compile(r"(?<=[.!?؟؛])\s+|\n+")


def split_sentences(text):
    """Split raw text into sentences, keeping only parts with Arabic letters."""
    parts = [p.strip() for p in SENTENCE_END.split(text)]
    return [p for p in parts if p and clean_arabic_text(p)]


def analyze_mixed_text(text, clf):
    """Return a result for every sentence and the share of each dialect."""
    results = []
    for sentence in split_sentences(text):
        probs = clf.predict_proba(sentence)
        label = max(probs, key=probs.get)
        results.append({"sentence": sentence, "dialect": label, "confidence": probs[label]})

    counts = Counter(r["dialect"] for r in results)
    total = len(results) or 1
    shares = {d: counts.get(d, 0) / total for d in DIALECT_NAMES}
    return results, shares


def colored_html(results):
    """The text again as safe HTML, with every sentence coloured by its dialect."""
    spans = []
    for r in results:
        color = DIALECT_COLORS[r["dialect"]]
        tip = escape(f'{DIALECT_NAMES[r["dialect"]]} {r["confidence"]:.0%}')
        spans.append(f'<span title="{tip}" style="background:{color};padding:2px 6px;'
                     f'border-radius:6px;line-height:2.2;color:#111">{escape(r["sentence"])}</span>')
    return " ".join(spans)
