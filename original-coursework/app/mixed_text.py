"""
mixed_text.py - Optional Feature: Mixed-text Analysis

For a long text:
  1. split it into sentences (BEFORE cleaning, because cleaning removes punctuation)
  2. predict the dialect of each sentence with the same classifier
  3. colour each sentence by its dialect
  4. compute the share of each dialect in the whole text (e.g. 60% Najdi, 40% MSA)
"""

import re
from collections import Counter

from dialect_id import DialectIdentifier, clean_arabic_text, DIALECT_NAMES

# One colour per dialect (used for the sentence highlights and the chart)
DIALECT_COLORS = {
    "MSA": "#9ecae1",   # blue
    "JED": "#fdd0a2",   # orange
    "RIY": "#a1d99b",   # green
    "CAI": "#fcbba1",   # red
}

# Sentence ends: . ! ? Arabic question mark ؟ Arabic semicolon ؛ and new lines
SENTENCE_END = re.compile(r"(?<=[.!?؟؛])\s+|\n+")


def split_sentences(text):
    """Split the raw text into sentences and keep only parts with Arabic letters."""
    parts = [p.strip() for p in SENTENCE_END.split(text)]
    return [p for p in parts if p and clean_arabic_text(p)]


def analyze_mixed_text(text, clf: DialectIdentifier):
    """Returns a list of sentence results and the share of each dialect."""
    sentences = split_sentences(text)
    results = []
    for s in sentences:
        probs = clf.predict_proba(s)
        label = max(probs, key=probs.get)
        results.append({"sentence": s, "dialect": label, "confidence": probs[label]})

    counts = Counter(r["dialect"] for r in results)
    total = len(results) or 1
    shares = {d: counts.get(d, 0) / total for d in DIALECT_NAMES}
    return results, shares


def colored_html(results):
    """The text again, with every sentence coloured by its predicted dialect."""
    spans = []
    for r in results:
        color = DIALECT_COLORS[r["dialect"]]
        tip = f'{DIALECT_NAMES[r["dialect"]]} {r["confidence"]:.0%}'
        spans.append(f'<span title="{tip}" style="background:{color};padding:2px 6px;'
                     f'border-radius:6px;line-height:2.2">{r["sentence"]}</span>')
    return " ".join(spans)


if __name__ == "__main__":
    clf = DialectIdentifier.load("dialect_model.joblib", "msa_lexicon.csv")
    demo = "وش تبي تسوي بكرة؟ طيب وين نروح الحين؟ ماذا تريد أن تفعل غداً؟ عايز تعمل إيه النهارده؟ أين المحطة؟"
    res, shares = analyze_mixed_text(demo, clf)
    for r in res:
        print(f'{DIALECT_NAMES[r["dialect"]]:<16} {r["confidence"]:.0%}  {r["sentence"]}')
    print({DIALECT_NAMES[d]: f"{p:.0%}" for d, p in shares.items() if p})
