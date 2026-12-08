"""Dialect classifier and its two explanation features.

Model:     TF-IDF (word 1-2 grams + character 2-5 grams) -> Logistic Regression
Feature 1: a confidence score for every dialect and the words that most
           influenced the decision (occlusion)
Feature 2: conversion of dialect text to MSA with a dialect-to-MSA lexicon
"""

from html import escape
from importlib import resources

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union

from .preprocessing import ARABIC_WORD, clean_arabic_text

DIALECT_NAMES = {
    "MSA": "MSA (الفصحى)",
    "JED": "Hijazi (حجازي)",
    "RIY": "Najdi (نجدي)",
    "CAI": "Egyptian (مصري)",
}


def default_lexicon_path():
    return resources.files("dialect_id") / "msa_lexicon.csv"


def build_model(C=3.0):
    """Word 1-2 grams capture dialect words (وش، دحين، عايز); character 2-5
    grams capture spelling and morphology (ح/بـ + verb, endings) and stay
    robust to typos and unseen word forms."""
    features = make_union(
        TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True),
    )
    return make_pipeline(features, LogisticRegression(C=C, max_iter=3000))


class DialectIdentifier:
    def __init__(self, model=None, lexicon=None):
        self.model = model
        self.lexicon = lexicon or {}  # {dialect: {normalised phrase: msa}}

    # ---------------- training and saving ----------------
    def fit(self, texts, labels, C=3.0):
        self.model = build_model(C)
        self.model.fit(list(texts), list(labels))
        return self

    def save(self, path):
        joblib.dump(self.model, path)

    @classmethod
    def load(cls, model_path, lexicon_path=None):
        """Load a model saved with `save`.

        joblib files can run code when loaded, so only load models you
        trained yourself.
        """
        obj = cls(joblib.load(model_path))
        return obj.load_lexicon(lexicon_path)

    @property
    def classes(self):
        return list(self.model.classes_)

    # ---------------- prediction ----------------
    def predict_proba(self, text):
        """Return {label: probability} for raw (uncleaned) text."""
        probs = self.model.predict_proba([clean_arabic_text(text)])[0]
        return dict(zip(self.classes, (float(p) for p in probs)))

    def predict(self, text):
        probs = self.predict_proba(text)
        return max(probs, key=probs.get)

    # ---------------- Feature 1: Why this dialect? ----------------
    def explain(self, text, top_k=3):
        """Occlusion: remove each word, predict again and measure how much the
        probability of the predicted dialect drops. A large drop means the word
        pushed the model towards that dialect."""
        cleaned = clean_arabic_text(text)
        words = cleaned.split()
        probs = self.model.predict_proba([cleaned])[0]
        pred_idx = int(np.argmax(probs))
        base = probs[pred_idx]

        scores = []
        if words:
            variants = [" ".join(words[:i] + words[i + 1:]) for i in range(len(words))]
            reduced = self.model.predict_proba(variants)[:, pred_idx]
            scores = [(w, float(base - p)) for w, p in zip(words, reduced)]

        top = [w for w, s in sorted(scores, key=lambda x: -x[1]) if s > 0][:top_k]
        return {
            "prediction": self.classes[pred_idx],
            "confidence": {c: float(p) for c, p in zip(self.classes, probs)},
            "word_scores": scores,
            "top_words": top,
        }

    @staticmethod
    def highlight_html(text, top_words):
        """Return the original text as safe HTML, with the influential words
        wrapped in <mark> tags. Everything else is escaped."""
        top = set(top_words)
        parts, last = [], 0
        for m in ARABIC_WORD.finditer(text):
            word = m.group(0)
            parts.append(escape(text[last:m.start()]))
            parts.append(f"<mark>{escape(word)}</mark>" if clean_arabic_text(word) in top
                         else escape(word))
            last = m.end()
        parts.append(escape(text[last:]))
        return "".join(parts)

    # ---------------- Feature 2: Convert to MSA ----------------
    def load_lexicon(self, path=None):
        df = pd.read_csv(path or default_lexicon_path(), encoding="utf-8-sig")
        self.lexicon = {}
        for d, w, m in df[["dialect", "dialect_word", "msa_word"]].itertuples(index=False):
            self.lexicon.setdefault(d, {})[clean_arabic_text(w)] = m
        return self

    @staticmethod
    def _lookup(key, table):
        if key in table:
            return table[key]
        # attached conjunction: و / ف + word (e.g. "ودحين" -> "والآن")
        if len(key) > 2 and key[0] in "وف" and key[1:] in table:
            return key[0] + table[key[1:]]
        return None

    def to_msa(self, text, dialect=None, max_phrase=3):
        """Replace dialect words and phrases with their MSA equivalents, longest
        match first. Punctuation and words not in the lexicon are kept.
        Returns (converted_text, [(dialect_phrase, msa), ...])."""
        dialect = dialect or self.predict(text)
        table = self.lexicon.get(dialect, {})
        if not table:  # MSA or unknown: nothing to convert
            return text, []

        tokens = list(ARABIC_WORD.finditer(text))
        norm = [clean_arabic_text(t.group(0)) for t in tokens]
        out, last, i, changes = [], 0, 0, []
        while i < len(tokens):
            for n in range(min(max_phrase, len(tokens) - i), 0, -1):
                msa = self._lookup(" ".join(norm[i:i + n]), table)
                if msa:
                    start, end = tokens[i].start(), tokens[i + n - 1].end()
                    out.append(text[last:start] + msa)
                    changes.append((text[start:end], msa))
                    last, i = end, i + n
                    break
            else:
                i += 1
        out.append(text[last:])
        return "".join(out), changes

    # ---------------- everything at once ----------------
    def analyze(self, text, top_k=3):
        result = self.explain(text, top_k)
        msa_text, changes = self.to_msa(text, result["prediction"])
        result.update(
            dialect_name=DIALECT_NAMES[result["prediction"]],
            highlighted_html=self.highlight_html(text, result["top_words"]),
            msa_text=msa_text,
            replacements=changes,
        )
        return result
