"""
dialect_id.py - Arabic Dialect Identification: classifier + mandatory features.

Classes : MSA, Hijazi (JED), Najdi (RIY), Egyptian (CAI)
Model   : TF-IDF (word 1-2 grams + character 2-5 grams) -> Logistic Regression
Feature 1 : confidence score for every dialect + the words that influenced the decision
Feature 2 : convert dialect text to MSA using a dialect-to-MSA lexicon

Usage (e.g. from the Streamlit app):
    from dialect_id import DialectIdentifier
    clf = DialectIdentifier.load("dialect_model.joblib", "msa_lexicon.csv")
    result = clf.analyze("وش تبي تسوي بكرة؟")
"""

import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union

# --------------------------------------------------------------------------
# 1. Preprocessing (identical to the Text_Preprocessing notebook)
# --------------------------------------------------------------------------
LINK_OR_SOCIAL = re.compile(r"https?://\S+|www\.\S+|@[\w_]+|#[\w_]+", re.IGNORECASE)
DIACRITICS = re.compile(r"[ً-ٰٟۖ-ۭـ]")
REPEATED_LETTER = re.compile(r"([ء-غف-ي])\1{2,}")
NOT_ARABIC_LETTER = re.compile(r"[^ء-غف-ي\s]")
MULTIPLE_SPACES = re.compile(r"\s+")


def clean_arabic_text(text):
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    text = str(text)
    text = LINK_OR_SOCIAL.sub(" ", text)
    text = DIACRITICS.sub("", text)
    text = re.sub("[إأآٱ]", "ا", text)
    text = text.replace("ى", "ي")
    text = text.replace("ة", "ه")
    text = REPEATED_LETTER.sub(r"\1", text)
    text = NOT_ARABIC_LETTER.sub(" ", text)
    return MULTIPLE_SPACES.sub(" ", text).strip()


DIALECT_NAMES = {
    "MSA": "MSA (الفصحى)",
    "JED": "Hijazi (حجازي)",
    "RIY": "Najdi (نجدي)",
    "CAI": "Egyptian (مصري)",
}

# An Arabic word in the ORIGINAL text (letters + diacritics + tatweel)
ARABIC_WORD = re.compile(r"[ء-غـ-ٰٟٱ]+")


# --------------------------------------------------------------------------
# 2. Model
# --------------------------------------------------------------------------
def build_model(C=3.0):
    """Word 1-2 grams capture dialect words (وش، دحين، عايز);
    character 2-5 grams capture spelling/morphology (ح+verb future, بـ+verb,
    endings) and stay robust to typos and unseen word forms."""
    features = make_union(
        TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True),
    )
    return make_pipeline(features, LogisticRegression(C=C, max_iter=3000))


class DialectIdentifier:
    def __init__(self, model=None, lexicon=None):
        self.model = model
        self.lexicon = lexicon or {}  # {dialect: {normalized phrase: msa}}

    # ---------------- training / saving ----------------
    def fit(self, texts, labels, C=3.0):
        self.model = build_model(C)
        self.model.fit(texts, labels)
        return self

    def save(self, path="dialect_model.joblib"):
        joblib.dump(self.model, path)

    @classmethod
    def load(cls, model_path="dialect_model.joblib", lexicon_path="msa_lexicon.csv"):
        obj = cls(joblib.load(model_path))
        obj.load_lexicon(lexicon_path)
        return obj

    @property
    def classes(self):
        return list(self.model.classes_)

    # ---------------- core prediction ----------------
    def predict_proba(self, text):
        """Returns {label: probability} for the raw (uncleaned) text."""
        cleaned = clean_arabic_text(text)
        probs = self.model.predict_proba([cleaned])[0]
        return dict(zip(self.classes, probs))

    def predict(self, text):
        probs = self.predict_proba(text)
        return max(probs, key=probs.get)

    # ---------------- Feature 1: Why this dialect? ----------------
    def explain(self, text, top_k=3):
        """Occlusion method: remove each word, re-predict, and measure how much
        the probability of the predicted dialect drops. A big drop means the
        word pushed the model towards that dialect."""
        cleaned = clean_arabic_text(text)
        words = cleaned.split()
        probs = self.model.predict_proba([cleaned])[0]
        pred_idx = int(np.argmax(probs))
        base = probs[pred_idx]

        variants = [" ".join(words[:i] + words[i + 1:]) for i in range(len(words))]
        scores = []
        if variants:
            reduced = self.model.predict_proba(variants)[:, pred_idx]
            scores = [(w, float(base - p)) for w, p in zip(words, reduced)]

        top = [w for w, s in sorted(scores, key=lambda x: -x[1]) if s > 0][:top_k]
        return {
            "prediction": self.classes[pred_idx],
            "confidence": {c: float(p) for c, p in zip(self.classes, probs)},
            "word_scores": scores,      # every word with its influence score
            "top_words": top,           # the words to highlight
        }

    def highlight_html(self, text, top_words):
        """Wrap influential words of the ORIGINAL text in <mark> tags."""
        top = set(top_words)

        def repl(m):
            word = m.group(0)
            return f"<mark>{word}</mark>" if clean_arabic_text(word) in top else word

        return ARABIC_WORD.sub(repl, text)

    # ---------------- Feature 2: Convert to MSA ----------------
    def load_lexicon(self, path="msa_lexicon.csv"):
        df = pd.read_csv(path, encoding="utf-8-sig")
        self.lexicon = {}
        for d, w, m in df[["dialect", "dialect_word", "msa_word"]].itertuples(index=False):
            self.lexicon.setdefault(d, {})[clean_arabic_text(w)] = m
        return self

    def _lookup(self, key, table):
        if key in table:
            return table[key]
        # attached conjunction: و / ف + word  (e.g. "ودحين" -> "والآن")
        if len(key) > 2 and key[0] in "وف" and key[1:] in table:
            return key[0] + table[key[1:]]
        return None

    def to_msa(self, text, dialect=None, max_phrase=3):
        """Replace dialect words/phrases with MSA equivalents.
        Keeps punctuation and words that are not in the lexicon.
        Returns (converted_text, list_of_replacements)."""
        dialect = dialect or self.predict(text)
        table = self.lexicon.get(dialect, {})
        if not table:  # MSA or unknown -> nothing to convert
            return text, []

        tokens = list(ARABIC_WORD.finditer(text))
        norm = [clean_arabic_text(t.group(0)) for t in tokens]
        out, last, i, changes = [], 0, 0, []
        while i < len(tokens):
            for n in range(min(max_phrase, len(tokens) - i), 0, -1):  # longest match first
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
        exp = self.explain(text, top_k)
        msa_text, changes = self.to_msa(text, exp["prediction"])
        exp.update(
            dialect_name=DIALECT_NAMES[exp["prediction"]],
            highlighted_html=self.highlight_html(text, exp["top_words"]),
            msa_text=msa_text,
            replacements=changes,
        )
        return exp


if __name__ == "__main__":
    clf = DialectIdentifier.load()
    for s in ["وش تبي تسوي بكرة؟", "ايش بتسوي بكرة؟", "عايز تعمل إيه بكرة؟", "ماذا تريد أن تفعل غداً؟"]:
        r = clf.analyze(s)
        conf = " · ".join(f"{DIALECT_NAMES[c].split()[0]} {p:.0%}" for c, p in
                          sorted(r["confidence"].items(), key=lambda x: -x[1]))
        print(s, "->", r["dialect_name"], "|", conf, "| words:", r["top_words"], "| MSA:", r["msa_text"])
