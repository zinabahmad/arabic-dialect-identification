"""Arabic Dialect Identification demo (Streamlit).

Run:  streamlit run app.py

The app loads the model from models/dialect_model.joblib. If there is none, it
trains one from data/madar_dataset.csv (about 10 seconds) and saves it.
See README.md for how to build that file from the MADAR corpus.
"""

import os
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

from dialect_id import DIALECT_NAMES, DialectIdentifier, analyze_mixed_text, colored_html
from dialect_id.dataset import load_dataset
from dialect_id.mixed_text import DIALECT_COLORS

MODEL_PATH = Path(os.environ.get("DIALECT_MODEL", "models/dialect_model.joblib"))
DATA_PATH = Path(os.environ.get("DIALECT_DATA", "data/madar_dataset.csv"))

st.set_page_config(page_title="Arabic Dialect Identification", page_icon="🗣️", layout="centered")

# Right-to-left layout for Arabic text and the highlight style
st.markdown("""
<style>
.rtl {direction: rtl; text-align: right; font-size: 1.25rem; line-height: 2;}
mark {background: #ffe066; color: #111; padding: 0 4px; border-radius: 4px;}
textarea {direction: rtl; font-size: 1.1rem !important;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading the classifier…")
def load_classifier():
    if MODEL_PATH.exists():
        return DialectIdentifier.load(MODEL_PATH)
    if not DATA_PATH.exists():
        return None
    data = load_dataset(DATA_PATH)
    data = data[data.data_split.isin(["train", "dev"])]
    clf = DialectIdentifier().fit(data.cleaned_sent, data.lang).load_lexicon()
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    clf.save(MODEL_PATH)
    return clf


def confidence_chart(probs):
    """Bar chart of the confidence for every dialect (highest first)."""
    df = (pd.DataFrame({"Dialect": [DIALECT_NAMES[d] for d in probs],
                        "Confidence (%)": [round(p * 100, 1) for p in probs.values()]})
          .sort_values("Confidence (%)", ascending=False))
    st.bar_chart(df, x="Dialect", y="Confidence (%)", horizontal=True)


st.title("🗣️ Arabic Dialect Identification")
st.caption("AI312 – Natural Language Processing · MSA · Hijazi · Najdi · Egyptian")

clf = load_classifier()
if clf is None:
    st.error(f"No model found at `{MODEL_PATH}` and no dataset at `{DATA_PATH}`. "
             "Build the dataset from the MADAR corpus first (see README.md).")
    st.stop()

tab1, tab2 = st.tabs(["🔍 Identify a sentence", "🎨 Mixed-text analysis"])

# --------------------------------------------------------------------------
# Tab 1: classifier, "Why this dialect?" and conversion to MSA
# --------------------------------------------------------------------------
with tab1:
    examples = ["وش تبي تسوي بكرة؟", "ايش بتسوي بكرة؟", "عايز تعمل إيه بكرة؟", "ماذا تريد أن تفعل غداً؟"]
    choice = st.selectbox("Try an example (or write your own below):", ["—"] + examples)
    text = st.text_area("Arabic text", value="" if choice == "—" else choice, height=100,
                        placeholder="اكتب جملة بأي لهجة…")

    if st.button("Identify dialect", type="primary", key="identify"):
        if not text.strip():
            st.warning("Please enter some Arabic text.")
        else:
            r = clf.analyze(text)
            if not r["word_scores"]:
                st.warning("No Arabic words found in the text.")
            else:
                st.success(f"Predicted dialect: **{r['dialect_name']}** "
                           f"({r['confidence'][r['prediction']]:.0%})")

                st.subheader("Why this dialect?")
                st.write("Confidence for every dialect:")
                confidence_chart(r["confidence"])
                st.write("Words that influenced the decision most (highlighted):")
                st.markdown(f'<div class="rtl">{r["highlighted_html"]}</div>', unsafe_allow_html=True)

                st.subheader("Converted to MSA")
                if r["prediction"] == "MSA":
                    st.info("The text is already MSA, so no conversion is needed.")
                else:
                    st.markdown(f'<div class="rtl">{escape(r["msa_text"])}</div>',
                                unsafe_allow_html=True)
                    if r["replacements"]:
                        st.dataframe(pd.DataFrame(r["replacements"], columns=["Dialect word", "MSA"]),
                                     hide_index=True)
                    else:
                        st.caption("No words from the lexicon were found in this text.")

# --------------------------------------------------------------------------
# Tab 2: mixed-text analysis
# --------------------------------------------------------------------------
with tab2:
    st.write("Paste a long text. Each sentence gets its own dialect and colour, "
             "and you see the share of each dialect in the whole text.")
    demo = ("وش تبي تسوي بكرة؟ طيب وين نروح الحين؟\n"
            "ماذا تريد أن تفعل غداً؟\n"
            "عايز تعمل إيه النهارده؟ أنا مش فاضي خالص.\n"
            "ايش رأيك نروح البحر دحين؟")
    long_text = st.text_area("Long Arabic text", value=demo, height=180, key="mixed")

    if st.button("Analyze text", type="primary", key="analyze"):
        results, shares = analyze_mixed_text(long_text, clf)
        if not results:
            st.warning("No Arabic sentences found.")
        else:
            legend = " ".join(f'<span style="background:{DIALECT_COLORS[d]};color:#111;'
                              f'padding:2px 8px;border-radius:6px;margin:0 4px">'
                              f'{DIALECT_NAMES[d]}</span>' for d in DIALECT_NAMES)
            st.markdown(legend, unsafe_allow_html=True)
            st.markdown(f'<div class="rtl">{colored_html(results)}</div>', unsafe_allow_html=True)

            st.subheader("Share of each dialect")
            cols = st.columns(4)
            for col, d in zip(cols, DIALECT_NAMES):
                col.metric(DIALECT_NAMES[d], f"{shares[d]:.0%}")
            st.bar_chart(pd.DataFrame({"Dialect": [DIALECT_NAMES[d] for d in shares],
                                       "Share (%)": [round(v * 100, 1) for v in shares.values()]}),
                         x="Dialect", y="Share (%)")

            st.subheader("Sentence by sentence")
            st.dataframe(pd.DataFrame([{"#": i + 1, "Sentence": x["sentence"],
                                        "Dialect": DIALECT_NAMES[x["dialect"]],
                                        "Confidence": f'{x["confidence"]:.0%}'}
                                       for i, x in enumerate(results)]),
                         hide_index=True)
