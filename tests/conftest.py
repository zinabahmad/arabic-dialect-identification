"""Shared fixtures.

MADAR cannot be redistributed, so the tests train on a tiny synthetic corpus
written for this repository. Each dialect uses its own marker words, which
makes the expected predictions unambiguous.
"""

import pandas as pd
import pytest

from dialect_id import DialectIdentifier

SYNTHETIC = {
    "RIY": ["وش تبي تسوي الحين", "وش اسمك يا خوي", "ابي اروح البيت الحين", "وش صار امس",
            "تبي قهوة الحين", "وش رايك نطلع", "ابي اكل الحين", "وش تسوي بكرة"],
    "JED": ["ايش تبغى دحين", "ايش اسمك يا شيخ", "ابغى اروح البيت دحين", "ايش صار امس",
            "تبغى قهوة دحين", "ايش رايك نطلع", "ابغى اكل دحين", "ايش بتسوي بكرة"],
    "CAI": ["عايز ايه النهارده", "اسمك ايه يا باشا", "عايز اروح البيت دلوقتي", "حصل ايه امبارح",
            "عايز قهوة دلوقتي", "رايك ايه نخرج", "عايز اكل دلوقتي", "هتعمل ايه بكره"],
    "MSA": ["ماذا تريد الان", "ما اسمك يا سيدي", "اريد ان اذهب الى المنزل الان", "ماذا حدث بالامس",
            "هل تريد قهوة الان", "ما رايك ان نخرج", "اريد ان اكل الان", "ماذا ستفعل غدا"],
}


def synthetic_frame():
    rows = [(label, text) for label, texts in SYNTHETIC.items() for text in texts]
    return pd.DataFrame(rows, columns=["lang", "cleaned_sent"])


@pytest.fixture(scope="session")
def clf():
    data = synthetic_frame()
    return DialectIdentifier().fit(data.cleaned_sent, data.lang, C=10).load_lexicon()


@pytest.fixture(scope="session")
def saved_model(clf, tmp_path_factory):
    path = tmp_path_factory.mktemp("model") / "dialect_model.joblib"
    clf.save(path)
    return path


@pytest.fixture(autouse=True)
def clear_streamlit_cache():
    import streamlit as st
    st.cache_resource.clear()
    yield
