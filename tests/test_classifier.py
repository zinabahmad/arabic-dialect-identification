import pytest

from dialect_id import DIALECT_NAMES, DialectIdentifier


@pytest.mark.parametrize("text, expected", [
    ("وش تبي؟", "RIY"),
    ("ايش تبغى دحين؟", "JED"),
    ("عايز ايه دلوقتي؟", "CAI"),
    ("ماذا تريد أن تفعل غداً؟", "MSA"),
])
def test_predicts_marker_words(clf, text, expected):
    assert clf.predict(text) == expected


def test_probabilities_cover_every_dialect(clf):
    probs = clf.predict_proba("وش تبي الحين")
    assert set(probs) == set(DIALECT_NAMES)
    assert sum(probs.values()) == pytest.approx(1)


def test_explain_finds_the_marker_word(clf):
    r = clf.explain("وش تبي تسوي")
    assert r["prediction"] == "RIY"
    assert "وش" in r["top_words"]
    assert len(r["word_scores"]) == 3
    assert len(r["top_words"]) <= 3


def test_explain_with_no_arabic_words(clf):
    r = clf.explain("hello 123")
    assert r["word_scores"] == [] and r["top_words"] == []


def test_highlight_marks_only_top_words(clf):
    html = clf.highlight_html("وَش تبي؟", ["وش"])
    assert html == "<mark>وَش</mark> تبي؟"


def test_highlight_escapes_user_html(clf):
    html = clf.highlight_html('<img src=x onerror="alert(1)"> وش تبي', ["وش"])
    assert "<img" not in html
    assert "&lt;img src=x onerror=&quot;alert(1)&quot;&gt;" in html
    assert "<mark>وش</mark>" in html


def test_to_msa_with_the_lexicon(clf):
    msa, changes = clf.to_msa("وش تبي تسوي بكرة؟", "RIY")
    assert msa == "ماذا تريد أن تفعل غداً؟"
    assert changes == [("وش تبي تسوي", "ماذا تريد أن تفعل"), ("بكرة", "غداً")]


def test_to_msa_handles_attached_conjunction(clf):
    msa, _ = clf.to_msa("ودحين", "JED")
    assert msa == "والآن"


def test_to_msa_keeps_unknown_words_and_punctuation(clf):
    msa, changes = clf.to_msa("كتاب، قلم!", "CAI")
    assert msa == "كتاب، قلم!" and changes == []


def test_msa_text_is_not_converted(clf):
    assert clf.to_msa("ماذا تريد", "MSA") == ("ماذا تريد", [])


def test_lexicon_has_entries_for_every_dialect(clf):
    assert {d: len(t) > 100 for d, t in clf.lexicon.items()} == {"CAI": True, "JED": True, "RIY": True}


def test_analyze_returns_everything_the_app_needs(clf):
    r = clf.analyze("وش تبي تسوي بكرة؟")
    assert r["dialect_name"] == DIALECT_NAMES["RIY"]
    assert r["msa_text"] == "ماذا تريد أن تفعل غداً؟"
    assert "<mark>" in r["highlighted_html"]


def test_save_and_load_round_trip(clf, saved_model):
    loaded = DialectIdentifier.load(saved_model)
    text = "ايش تبغى دحين"
    assert loaded.predict_proba(text) == pytest.approx(clf.predict_proba(text))
    assert loaded.lexicon == clf.lexicon
