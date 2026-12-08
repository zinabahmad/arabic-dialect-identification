import pytest

from dialect_id import analyze_mixed_text, colored_html, split_sentences


def test_split_sentences_on_punctuation_and_new_lines():
    text = "وش تبي؟ ابي قهوة.\nعايز ايه! ماذا تريد؛ hello 123"
    assert split_sentences(text) == ["وش تبي؟", "ابي قهوة.", "عايز ايه!", "ماذا تريد؛"]


def test_analyze_mixed_text(clf):
    results, shares = analyze_mixed_text("وش تبي الحين؟ عايز ايه دلوقتي؟ وش صار؟ ماذا تريد الان؟", clf)
    assert [r["dialect"] for r in results] == ["RIY", "CAI", "RIY", "MSA"]
    assert shares == pytest.approx({"MSA": 0.25, "JED": 0.0, "RIY": 0.5, "CAI": 0.25})


def test_analyze_mixed_text_without_arabic(clf):
    results, shares = analyze_mixed_text("hello. 123", clf)
    assert results == [] and sum(shares.values()) == 0


def test_colored_html_escapes_sentences(clf):
    results, _ = analyze_mixed_text("<script>alert(1)</script> وش تبي؟", clf)
    html = colored_html(results)
    assert "<script>" not in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt; وش تبي؟" in html
    assert html.count("<span") == 1
