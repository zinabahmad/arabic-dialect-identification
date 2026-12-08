import pytest

from dialect_id import clean_arabic_text


@pytest.mark.parametrize("raw, expected", [
    ("إيشْ تِبْغَى اليوم؟؟ 😍 123", "ايش تبغي اليوم"),  # the team's notebook example
    ("وَاجِدْ", "واجد"),                               # diacritics
    ("واااااجد", "واجد"),                              # repeated letters
    ("مـــرحبا", "مرحبا"),                             # tatweel
    ("أحمد إلى آخر", "احمد الي اخر"),                  # alef forms and alef maqsura
    ("مدرسة", "مدرسه"),                                # ta marbuta
    ("شوف https://example.com @user #وسم", "شوف"),     # links, mentions, hashtags
    ("hello", ""),
    (None, ""),
    (float("nan"), ""),
])
def test_clean_arabic_text(raw, expected):
    assert clean_arabic_text(raw) == expected
