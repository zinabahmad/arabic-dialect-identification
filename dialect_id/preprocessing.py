"""Arabic text normalisation, identical to the team's preprocessing notebook."""

import math
import re

LINK_OR_SOCIAL = re.compile(r"https?://\S+|www\.\S+|@[\w_]+|#[\w_]+", re.IGNORECASE)
DIACRITICS = re.compile(r"[ً-ٰٟۖ-ۭـ]")
REPEATED_LETTER = re.compile(r"([ء-غف-ي])\1{2,}")
NOT_ARABIC_LETTER = re.compile(r"[^ء-غف-ي\s]")
MULTIPLE_SPACES = re.compile(r"\s+")

# An Arabic word in the ORIGINAL text (letters, diacritics and tatweel)
ARABIC_WORD = re.compile(r"[ء-غـ-ٰٟٱ]+")


def clean_arabic_text(text):
    """Normalise Arabic text for the classifier.

    Removes links, mentions, hashtags, diacritics, tatweel, digits, Latin
    letters and punctuation; unifies alef forms, alef maqsura and ta marbuta;
    and shortens letters repeated three or more times.
    """
    if text is None or (isinstance(text, float) and math.isnan(text)):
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
