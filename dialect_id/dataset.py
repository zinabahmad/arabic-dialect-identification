"""Build the training dataset from the official MADAR corpus files.

The MADAR licence does not allow redistribution, so the corpus is not part of
this repository. Request it from the CAMeL Lab and pass the folder that holds
the four TSV files below.

The steps match the team's Data_Collection and Text_Preprocessing notebooks:
keep the corpus-26 sentences (2,000 per city: 1,600 train, 200 dev, 200 test),
normalise the text and record the official split.
"""

from pathlib import Path

import pandas as pd

from .preprocessing import clean_arabic_text

MADAR_FILES = {
    "CAI": "MADAR.corpus.Cairo.tsv",
    "JED": "MADAR.corpus.Jeddah.tsv",
    "RIY": "MADAR.corpus.Riyadh.tsv",
    "MSA": "MADAR.corpus.MSA.tsv",
}
COLUMNS = ["sentID.BTEC", "split", "lang", "sent", "cleaned_sent", "data_split", "token_count"]


def build_dataset(madar_dir):
    """Return the cleaned corpus-26 dataset as a DataFrame."""
    madar_dir = Path(madar_dir)
    frames = []
    for label, name in MADAR_FILES.items():
        path = madar_dir / name
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. See data/README.md for how to get MADAR.")
        df = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
        missing = {"sentID.BTEC", "split", "lang", "sent"} - set(df.columns)
        if missing:
            raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")
        if set(df["lang"]) != {label}:
            raise ValueError(f"{path.name} should contain only '{label}' sentences")
        frames.append(df[df["split"].str.contains("corpus-26")])

    data = pd.concat(frames, ignore_index=True)
    data["cleaned_sent"] = data["sent"].map(clean_arabic_text)
    data["data_split"] = data["split"].str.extract(r"-(train|dev|test)$", expand=False)
    data["token_count"] = data["cleaned_sent"].str.split().map(len)

    if data["data_split"].isna().any():
        raise ValueError("Unknown dataset split found")
    if data["cleaned_sent"].eq("").any():
        raise ValueError("A sentence is empty after cleaning")
    if data.duplicated(["sentID.BTEC", "lang"]).any():
        raise ValueError("A sentence ID is repeated within one dialect")
    if not data.groupby("sentID.BTEC")["data_split"].nunique().eq(1).all():
        raise ValueError("Translations of one sentence are in different splits")
    return data[COLUMNS]


def load_dataset(path):
    return pd.read_csv(path, encoding="utf-8-sig", dtype={"sentID.BTEC": str})
