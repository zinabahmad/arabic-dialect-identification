"""The dataset builder, checked on small synthetic files in the MADAR format."""

import pandas as pd
import pytest

from dialect_id.__main__ import main
from dialect_id.dataset import COLUMNS, MADAR_FILES, build_dataset, load_dataset

SPLITS = ["corpus-6-train", "corpus-6-dev",
          "corpus-6-test-corpus-26-train", "corpus-6-test-corpus-26-train",
          "corpus-6-test-corpus-26-dev", "corpus-6-test-corpus-26-test"]
WORDS = {"CAI": "عايز", "JED": "ابغى", "RIY": "ابي", "MSA": "اريد"}


def write_madar(folder, rows_for=None):
    for label, name in MADAR_FILES.items():
        rows = rows_for(label) if rows_for else [
            (i, split, label, f"{WORDS[label]} جملة رقم {i} ؟") for i, split in enumerate(SPLITS)]
        pd.DataFrame(rows, columns=["sentID.BTEC", "split", "lang", "sent"]).to_csv(
            folder / name, sep="\t", index=False)


def test_keeps_corpus_26_and_records_the_split(tmp_path):
    write_madar(tmp_path)
    data = build_dataset(tmp_path)
    assert list(data.columns) == COLUMNS
    assert len(data) == 4 * 4
    assert data.groupby("data_split").size().to_dict() == {"dev": 4, "test": 4, "train": 8}
    first = data.iloc[0]
    assert first.cleaned_sent == "عايز جمله رقم" and first.token_count == 3


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="MADAR.corpus.Cairo.tsv"):
        build_dataset(tmp_path)


def test_wrong_label_in_file(tmp_path):
    write_madar(tmp_path, lambda label: [(0, "corpus-6-test-corpus-26-test", "XXX", "كلام")])
    with pytest.raises(ValueError, match="should contain only"):
        build_dataset(tmp_path)


def test_parallel_sentences_must_share_a_split(tmp_path):
    def rows(label):
        split = "corpus-6-test-corpus-26-test" if label == "CAI" else "corpus-6-test-corpus-26-dev"
        return [(0, split, label, f"{WORDS[label]} كلام")]
    write_madar(tmp_path, rows)
    with pytest.raises(ValueError, match="different splits"):
        build_dataset(tmp_path)


def test_sentence_empty_after_cleaning(tmp_path):
    write_madar(tmp_path, lambda label: [(0, "corpus-6-test-corpus-26-test", label, "123 ?")])
    with pytest.raises(ValueError, match="empty after cleaning"):
        build_dataset(tmp_path)


def test_cli_builds_trains_evaluates_and_predicts(tmp_path, capsys):
    write_madar(tmp_path)
    data_path, model_path = tmp_path / "data.csv", tmp_path / "model.joblib"
    assert main(["build-dataset", "--madar", str(tmp_path), "--out", str(data_path)]) == 0
    assert len(load_dataset(data_path)) == 16
    assert main(["evaluate", "--data", str(data_path)]) == 0
    assert "Test accuracy" in capsys.readouterr().out
    assert main(["train", "--data", str(data_path), "--model", str(model_path)]) == 0
    assert main(["predict", "عايز جملة", "--model", str(model_path)]) == 0
    assert "Egyptian" in capsys.readouterr().out
