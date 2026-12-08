"""Command-line interface.

    python -m dialect_id build-dataset --madar PATH/TO/MADAR
    python -m dialect_id evaluate
    python -m dialect_id train
    python -m dialect_id predict "وش تبي تسوي بكرة؟"
"""

import argparse
import sys
from pathlib import Path

DEFAULT_DATA = Path("data/madar_dataset.csv")
DEFAULT_MODEL = Path("models/dialect_model.joblib")
LABELS = ["MSA", "JED", "RIY", "CAI"]


def cmd_build_dataset(args):
    from .dataset import build_dataset

    data = build_dataset(args.madar)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(args.out, index=False, encoding="utf-8-sig")
    print(f"Saved {len(data):,} sentences to {args.out}")
    print(data.groupby(["lang", "data_split"]).size().unstack()[["train", "dev", "test"]].to_string())


def cmd_evaluate(args):
    """Train on train + dev and evaluate on the test split, as in the coursework."""
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

    from .classifier import DIALECT_NAMES, DialectIdentifier
    from .dataset import load_dataset

    data = load_dataset(args.data)
    train = data[data.data_split.isin(["train", "dev"])]
    test = data[data.data_split == "test"]
    clf = DialectIdentifier().fit(train.cleaned_sent, train.lang, C=args.C)
    pred = clf.model.predict(test.cleaned_sent.tolist())

    print(f"Train + dev: {len(train):,} sentences | test: {len(test):,} sentences")
    print(f"Test accuracy: {accuracy_score(test.lang, pred):.4f}")
    print(f"Test macro-F1: {f1_score(test.lang, pred, average='macro'):.4f}\n")
    print(classification_report(test.lang, pred, labels=LABELS,
                                target_names=[DIALECT_NAMES[x] for x in LABELS], digits=3))
    cm = confusion_matrix(test.lang, pred, labels=LABELS)
    print("Confusion matrix (rows = true, columns = predicted):")
    print("        " + " ".join(f"{x:>5}" for x in LABELS))
    for label, row in zip(LABELS, cm):
        print(f"{label:>7} " + " ".join(f"{v:>5}" for v in row))


def cmd_train(args):
    from .classifier import DialectIdentifier
    from .dataset import load_dataset

    data = load_dataset(args.data)
    train = data[data.data_split.isin(["train", "dev"])]
    clf = DialectIdentifier().fit(train.cleaned_sent, train.lang, C=args.C)
    args.model.parent.mkdir(parents=True, exist_ok=True)
    clf.save(args.model)
    print(f"Trained on {len(train):,} sentences; model saved to {args.model}")


def cmd_predict(args):
    from .classifier import DIALECT_NAMES, DialectIdentifier

    clf = DialectIdentifier.load(args.model)
    for text in args.text:
        r = clf.analyze(text)
        conf = " · ".join(f"{DIALECT_NAMES[c].split()[0]} {p:.0%}"
                          for c, p in sorted(r["confidence"].items(), key=lambda x: -x[1]))
        print(f"{text}\n  dialect: {r['dialect_name']} ({conf})\n"
              f"  key words: {', '.join(r['top_words']) or '-'}\n  MSA: {r['msa_text']}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m dialect_id", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("build-dataset", help="build the dataset from the MADAR TSV files")
    p.add_argument("--madar", type=Path, required=True, help="folder with the MADAR corpus TSVs")
    p.add_argument("--out", type=Path, default=DEFAULT_DATA)
    p.set_defaults(func=cmd_build_dataset)

    p = sub.add_parser("evaluate", help="train on train + dev, report test-set results")
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--C", type=float, default=3.0)
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("train", help="train on train + dev and save the model")
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--C", type=float, default=3.0)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("predict", help="identify the dialect of one or more sentences")
    p.add_argument("text", nargs="+")
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.set_defaults(func=cmd_predict)

    args = parser.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
