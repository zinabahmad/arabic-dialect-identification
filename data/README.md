# Data

This folder is empty on purpose. The MADAR corpus licence does not allow
redistribution, so neither the corpus nor anything built from it (the dataset
CSV or a trained model) is committed. Everything here except this file is
git-ignored.

To build the dataset, request MADAR from the CAMeL Lab at NYU Abu Dhabi and
run:

```bash
python -m dialect_id build-dataset --madar path/to/MADAR_Corpus
```

This writes `data/madar_dataset.csv`: 8,000 sentences, 2,000 for each of MSA,
JED (Hijazi), RIY (Najdi) and CAI (Egyptian), split 1,600 / 200 / 200 into
train / dev / test.

| Column | Meaning |
|---|---|
| `sentID.BTEC` | MADAR sentence ID (shared by all translations of a sentence) |
| `split` | Original MADAR split name |
| `lang` | Label: MSA, JED, RIY or CAI |
| `sent` | Original sentence |
| `cleaned_sent` | Normalised sentence used by the classifier |
| `data_split` | train, dev or test |
| `token_count` | Number of words after cleaning |
