# Arabic Dialect Identification

[![tests](https://github.com/zinabahmad/arabic-dialect-identification/actions/workflows/tests.yml/badge.svg)](https://github.com/zinabahmad/arabic-dialect-identification/actions/workflows/tests.yml)

Classifies an Arabic sentence as **Modern Standard Arabic (MSA)**, **Hijazi**,
**Najdi** or **Egyptian**, explains which words drove the decision, and
converts dialect text to MSA. A Streamlit app also analyses long texts that mix
dialects, sentence by sentence.

Team project for *AI312 Natural Language Processing*.

| Identify a sentence | Mixed-text analysis |
|---|---|
| ![Identify tab: Najdi at 99%, highlighted key words and MSA conversion](docs/app_identify.png) | ![Mixed-text tab: each sentence coloured by dialect, with the share of each dialect](docs/app_mixed.png) |

## Results

Trained on MADAR's official train and dev splits (7,200 sentences) and
evaluated on its test split (800 sentences, 200 per class). All translations
of a sentence are in the same split, so no test sentence is seen in training.

| | Precision | Recall | F1 |
|---|---|---|---|
| MSA | 0.860 | 0.830 | 0.845 |
| Hijazi | 0.743 | 0.750 | 0.746 |
| Najdi | 0.736 | 0.740 | 0.738 |
| Egyptian | 0.809 | 0.825 | 0.817 |
| **Accuracy / macro-F1** | | **78.6%** | **0.787** |

<img src="original-coursework/results/confusion_matrix.png" alt="Confusion matrix on the test set" width="420">

These numbers come from the original coursework. Running
`python -m dialect_id evaluate` on the dataset built by this repository gives
the same results (accuracy 0.7863, macro-F1 0.7865).

**Model choice.** The team compared five models on the dev set (macro-F1):

| Model | Dev | Test |
|---|---|---|
| **Word + character TF-IDF + Logistic Regression (chosen)** | **0.830** | **0.787** |
| Word TF-IDF + Naive Bayes | 0.827 | 0.777 |
| Character TF-IDF + Linear SVM | 0.812 | 0.777 |
| Character TF-IDF + Logistic Regression | 0.818 | 0.765 |
| Word TF-IDF + Logistic Regression | 0.799 | 0.764 |

Word 1–2 grams capture dialect words (وش، دحين، عايز، مش). Character 2–5 grams
capture prefixes and spelling (ح/بـ + verb for the future, ده vs دا) and cope
with typos and unseen words. Logistic Regression gives real probabilities,
which the confidence scores need. Naive Bayes was close, but its probabilities
are too extreme to use as confidence, and a linear SVM gives none.

**Error analysis.**
- Hijazi and Najdi are confused most (27 Najdi sentences predicted as Hijazi,
  23 the other way). Both are Saudi dialects and share many words
  (ابغى، يمديك، مو، عشان).
- 14% of the errors are sentences written identically in another dialect,
  which no text-only model can separate.
- Short or neutral sentences (names, numbers, food) carry almost no dialect
  signal, and formal dialect sentences tend to be predicted as MSA.

## How it works

1. **Preprocessing** removes links, mentions, diacritics, tatweel and
   non-Arabic characters, unifies alef forms, ى and ة, and shortens repeated
   letters.
2. **Classifier:** word and character TF-IDF features feed a Logistic
   Regression (C = 3).
3. **Why this dialect?** shows the probability of every dialect and highlights
   the words that most influenced the decision. It uses occlusion: each word is
   removed in turn, the sentence is classified again, and the words whose
   removal lowers the predicted dialect's probability the most are highlighted.
4. **Convert to MSA:** a hand-written lexicon of 420 entries (Egyptian 151,
   Hijazi 146, Najdi 123) replaces dialect words and phrases, longest match
   first (up to three words). It also handles an attached و or ف (ودحين →
   والآن). The conversion is word by word, so it does not fix grammar or word
   order.
5. **Mixed-text analysis:** splits a long text into sentences on . ! ? ؟ ؛ and
   new lines, classifies each one, colours it by dialect and reports each
   dialect's share of the text.

## Project background and contributions

This was a collaborative team project, and the team worked on all parts of it
together.

**My contributions** included:
- the classifier and its features (`dialect_id.py`): confidence scores and
  highlighted words, and conversion to MSA
- the classification model and its evaluation
- the mixed-text analysis (`mixed_text.py`)
- the Streamlit application (`app.py`)

**Original coursework.** The submitted code is kept unchanged in
[`original-coursework/`](original-coursework/). This includes the data
collection, preprocessing and classifier notebooks, the classifier module, the
lexicon and the app.

**Changes after the course.** These were not part of the coursework submission:
- The code is now a package (`dialect_id/`) with a command-line interface.
- `build-dataset` builds the dataset straight from the official MADAR files.
  Its output is identical to the team's preprocessed file.
- Text typed by the user is now HTML-escaped before it is shown. The original
  app inserted it into the page as raw HTML.
- No trained model is shipped. The app trains one locally from your copy of
  the data and saves it.
- Automated tests and GitHub Actions CI were added.

## Running it

### 1. Get the data

The [MADAR corpus](http://www.lrec-conf.org/proceedings/lrec2018/pdf/351.pdf)
licence does not allow redistribution, so the data is not in this repository.
Request MADAR from the CAMeL Lab at NYU Abu Dhabi, then:

```bash
pip install -r requirements.txt
python -m dialect_id build-dataset --madar path/to/MADAR_Corpus
```

This reads `MADAR.corpus.{Cairo,Jeddah,Riyadh,MSA}.tsv`, keeps the
corpus-26 sentences (2,000 per dialect) and writes `data/madar_dataset.csv`.

### 2. Evaluate, train and run the app

```bash
python -m dialect_id evaluate
```

```bash
python -m dialect_id train
```

```bash
streamlit run app.py
```

```bash
python -m dialect_id predict "وش تبي تسوي بكرة؟"
```

The app trains a model on first start (about 10 seconds) if
`models/dialect_model.joblib` does not exist.

### Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

The tests use a small synthetic corpus written for this repository, so they
run without MADAR. They cover preprocessing, the classifier and its two
features, mixed-text analysis, the dataset builder, the command-line interface
and the Streamlit app.

## Project structure

```
dialect_id/
  preprocessing.py   Arabic text normalisation
  classifier.py      model, "Why this dialect?" and conversion to MSA
  mixed_text.py      sentence splitting and per-sentence dialects
  dataset.py         builds the dataset from the MADAR TSV files
  msa_lexicon.csv    dialect-to-MSA lexicon (420 entries)
  __main__.py        command-line interface
app.py               Streamlit app
tests/               pytest suite (synthetic data)
original-coursework/ code as submitted for the course
```

## Data and citation

MADAR corpus © 2019 Carnegie Mellon University and New York University Abu
Dhabi.

> Bouamor, H., Habash, N., Salameh, M., Zaghouani, W., Rambow, O.,
> Abdulrahim, D., Obeid, O., Khalifa, S., Eryani, F., Erdmann, A. and
> Oflazer, K. *The MADAR Arabic Dialect Corpus and Lexicon.* LREC 2018,
> Miyazaki, Japan.
