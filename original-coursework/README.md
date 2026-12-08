# Original coursework submission (AI312, team project)

The code submitted for *AI312 Natural Language Processing*. It is **not** used
by the package in the repository root.

| Folder | Contents |
|---|---|
| [`notebooks/`](notebooks/) | Data collection, text preprocessing, and classifier development and evaluation |
| [`classifier/`](classifier/) | `dialect_id.py` (classifier and both features) and `msa_lexicon.csv` |
| [`app/`](app/) | Streamlit app (`app.py`), mixed-text analysis (`mixed_text.py`) and requirements |
| [`results/`](results/) | Test-set confusion matrix and classification report |

The Python files, the lexicon and the results are byte-for-byte as submitted.
Three things differ from the submission:

- **Notebook outputs are cleared.** The outputs printed sentences from the
  MADAR corpus, which may not be redistributed. The code and text cells are
  unchanged.
- **No data or model files.** The MADAR TSVs, the combined and preprocessed
  CSVs, the trained `dialect_model.joblib` and the MADAR paper are not
  included, for the same reason.
- **Folders are organised by component** rather than by team member.

## Running it

The notebooks and the app expect the MADAR files and the preprocessed CSV in
their own folder. Build the CSV with `python -m dialect_id build-dataset` from
the repository root (see the main README) and copy it next to the notebooks or
the app.

## Known issues (fixed in the main package)

- `highlight_html` (classifier) and `colored_html` (app) insert user text into
  the page as raw HTML, so typed HTML tags are rendered.
- The app loads `dialect_model.joblib` with `joblib.load`, which can run code
  from the file. The main package trains its own model locally instead of
  shipping one.
