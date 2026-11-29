# Architecture

Reviewed 29 November 2026 at `ac867e6d824d`.

The collaborator-owned version of the fake-news text-classification study; core Python modules match the owned fa_ke_news checkout.

## Component and data flow

```mermaid
flowchart LR
  D["Dataset"] --> C["Cleaning and split"] --> V["Training TF-IDF"] --> M["NB / SVM / logistic regression"]
  M --> E["Evaluation and reports"]
  U["Streamlit or CLI input"] --> I["Saved vectorizer and models"] --> O["Prediction and explanation"]
```

- [src/train.py](../src/train.py) — TF-IDF training and evaluation.
- [src/config.py](../src/config.py) — Shared paths and model registry.
- [app.py](../app.py) — Streamlit demo.
- [reports](../reports) — Analysis artifacts.
- [tests](../tests) — Pipeline and analysis tests.

## Runtime and dependencies

Python, scikit-learn, pandas, Streamlit, SQLite.

Use a Python version compatible with the dependency ranges; a clean install was not reproduced here. setup_data.py extracts archive.zip. Models must be trained before inference. OCR additionally needs the native Tesseract executable; it is not supplied by pytesseract alone.

## Boundaries and limitations

- This is the same project family as fa_ke_news; avoid double-counting it.
- Individual contribution must be supported separately from collaborator permission.
- The same publisher-bias and cross-validation limitations apply.

See [security](security.md) for trust boundaries and [design decisions](design-decisions.md) for trade-offs.
