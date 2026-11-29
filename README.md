# Fake-news text classification and evaluation

The collaborator-owned version of the fake-news text-classification study; core Python modules match the owned fa_ke_news checkout.

**Status:** Research or experimental project. Source reviewed on 29 November 2026 at `ac867e6d824d`. This status does not imply production readiness.

[Architecture](docs/architecture.md) · [Development log](docs/development-log.md) · [Design decisions](docs/design-decisions.md) · [Security](docs/security.md) · [Earlier project reference](docs/project-reference.md)

## What is implemented

| Location | Responsibility |
|---|---|
| [src/train.py](src/train.py) | TF-IDF training and evaluation |
| [src/config.py](src/config.py) | Shared paths and model registry |
| [app.py](app.py) | Streamlit demo |
| [reports](reports) | Analysis artifacts |
| [tests](tests) | Pipeline and analysis tests |

**Stack:** Python, scikit-learn, pandas, Streamlit, SQLite.

## Setup and run

Commands below start in the repository root unless an explicit directory change is shown.

Use a Python version compatible with the dependency ranges; a clean install was not reproduced here. setup_data.py extracts archive.zip. Models must be trained before inference. OCR additionally needs the native Tesseract executable; it is not supplied by pytesseract alone.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python src/setup_data.py
.\.venv\Scripts\python src/train.py
.\.venv\Scripts\python -m streamlit run app.py
```

## Verification

Core src/ files and both tracked test files match sob3rnull/fa_ke_news byte-for-byte. Results from that checkout are labeled as shared-code evidence, not an independent run here.

The two tracked test files and all src/*.py modules match the owned fa_ke_news snapshot byte-for-byte. That copy passed 64 tests and skipped 14. This collaborator checkout was not independently rerun.

## Known limitations

- This is the same project family as fa_ke_news; avoid double-counting it.
- Individual contribution must be supported separately from collaborator permission.
- The same publisher-bias and cross-validation limitations apply.

## Proposed next step

Keep one canonical project link and explain the relationship between copies.

## License

No project license file is present at the repository root in this snapshot. No new license has been selected; retain all existing third-party notices.

## Existing demonstration material

- [Analysis figure: leakage audit](reports/figures/leakage_audit.png) — retained artifact; not a fresh audit result.
