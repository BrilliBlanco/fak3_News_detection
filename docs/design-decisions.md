# Design decisions

## Evidence and interpretation

Observed structure and code are shared with fa_ke_news. Choosing a canonical repository is a maintenance decision still requiring team agreement.

## Source anchors

- [src/train.py](../src/train.py) — TF-IDF training and evaluation.
- [src/config.py](../src/config.py) — Shared paths and model registry.
- [app.py](../app.py) — Streamlit demo.
- [reports](../reports) — Analysis artifacts.
- [tests](../tests) — Pipeline and analysis tests.

## Trade-offs visible in the implementation

- This is the same project family as fa_ke_news; avoid double-counting it.
- Individual contribution must be supported separately from collaborator permission.
- The same publisher-bias and cross-validation limitations apply.

## Proposed improvement

Keep one canonical project link and explain the relationship between copies.

This proposal is retrospective reviewer analysis, not an accepted roadmap or an implemented feature. No record proving a comparison with unspecified alternative technologies was found in the reviewed material. Existing project guides remain the source for any explicitly documented original rationale.
