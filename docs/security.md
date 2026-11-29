# Security considerations

This is a source-based review of `ac867e6d824d`, prepared 29 November 2026; it is not a security certification or exhaustive penetration test.

## Trust boundaries

- Only load trusted joblib artifacts.
- URL fetching requires SSRF controls before hosting for untrusted users.
- Prediction logs can retain article text and source URLs; treat them as data with retention needs.

## Known implementation limits

- This is the same project family as fa_ke_news; avoid double-counting it.
- Individual contribution must be supported separately from collaborator permission.
- The same publisher-bias and cross-validation limitations apply.

## Evidence

- [src/train.py](../src/train.py) — TF-IDF training and evaluation.
- [src/config.py](../src/config.py) — Shared paths and model registry.
- [app.py](../app.py) — Streamlit demo.
- [reports](../reports) — Analysis artifacts.
- [tests](../tests) — Pipeline and analysis tests.

## Verification still required

Core src/ files and both tracked test files match sob3rnull/fa_ke_news byte-for-byte. Results from that checkout are labeled as shared-code evidence, not an independent run here.

Keep one canonical project link and explain the relationship between copies.

Do not put credentials, real personal records or internal topology into public issues or demonstration artifacts. Report suspected sensitive-data exposure privately to the maintainers; no dedicated security contact or response SLA is asserted here.
