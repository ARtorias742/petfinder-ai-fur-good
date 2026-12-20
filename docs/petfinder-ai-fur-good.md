# PetFinder AI Fur Good — experiment trace

## Task / deliverable
Kaggle product/economics writeup + public notebook + demo; no conventional LB metric. Submission is Writeup page
(plus live demo URL, media gallery, ≤3 min video required by competition).

## Experiments / artifacts
- Public metadata `_data/petfinder_paw` (`train.csv`, 9,885 rows) with 12 binary Pawpularity photo-content flags
  + missing-image indicator.
- `train_appeal_model.py`: median-imputed standardized HistGradientBoostingRegressor, 5-fold CV:
  - metadata-only baseline **CV RMSE 20.70, R² −0.01** (target std 20.60); honest result that binary flags barely
    explain Pawpularity; image content is the main lever.
- Notebook v2 `_kaggle_kernels/petfinder_pawfund/` → public kernel `artorias12/petfinder-pawfund-analysis`
  (notebook_output in `petfinder-ai-fur-good/kernel_output/`):
  - appeal scores + synthetic 6,000-row transaction log + logistic conversion model (CV AUC 0.70 / AP 0.25) used
    only for workflow/unit-economics validation, not claimed as real PetFinder data.
  - unit economics: ~2.5 donors/month per 1,000 MAU, ~$24.97 raised, avg ~$9.99; static host ~$5/month for ~10k
    monthly sessions (~$0.50/1k users hosting + ~$0.02/1k inference ≈ 2.1% of funds raised).
  - PII/trust: rate limits, duplicate checks, optional verified email/social, report/moderation path.
- Writeups: `WRITEUP_FINAL.md` (under 1,500 words), `WRITEUP_DRAFT.md`, `SUBMIT_STEPS.md`.
- Optional image branch (`PF_USE_IMAGES=1`) guarded for ResNet18 embeddings + GPU, not default; limitations documented.
- Remaining manual items: record/publish live PawFund demo URL, media gallery, ≤3 min walkthrough video, submit
  Writeup on Kaggle.
