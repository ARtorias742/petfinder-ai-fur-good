# Implementation Log — PetFinder.my AI Fur Good

## Sources inspected
- Overview: https://www.kaggle.com/competitions/petfinder-ai-fur-good/overview
- Data: https://www.kaggle.com/competitions/petfinder-ai-fur-good/data
- Code list: https://www.kaggle.com/competitions/petfinder-ai-fur-good/code?sort=votes (dynamic rendering returned blank list)
- Discussion: https://www.kaggle.com/competitions/petfinder-ai-fur-good/discussion (blank due rendering)

## Step-by-step log

### Step 1 — Understand rubric/eligibility
- **Findings:** 100-pt rubric: Data Science & Modeling 30%, Impact & Viability 30%, Functionality & UX 20%, Operating Cost & Margin 10%, Writeup & Demo Video 10%. Each category 0–4 scaled.
- **Eligibility:** working live digital fundraising system testable on fresh inputs; public Kaggle Notebook runs end to end; purely digital fundraising; no scraping/querying PetFinder.my; writeup ≤1,500 words; demo video ≤3 min; cost estimate per 1,000 users vs funds raised.
- **Required attachments:** media gallery (cover, screenshots, ≤3 min YouTube), public Kaggle Notebook, live project link + public GitHub if applicable, writeup.
- **Deadline:** Feb 28, 2027. Category awards: Budget Deployment, Community Engagement, Premium Feature.
- **Decision:** Choose a product that naturally requires real ML, has clear revenue flow, and cheap deployment.
- **Why:** Rubric punishes bolted-on analytics and expensive API chains; category awards reward near-zero cost, engagement/abuse filtering, and paid premium tools.

### Step 2 — Product selection rationale
- Considered: (a) pure adoption predictor, (b) generic donation site, (c) premium pet photo tool.
- **Chosen:** **PawFund** — AI fundraising copilot for shelters/rescuers combining pet appeal scoring (Pawpularity/adoption), campaign/ask generation, sandbox micro-donations, sponsor matching, and trust/abuse checks.
- **Why:**
  - Directly aligns with PetFinder.my’s stated goal (fundraising for shelters/rescuers).
  - ML is essential: appeal score drives campaign tips and suggested ask amount.
  - Fits both Main Track and all three category awards (cheap client-side inference, community engagement with bot filtering, premium photo/campaign tool).
  - Purely digital, no scraping, no physical logistics.

### Step 3 — Notebook design decisions
- **Data discovery:** prefer `train.csv` containing `Pawpularity` (Pawpularity dataset); fallback to adoption data if attached. Uses natural 12 binary photo flags + missing-image flag.
- **Model:** 5-fold CV with HistGradientBoostingRegressor (fallback Ridge) under standardized/imputed pipeline; reports RMSE and R²; saves appeal scores.
- **Optional image branch:** guarded `PF_USE_IMAGES=1` extracts ResNet18 embeddings on GPU if images attached; avoids breaking offline runs. Rationale: photo is core to pet appeal, but 9,912 images + GPU time is optional stage.
- **Synthetic transaction log:** 6,000 rows generated with documented logit model linking appeal/ask/trust/channel to conversion/donation. Explicitly labeled synthetic (allowed by data page for checkout/sponsor flow testing). Used to fit conversion model, report AUC/AP, and compute unit economics.
- **Why:** Judges demand honest validation and realistic fundraising math; clearly separating real starter data from synthetic flow validation prevents overclaiming.

### Step 4 — Economics model
- Assumptions: 1,000 monthly active users, predicted donor conversion threshold rate, 12% payment-prompt rate, average donation from synthetic log, $5/mo hosting, $0.02 inference per 1k users (classical/cached).
- Outputs `economics.json` and figures; computes cost as % of expected funds.
- **Why:** Directly addresses Operating Cost & Margin criterion and writeup requirement to compare hosting + inference per 1,000 users vs funds raised. Cheap classical/ONNX inference is a deliberate differentiator.

### Step 5 — Figures/writeup support
- `figures/fig1_appeal_model.png` (pred vs actual), `figures/fig2_unit_economics.png`; `notebook_summary.md` with metrics, economics, attachment checklist.
- **Why:** Gives concrete screenshots/figures for media gallery and writeup; keeps notebook reproducible end to end.

### Step 6 — Deferred work / limitations
- Live demo website/app not built in this repo (separate deliverable, must remain online through judging). Recommendation: static frontend + Gradio/Streamlit/FastAPI with cached model; protect any paid APIs with caps/judge-only access.
- Demo video (≤3 min) not recorded.
- Dataset is gated/optional starter data, so notebook not executed locally; works on Kaggle with attached datasets.
- If using external/synthetic data, must document exactly how it is used and not present synthetic conversions as real PetFinder statistics.

## Current status
- ✅ Rubric/eligibility distilled; product concept and economics selected.
- ✅ Kaggle notebook created (appeal model + optional image embeddings + synthetic validation + economics + figures).
- ⏳ Needs Kaggle run with Pawpularity/Adoption data to produce final metrics.
- ⏳ Live demo, media gallery, 3-min video, ≤1500-word writeup pending.
