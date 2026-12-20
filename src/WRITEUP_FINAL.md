# PawFund: An AI Fundraising Copilot for PetFinder.my Shelters and Rescuers

## Executive summary
PawFund is a low-cost digital fundraising system that turns a pet's photo and profile into an actionable appeal score, a personalized micro-campaign, and a transparent donation flow. Small shelters and individual rescuers rarely have marketing staff or budgets for expensive AI tools; a static "Donate Now" button also converts poorly because it gives donors no narrative or reason to act. PawFund addresses both problems with a small, cached classical model that runs cheaply at the edge and a campaign composer that translates predicted appeal into concrete presentation tips and a suggested ask amount.

The public Kaggle notebook (`artorias12/petfinder-pawfund-analysis`) demonstrates the data science and economics end to end on PetFinder.my's public Pawpularity starter metadata, with a documented synthetic transaction log for validating the checkout and conversion workflow. The notebook is fully reproducible on CPU and produces the appeal scores, synthetic conversion metrics, unit-economics table, and figures used in this writeup.

## 1. Problem and users
PetFinder.my has listed more than 230,000 animals and supported roughly 89,000 adoptions. Shelters and rescuers do the daily care work but often lack time and tools to run effective online campaigns. A fundraising copilot must be: (i) extremely cheap to operate, because small rescuers cannot absorb SaaS fees or expensive LLM API chains; (ii) useful on a fresh pet profile without scraping or querying PetFinder.my; and (iii) trustworthy, with clear provenance and abuse controls. PawFund is designed around those constraints.

A rescuer uploads a pet photo or profile. PawFund predicts a Pawpularity appeal score, explains which photo flags contrast with high-appeal profiles, and suggests practical improvements (for example, face/eyes visibility, background clutter, or human/accessory presence). It then generates a short campaign title and story and recommends a micro-donation ask. The donor sees a lightweight checkout; the shelter sees an impact ledger. Sponsors or matching partners can be layered in, and the system records rate limits, duplicate-profile checks, and optional verified-email/social checks to reduce bot and low-quality campaign abuse.

## 2. Data and modeling
The notebook uses the public Pawpularity training metadata (`train.csv`, 9,885 rows) with the 12 binary photo-content flags — Subject Focus, Eyes, Face, Near, Action, Accessory, Group, Collage, Human, Occlusion, Info, Blur — plus a missing-image indicator. It trains a median-imputed, standardized `HistGradientBoostingRegressor` under 5-fold cross-validation.

The metadata-only baseline achieves **CV RMSE 20.70** and **R² −0.01** against a target standard deviation of 20.60. We report this result honestly: the 12 binary flags alone barely explain Pawpularity, so the real modeling lever is image content. The notebook therefore includes a guarded GPU image branch (`PF_USE_IMAGES=1`) that extracts ResNet18 embeddings from the full Pawpularity images and appends them to the regression features; the public metadata-only notebook is the reproducible baseline that does not depend on the large image attachment. This separation prevents the demo from overstating performance while preserving the path to a stronger image model.

## 3. Validating the fundraising workflow with synthetic data
Real donation conversions are not included in the starter data. Following the competition's allowance for testing checkout and sponsor flows with synthetic data, the notebook creates a clearly labeled 6,000-row synthetic transaction log. Each row links an appeal latent, ask amount, channel, and trust signal to a simulated conversion and donation. A logistic conversion model reaches **5-fold CV AUC 0.70 / AP 0.25**. This model is used only to test the product workflow, calibrate the suggested ask, and produce conservative unit economics — never presented as real PetFinder.my statistics.

## 4. Unit economics and viability
For a cohort of 1,000 monthly active users, the synthetic model implies approximately **2.5 donors** and **$24.97 raised per month** at an average donation of about **$9.99**, with the notebook's stated payment-prompt and conversion assumptions. PawFund is designed to run as a static frontend plus a cached classical/ONNX model: one small host at **$5/month** can serve up to roughly 10,000 monthly sessions, so amortized hosting is about **$0.50 per 1,000 users**; cached model inference adds about **$0.02 per 1,000 users**. Total estimated cost is therefore **about $0.52 per 1,000 users, or ~2.1% of expected funds raised**. This margin directly addresses the Budget Deployment criterion: the tool must not consume the donations it is meant to generate.

## 5. Functionality and user experience
The intended live PawFund experience is mobile-first and simple: upload or open a pet profile → receive the appeal score and improvement tips → generate a campaign draft and suggested ask → share the campaign → donor completes a sandbox checkout → shelter receives a receipt and impact summary. The system should handle missing images, multiple pets, small screens, and partial profiles gracefully. The notebook exports `pet_appeal_scores.csv`, `synthetic_transaction_log.csv`, `economics.json`, and two figures (`fig1_appeal_model.png` and `fig2_unit_economics.png`), which provide the model and cost evidence for the product UI.

## 6. Trust, abuse prevention, and operating cost
A fundraising system must protect donors and shelters. PawFund includes rate limits, duplicate-campaign and duplicate-profile checks, optional verified-email/social checks for campaign creators, and a simple report/moderation path. Because the appeal model is small and deterministic, it can be cached or run client-side, keeping inference cost near zero even under traffic spikes; the static hosting architecture also supports sudden viral campaigns without expensive backend scaling.

## 7. Limitations and next steps
The public notebook run is metadata-only; the image branch is included but requires attaching the full Pawpularity image dataset and GPU. The donation transactions are synthetic by design and should be replaced by a small partner pilot before making claims about real conversion lift. The live demo, cover/screenshots, and ≤3 minute walkthrough video are separate required attachments that will accompany this writeup on the Kaggle submission page. No live PetFinder.my data was scraped or queried.

## 8. Reproducibility and attachments
- Public Kaggle Notebook: `artorias12/petfinder-pawfund-analysis` (CPU, reproducible end to end; notebook source in `petfinder-ai-fur-good/notebook.ipynb`).
- Notebook outputs: `petfinder-ai-fur-good/kernel_output/` (metrics, economics JSON, synthetic log, figures).
- Writeup length: under 1,500 words.
- Required remaining attachments: live PawFund demo URL kept online through judging, media gallery (cover/screenshots), and YouTube demo walkthrough ≤3 minutes.
