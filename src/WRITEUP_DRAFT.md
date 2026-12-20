# PawFund: turning pet appeal into lower-cost fundraising

## Problem and product
PetFinder.my, shelters and individual rescuers care for animals all day; a lonely "Donate Now" button rarely converts casual animal lovers into donors, and paid AI tools can cost more than small rescuers raise. **PawFund** is a lightweight fundraising copilot: a rescuer uploads a pet photo/profile, gets a Pawpularity appeal score with concrete presentation tips, and receives a short campaign page with a suggested ask amount. Donors get a fast micro-donation flow; shelters see a simple impact ledger. The ML runs locally/cheaply, so operating cost stays negligible relative to funds raised.

## Data and modeling
The notebook `artorias12/petfinder-pawfund-analysis` reproduces the data science end to end on the public Pawpularity starter metadata (`train.csv`, 9,885 rows). The baseline uses the 12 photo-content flags (Subject Focus, Eyes, Face, Near, Action, Accessory, Group, Collage, Human, Occlusion, Info, Blur) plus a missing-image flag, with a standardized median-imputed HistGradientBoostingRegressor under 5-fold CV. This metadata-only baseline gets **RMSE 20.70** and **R² −0.01** — honest evidence that the 12 binary flags alone barely explain Pawpularity, so photo embeddings are the main modeling lever. The notebook includes a guarded GPU image branch (`PF_USE_IMAGES=1`, ResNet18 embeddings + regression) that can be enabled when the full Pawpularity image dataset is attached; the current public notebook reports the reproducible metadata-only result rather than hiding the gap.

## Validation and economics
Because real donation flows need testing, the notebook creates a clearly documented **synthetic** transaction log (6,000 rows) linking appeal, ask amount, channel, and trust signals to conversion. A logistic conversion model reaches **AUC 0.70 / AP 0.25** (5-fold CV), and is used only to validate the product workflow and unit economics — not presented as real PetFinder.my statistics.

For 1,000 active monthly users, the conservative synthetic model implies about **2.5 donors** and **$24.97** raised per 1,000 users at an average ~$9.99 donation. A small static host plus cached/classical inference ($5/month total, assumed to serve up to 10,000 monthly sessions) costs **$0.52 per 1,000 users** ($0.50 hosting + $0.02 inference), i.e. **~2.1% of expected funds raised**. That margin is the core viability claim: fundraising tools should not eat the donations they generate.

## Functionality and next build steps
The public notebook produces `pet_appeal_scores.csv`, `synthetic_transaction_log.csv`, `economics.json`, and two figures (`fig1_appeal_model.png`, `fig2_unit_economics.png`). The next product step is the live PawFund page: upload/mobile-first form → appeal score + improvement tips → generated campaign + suggested ask → sandbox checkout/receipt, plus simple rate-limit/duplicate/abuse checks. The model is small enough to cache client-side (ONNX/WebGPU) so inference cost stays near zero.

## Limitations
The current public run is metadata-only because full Pawpularity images are a separate large attachment; the optional ResNet18 image branch is included in the notebook and is the clear path to a stronger RMSE. Donation conversion data is synthetic by design and will be replaced by partner pilot data if PawFund is hosted. All figures and numbers in this writeup come from the public notebook run; no PetFinder.my live data was scraped or queried.
