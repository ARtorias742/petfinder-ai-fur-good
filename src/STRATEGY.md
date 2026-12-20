# PetFinder.my — AI Fur Good (Hackathon) — Strategy

## 1. Grading (from competition page)
100-point rubric, each category 0–4 scaled to weight:
- **Data Science & Modeling — 30%:** data science/ML solves a real product part; notebook shows sound validation, baselines, honest error analysis.
- **Impact & Viability — 30%:** meaningful funds in practice; viable path from activity to funding; reasons to pay; bot/abuse safeguards.
- **Functionality & UX — 20%:** works reliably on new inputs, intuitive, connects cleanly to notebook model, handles edge cases.
- **Operating Cost & Margin — 10%:** cheap to run; compare hosting + inference per 1,000 users vs expected funds raised; classical/cached/client-side beats expensive API chains.
- **Writeup & Demo Video — 10%:** clear explanation + straightforward <=3 min video.

**Eligibility:** working live digital fundraising system (website/app/plugin/service) testable on fresh inputs; public Kaggle Notebook running end to end; purely digital fundraising; **never scrape/query live PetFinder.my**; Writeup <=1,500 words; demo video <=3 min; hosting/inference cost per 1,000 users vs expected funds raised.
**Attachments:** media gallery (cover, screenshots, YouTube walkthrough <=3 min), public Kaggle Notebook, public project link (live system) + public GitHub if code outside notebook, writeup.
**Awards:** Main $35k (20/10/5); category awards $5k each: Budget Deployment, Community Engagement (bot/abuse filtering), Premium Feature. Deadline Feb 28, 2027 (~2 months).

## 2. Product concept: **PawFund**
An AI fundraising copilot for shelters/rescuers:
1. **Pet appeal score** — predicts PetFinder.my Pawpularity/adoption appeal from photo + metadata; gives concrete improvement tips (framing, brightness, eyes/face flags).
2. **Campaign composer** — generates a short campaign page with suggested ask amount personalized by predicted appeal and donor context.
3. **Micro-donation checkout + sponsor matching** — simulated/sandbox payments or sponsor hook; clear flow showing how money reaches shelter/PetFinder.my.
4. **Trust & abuse layer** — rate limits, duplicate/campaign quality checks, optional verified-email/social checks, bot filtering.
5. **Low-cost deployment** — static site + client-side ONNX/WebGPU or cached classical model; no expensive LLM chains required at inference.

## 3. Data & modeling
- Optional starter data: `petfinder-adoption-prediction` (14,993 labeled profiles, tabular + text + photos + adoption speed) and `petfinder-pawpularity-score` (9,912 photos + 12 binary flags + Pawpularity score).
- Validation: 5-fold CV RMSE/R² for appeal prediction; error analysis by breed/photo flags; calibration.
- Optional image branch: pretrained ResNet18/MobileNet embeddings + Ridge/GBM on GPU (<=9 h Kaggle).
- **Synthetic transaction log** (allowed for testing checkout/sponsor flows): clearly labeled synthetic conversion/donation data to validate the conversion model and unit economics; never present synthetic results as real PetFinder data.
- Report monthly hosting + inference cost per 1,000 active users vs expected funds raised with explicit assumptions.

## 4. Strategy to top 10 / category awards
- **Demo first:** judges screen on the 3-min video. Show a fresh pet photo → appeal score + tips → generated campaign → sandbox donation → receipt/impact. Keep it reliable.
- **Real ML:** appeal model must drive UI decisions and be validated in notebook; show baseline vs model.
- **Unit economics table:** e.g. static hosting ~$5/mo + cached ONNX inference ~$0.02/1k users; expected funds raised based on conservative conversion assumptions. Target Budget Deployment Award.
- **Community Engagement:** add referral/creator content loop + bot/abuse filtering with a small validation/ablation.
- **Premium Feature:** offer a $2–5 “Pawtrait/campaign boost” tool pet owners willingly pay for; show conversion/pricing rationale.
- **Writeup:** <=1,500 words, problem → demo → model validation → funding flow → costs → limitations; include screenshots and video.
- **Avoid:** scraping PetFinder.my, physical merchandise, unrealistic fundraising math, bolted-on ML, paid API chains that destroy margin.

## 5. 9-hour / to-deadline plan
| Slice | Step |
|---|---|
| 0:00–1:00 | Data audit; baseline appeal model; notebook skeleton |
| 1:00–3:30 | Improve model (metadata + image embeddings if available); validation figures |
| 3:30–5:00 | Synthetic checkout/donor-response validation + economics table |
| 5:00–7:00 | Build/polish live demo (Streamlit/Gradio/static app) with the exported model |
| 7:00–8:00 | Record <=3 min demo video, screenshots, cover image |
| 8:00–9:00 | Writeup <=1,500 words, attach notebook + links, submit |

## 6. Deliverables
- `notebook.ipynb`: end-to-end appeal model, synthetic economics validation, figures, summary for writeup.
- `STRATEGY.md`: this plan.
- Live demo + video + writeup are separate (must remain online through judging).
