# Build Plan: Clinical Intake and Trial Matching Agent (Streamlit Community Cloud)

Goal: a public demo that takes a patient's description (text or voice), redacts PII, groups symptoms, asks follow-up questions, ranks possible conditions and matches clinical trials, with benchmark evals for each step.
See ARCHITECTURE.md for the diagram and design choices.

Ground rules: synthetic data only (TREC notes, DDXPlus cases, recordings you script yourself). Results are "possible conditions to discuss with a doctor", never a diagnosis.

## Target folder structure

```
clinical-intake-agent/
├── streamlit_app.py            # entry point Streamlit Cloud runs
├── pages/
│   ├── 1_Intake.py             # voice/text input, symptom groups, follow-up form
│   ├── 2_Results.py            # possible conditions + matched trials
│   └── 3_Evals.py              # benchmark tables (reads results/*.json)
├── src/ctm/
│   ├── config.py               # models, limits, mode switches
│   ├── llm.py                  # Claude wrapper, token + call counting
│   ├── pipeline.py             # orchestrates steps 1-7
│   ├── intake/
│   │   ├── transcribe.py       # audio -> text (API)
│   │   ├── redact.py           # Presidio + regex PII redaction
│   │   ├── symptoms.py         # extract + group symptoms, flag outliers
│   │   └── questions.py        # pick next multi-select questions (DDXPlus bank)
│   ├── diagnosis/
│   │   ├── ddx.py              # rank possible conditions with reasons
│   │   └── safety.py           # red-flag rules -> emergency message
│   ├── trials/
│   │   ├── ctgov.py            # ClinicalTrials.gov API v2 search (demo mode)
│   │   ├── retrieval.py        # BM25 + embeddings + RRF (eval mode)   [exists]
│   │   ├── criteria.py         # split eligibility text                [exists]
│   │   └── checker.py          # criterion-by-criterion checks          [exists]
│   └── evals/
│       ├── metrics.py          # nDCG, P@10, recall, MRR, top-k acc     [exists as evals.py]
│       ├── trec.py             # trial matching eval
│       ├── ddxplus.py          # condition ranking eval
│       └── pii.py              # redaction recall/precision eval
├── data/
│   ├── sample/                 # tiny synthetic set for tests            [exists]
│   ├── ddxplus/                # release_evidences.json, release_conditions.json (small, committed)
│   ├── demo_cases/             # 5 scripted cases + cached outputs (zero-cost demo)
│   └── cache/                  # downloads, gitignored
├── scripts/
│   ├── run_trec_eval.py        # [exists as run_eval.py]
│   ├── run_ddx_eval.py
│   ├── run_pii_eval.py
│   └── build_demo_cache.py     # precompute outputs for demo cases
├── tests/
├── results/                    # eval tables shown on the Evals page
├── .streamlit/
│   ├── config.toml
│   └── secrets.toml.example    # copy to secrets.toml locally; paste into Cloud settings
├── requirements.txt            # lean: what Streamlit Cloud installs
├── requirements-dev.txt        # eval-only: ir_datasets, chromadb, etc.
├── ARCHITECTURE.md
├── PLAN.md
└── README.md
```

## Phase 0: Restructure and deploy early (2 hours)
- [ ] Move existing modules into `trials/` and `evals/` as shown; keep `pytest` green
- [ ] Split requirements: `requirements.txt` (lean) vs `requirements-dev.txt`
- [ ] Push to GitHub, deploy `streamlit_app.py` to Streamlit Community Cloud
- [ ] Add `ANTHROPIC_API_KEY` in the app's Secrets settings; set a monthly spending cap in the Anthropic console
- [ ] Deploying on day one catches dependency and memory problems while the app is still small

## Phase 1: Live trial search for the demo (half day)
- [ ] `trials/ctgov.py`: search ClinicalTrials.gov API v2 by condition + age + sex + "recruiting", return top 20
- [ ] Reuse `checker.py` on the API results
- [ ] Keep TREC evals local: `python scripts/run_trec_eval.py --source trec2022`
- [ ] Done when: typing a condition in the app returns live trials with a met/not met checklist

## Phase 2: Intake, follow-up questions and possible conditions (1 day)
- [ ] Download DDXPlus (Hugging Face or figshare); commit only the evidence and condition JSON files
- [ ] `symptoms.py`: Claude extracts symptoms into the groups schema (system, severity, duration, outlier)
- [ ] `safety.py`: rule-based red flags checked before anything else; show an emergency message and stop
- [ ] `questions.py`: pick 3-5 multi-select questions from the DDXPlus bank relevant to the top groups, including pain level
- [ ] `ddx.py`: rank top 5 possible conditions with reasons
- [ ] `run_ddx_eval.py`: top-1 and top-5 accuracy on 200 DDXPlus test patients (start with 20)
- [ ] Done when: Intake page -> form -> Results page shows conditions + trials, and the eval table exists

## Phase 3: PII redaction (half day)
- [ ] `redact.py`: Presidio with `en_core_web_sm` plus regex recognizers (phone, email, MRN, dates, addresses)
- [ ] Redact before any text reaches Claude; show the redacted text in the UI
- [ ] `run_pii_eval.py`: plant fake PII in 50 synthetic notes, report recall and precision per entity type
- [ ] Check memory on Streamlit Cloud after adding spaCy

## Phase 4: Voice input (half day)
- [ ] `st.audio_input` in the Intake page
- [ ] `transcribe.py`: send audio to a hosted transcription API (no local Whisper on 1 GB RAM)
- [ ] Record 3 scripted test cases yourself; report word error rate

## Phase 5: Demo hardening and write-up (half day)
- [ ] `build_demo_cache.py`: precompute outputs for 5 demo cases so visitors can explore at zero cost
- [ ] Per-session limit on live LLM runs (`st.session_state` counter)
- [ ] Evals page shows all three tables; README has the diagram, results and a "not medical advice" note
- [ ] Record a 60-second Loom; add the app link and repo link to your resume and LinkedIn

## Memory budget (target under 700 MB on Streamlit Cloud)

| Component | Approx. RAM |
|---|---|
| Streamlit + Python baseline | 150-200 MB |
| spaCy `en_core_web_sm` + Presidio | 100-150 MB |
| DDXPlus JSON + demo cases | under 20 MB |
| anthropic client, pandas | 50-100 MB |
| Live API search (no local index) | ~0 |

## Resume bullet (fill in your numbers)
**Clinical Intake and Trial Matching Agent** [Python, Claude API, Presidio, Streamlit] · [app link]
- Built a privacy-first clinical intake agent: PII redaction ([A]% recall), adaptive symptom questioning, possible-condition ranking ([B]% top-5 on DDXPlus) and trial matching (nDCG@10 [C] on NIST TREC).
