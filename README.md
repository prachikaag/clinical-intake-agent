# Clinical Intake and Trial Matching Agent

Takes a patient's description (typed or spoken), redacts personal details, groups symptoms, asks follow-up
questions, ranks possible conditions and matches recruiting clinical trials with a criterion-by-criterion
checklist. Every step has a benchmark eval.

> Research demo on synthetic data only. **Not medical advice and not a diagnosis.** Results are possible
> conditions to discuss with a doctor.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the flow diagram and design choices, and [PLAN.md](PLAN.md) for the build plan.

## How it works

```
Type or speak -> [1] Transcribe (optional) -> [2] Redact PII (Presidio + regex) -> [3] Group symptoms
  -> red flags? -> stop: seek emergency care
  -> [4] Follow-up questions (DDXPlus bank) -> [5] Rank possible conditions
  -> [6] Live ClinicalTrials.gov search -> [7] Eligibility check with quoted evidence
```

**Input:** on the Intake page, choose **Type** or **Speak**. Speech is transcribed into the same text box so
it can be edited before analysis. If no `OPENAI_API_KEY` is configured, the Speak option says so and typing
works as normal. The **Demo cases** tab loads precomputed runs at zero cost.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # app (includes Presidio + spaCy en_core_web_sm)
pip install -r requirements-dev.txt      # + evals and tests
pytest                                   # offline, no API key needed
streamlit run streamlit_app.py
```

Keys (all optional; without `ANTHROPIC_API_KEY` the app runs rule-based offline stand-ins):

```bash
cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # or: cp .env.example .env and export
```

| Key | Enables |
|---|---|
| `ANTHROPIC_API_KEY` | Claude for symptom grouping, condition ranking and eligibility checks |
| `OPENAI_API_KEY` | Voice input (hosted transcription) |
| `MAX_LIVE_RUNS_PER_SESSION` | Per-visitor cap on paid runs (default 3) |

## Deploy to Streamlit Community Cloud

1. Push this repo to GitHub.
2. On share.streamlit.io, create an app with main file `streamlit_app.py`.
3. In **App settings > Secrets**, paste the contents of `secrets.toml.example` with real keys.
4. Set a monthly spending cap in the Anthropic (and OpenAI) console.

## Evals (run on a laptop)

```bash
python scripts/run_pii_eval.py                       # redaction recall/precision
python scripts/run_ddx_eval.py --n 200 [--llm]       # condition ranking, DDXPlus
python scripts/run_trec_eval.py --source trec2021 --limit 10   # tune
python scripts/run_trec_eval.py --source trec2022              # held-out test
python scripts/build_demo_cache.py                   # refresh demo cases after prompt changes
```

Results are written to `results/` and shown on the app's Evals page.

## Results

**PII redaction** (50 synthetic notes with planted identifiers)

| Engine | Recall | Precision | Clinical facts kept |
|---|---|---|---|
| regex only | 72.1% | 100.0% | 100.0% |
| presidio + regex | 99.6% | 95.6% | 94.5% |

**Condition ranking** (DDXPlus, 200 test patients, 49 conditions, naive-Bayes ranker)

| Evidence | Top-1 | Top-5 |
|---|---|---|
| initial complaint | 30.0% | 68.0% |
| + 1 round of questions | 73.0% | 90.0% |
| + 2 rounds of questions | 91.0% | 99.5% |

**Trial matching** (TREC CT 2022): _run `scripts/run_trec_eval.py --source trec2022` and paste
`results/results_trec2022.md` here._ The bundled sample set is for wiring tests only; its scores mean nothing.

## Project layout

```
streamlit_app.py, pages/       Home, Intake, Results, Evals
ui_common.py                   secrets bootstrap, styling, shared render helpers
src/ctm/
  config.py, llm.py, pipeline.py
  intake/     transcribe, redact, symptoms, questions
  diagnosis/  ddx, safety (red flags), kb (DDXPlus knowledge base)
  trials/     ctgov (live search), retrieval (BM25 + embeddings), criteria, checker
  evals/      metrics, ddxplus, pii
data/          sample set, DDXPlus evidence/condition JSON, demo cases + cache
scripts/       eval runners, demo cache builder
tests/         offline tests incl. headless UI tests
```
