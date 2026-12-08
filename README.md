# Clinical Intake & Trial Matching Agent

A patient describes how they feel, by typing or speaking. The agent removes personal details, groups the symptoms,
asks adaptive follow-up questions, ranks **possible conditions to discuss with a doctor**, and finds **recruiting
clinical trials** on ClinicalTrials.gov. Every trial comes with a criterion-by-criterion eligibility checklist
that quotes its evidence. Each step is benchmarked.

> ⚕️ Research demo on synthetic data. **Not medical advice and not a diagnosis.** In an emergency, call your local emergency number.

## How it works

```mermaid
flowchart TD
    A[Voice or text] --> B[1. Transcribe<br/>OpenAI gpt-4o-transcribe]
    B --> C[2. Redact PII<br/>Presidio + regex]
    C --> S{Red flags?}
    S -- yes --> X[Stop: seek emergency care]
    S -- no --> D[3. Group symptoms<br/>system, severity, duration, outliers]
    D --> E[4. Adaptive questions<br/>DDXPlus bank, best split of likely conditions]
    E --> F[5. Possible conditions<br/>top 5 with reasons]
    F --> G[6. Live trial search<br/>ClinicalTrials.gov API v2]
    G --> H[7. Eligibility check<br/>criterion by criterion, quoted evidence]
```

| Step | Module | With an API key | Offline (no key) |
|---|---|---|---|
| Redact PII | `intake/redact.py` | Presidio (`en_core_web_sm`) + regex | same |
| Red flags | `diagnosis/safety.py` | rules, with negation handling | same |
| Symptoms | `intake/symptoms.py` | Claude Sonnet 5.5 | keyword lexicon |
| Questions | `intake/questions.py` | split-score over a naive-Bayes posterior | same |
| Conditions | `diagnosis/ddx.py` | Claude Sonnet 5.5 | naive Bayes over DDXPlus |
| Trials | `trials/ctgov.py` | live ClinicalTrials.gov, age/sex filtered | same |
| Eligibility | `trials/checker.py` | Claude Haiku 5.5, one call per trial | rule matcher |

See [ARCHITECTURE.md](ARCHITECTURE.md) for design choices and [PLAN.md](PLAN.md) for the build plan.

## Results

**Condition ranking: DDXPlus**, 200 test patients, 49 conditions (`python scripts/run_ddx_eval.py --n 200`)

| Ranker · evidence | Top-1 | Top-3 | Top-5 |
|---|---|---|---|
| bayes · initial complaint only | 30.0% | 49.5% | 68.0% |
| bayes · + 1 round of adaptive questions | 73.0% | 82.5% | 90.0% |
| bayes · + 2 rounds of adaptive questions | 91.0% | 98.0% | 99.5% |
| bayes · full evidence (upper bound) | 95.5% | 99.0% | 99.5% |

The adaptive questions are answered by a simulated patient. On average 27.5 yes/no items are asked per patient
over two rounds. Caveat: DDXPlus patients were generated from the same knowledge base the naive-Bayes ranker uses,
so these numbers are optimistic. Run with `--llm` for the Claude rows.

**PII redaction**, 50 synthetic notes with planted identifiers (`python scripts/run_pii_eval.py`)

| Engine | Recall | Precision | Clinical facts kept |
|---|---|---|---|
| regex only | 72.1% | 100.0% | 100.0% |
| Presidio + regex | 99.6% | 95.6% | 94.5% |

Presidio catches names that have no cue word. The cost is some over-redaction, such as a travel destination
("trip to Mexico") that matters clinically.

**Trial matching: NIST TREC Clinical Trials 2022.** Not run yet: `python scripts/run_trec_eval.py --source trec2022`
(needs an API key and `ir_datasets`). The bundled 12-trial sample set is only for wiring tests.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pytest                                   # offline: 18 tests including headless UI tests
streamlit run streamlit_app.py           # runs offline without a key
```

To use Claude, copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and add `ANTHROPIC_API_KEY`
(and `OPENAI_API_KEY` for voice). Then rebuild the cached demo cases:

```bash
python scripts/build_demo_cache.py
```

## Deploy to Streamlit Community Cloud

1. Create an app from this repo with `streamlit_app.py` as the entry point.
2. In **App settings → Secrets**, paste the keys from `.streamlit/secrets.toml.example`.
3. Set a monthly spending cap in the Anthropic console. The app also limits each session to `MAX_LIVE_RUNS_PER_SESSION` live runs (default 3), and the demo cases cost nothing.

## Project layout

```
streamlit_app.py        entry point + home page
pages/                  1_Intake, 2_Results, 3_Evals
ui_common.py            secrets bootstrap, styling, render helpers
src/ctm/
  config.py llm.py pipeline.py profile.py data.py
  intake/     transcribe, redact, symptoms, questions
  diagnosis/  kb (DDXPlus), safety, ddx
  trials/     ctgov, retrieval, criteria, checker
  evals/      metrics, ddxplus, pii
scripts/                run_trec_eval, run_ddx_eval, run_pii_eval, build_demo_cache
data/ddxplus/           DDXPlus evidence + condition JSON (CC-BY 4.0)
data/demo_cases/        5 scripted cases + cached outputs
results/                eval tables shown on the Evals page
```

## Data and licences

- **DDXPlus** (Fansi Tchango et al., NeurIPS 2022), CC-BY 4.0. Only the knowledge-base JSON files are committed.
- **TREC Clinical Trials 2021/2022** via `ir_datasets`.
- **ClinicalTrials.gov** API v2 (public).
- All patient text in this repo is synthetic.
