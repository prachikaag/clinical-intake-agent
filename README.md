# Clinical Intake & Trial Matching Agent

A patient describes how they feel, by typing or speaking. The agent removes personal details, groups the symptoms,
asks adaptive follow-up questions, ranks **possible conditions to discuss with a doctor**, and finds **recruiting
clinical trials** on ClinicalTrials.gov. Every trial comes with a criterion-by-criterion eligibility checklist
that quotes its evidence. Each step is benchmarked.

**Live demo: https://clinical-intake-agent.streamlit.app** · Source: https://github.com/prachikaag/clinical-intake-agent

> ⚕️ Research demo on synthetic data. **Not medical advice and not a diagnosis.** In an emergency, call your local emergency number.

## How it works

```mermaid
flowchart TD
    A[Voice or text<br/>+ optional About-you form] --> B[1. Transcribe<br/>OpenAI gpt-4o-transcribe, voice only]
    B --> C[2. Redact PII<br/>Presidio + regex]
    C --> S{Red flags?}
    S -- yes --> X[Stop: seek emergency care]
    S -- no --> D[3. Group symptoms + patient profile<br/>age, sex, ethnicity, diagnoses,<br/>pre-existing conditions, medications]
    D --> E[4. Adaptive questions<br/>DDXPlus bank, best split of likely conditions]
    E --> F[5. Possible conditions<br/>top 5 with reasons]
    F --> G[6. Live trial search<br/>ClinicalTrials.gov API v2]
    D -- known diagnosis --> G
    G --> H[7. Eligibility check<br/>criterion by criterion, quoted evidence]
    H --> T{Any blocker?}
    T -- yes --> N[Not eligible]
    T -- no --> P{>= 80% of clinical<br/>inclusion criteria met?}
    P -- yes --> L[Likely match]
    P -- no --> Q[Possible, needs more info]
```

**Trial tiers.** Real eligibility is all-or-nothing, so a single unmet inclusion criterion or an applying
exclusion rules a trial out. A trial is only suggested as a **likely match** when nothing rules it out and at
least 80% of its clinical inclusion criteria are confirmed met (`CTM_MATCH_THRESHOLD`, default `0.8`).
Administrative criteria (consent, insurance, language) are left out of the score and passed to the study team.
Each criterion is tagged with what it checks (age, sex, ethnicity, diagnosis, condition, medication, pregnancy,
lab), and each trial card shows a one-line summary such as *Age ✅ · Sex ✅ · Ethnicity ❔*.

**Input.** The Intake page asks whether to **walk through a demo** (precomputed, zero cost) or start a **new
intake**. A new intake can be typed or spoken; speech is transcribed into the same text box for editing. Without
`OPENAI_API_KEY` the Speak option says so and typing works as normal. The optional **About you** form (age, sex,
ethnicity, diagnosis, other conditions, medications) overrides what is read from the description and is redacted
too. The "What the AI saw" panel shows the text the model reads in blue and removed details in purple.

| Step | Module | With an API key | Offline (no key) |
|---|---|---|---|
| Redact PII | `intake/redact.py` | Presidio (`en_core_web_sm`) + regex | same |
| Red flags | `diagnosis/safety.py` | rules, with negation handling | same |
| Profile facts | `intake/facts.py` | ethnicity (NIH/OMB), conditions, denials, medications | same |
| Symptoms | `intake/symptoms.py` | Claude Sonnet 5.5 | keyword lexicon |
| Questions | `intake/questions.py` | split-score over a naive-Bayes posterior | same |
| Conditions | `diagnosis/ddx.py` | Claude Sonnet 5.5 | naive Bayes over DDXPlus |
| Trials | `trials/ctgov.py` | live ClinicalTrials.gov, age/sex filtered | same |
| Eligibility | `trials/checker.py` | Claude Haiku 5.5, one call per trial | rule matcher (age, sex, ethnicity, conditions, EDSS) |

See [ARCHITECTURE.md](ARCHITECTURE.md) for design choices and [PLAN.md](PLAN.md) for the build plan.

## Results

**Condition ranking: DDXPlus**, 200 test patients, 49 conditions (`python scripts/run_ddx_eval.py --n 200`)

> **What is DDXPlus?** A public benchmark for automatic medical diagnosis (Fansi Tchango et al., NeurIPS 2022
> Datasets & Benchmarks), released under CC-BY 4.0. It contains about 1.3 million **synthetic** patients covering 49
> conditions, mostly respiratory, cardiac and infectious, plus 223 evidence items (symptoms, history and risk
> factors; some yes/no, some scales, some multiple choice). Each patient has an age, a sex, an initial complaint,
> the full list of their evidence, the true condition and a ranked differential diagnosis. The patients were sampled
> from a knowledge base that doctors built, so the data is free of privacy issues. It was designed for agents that
> start from a complaint, ask follow-up questions and rank possible conditions, which is exactly what is evaluated here.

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
pytest                                   # offline: 23 tests including headless UI tests
streamlit run streamlit_app.py           # runs offline without a key
```

Keys are all optional; without `ANTHROPIC_API_KEY` the app runs rule-based offline stand-ins.

| Key | Enables |
|---|---|
| `ANTHROPIC_API_KEY` | Claude for symptom grouping, condition ranking and eligibility checks |
| `OPENAI_API_KEY` | Voice input (hosted transcription) |
| `MAX_LIVE_RUNS_PER_SESSION` | Per-visitor cap on paid runs (default 3) |
| `CTM_MATCH_THRESHOLD` | Share of inclusion criteria needed for a likely match (default 0.8) |

To use Claude, copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and add `ANTHROPIC_API_KEY`
(and `OPENAI_API_KEY` for voice). Then rebuild the cached demo cases:

```bash
python scripts/build_demo_cache.py
```

## Evals (run on a laptop)

```bash
python scripts/run_pii_eval.py                                 # redaction recall/precision
python scripts/run_ddx_eval.py --n 200 [--llm]                 # condition ranking, DDXPlus
python scripts/run_trec_eval.py --source trec2021 --limit 10   # tune
python scripts/run_trec_eval.py --source trec2022              # held-out test
```

Results are written to `results/` and shown on the app's Evals page.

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
  intake/     transcribe, redact, symptoms, facts, questions
  diagnosis/  kb (DDXPlus), safety, ddx
  trials/     ctgov, retrieval, criteria, checker
  evals/      metrics, ddxplus, pii
scripts/                run_trec_eval, run_ddx_eval, run_pii_eval, build_demo_cache
data/ddxplus/           DDXPlus evidence + condition JSON (CC-BY 4.0)
data/demo_cases/        6 scripted cases (incl. multiple sclerosis) + cached outputs
results/                eval tables shown on the Evals page
```

## Data and licences

- **DDXPlus** (Fansi Tchango et al., NeurIPS 2022), CC-BY 4.0. Only the knowledge-base JSON files are committed.
- **TREC Clinical Trials 2021/2022** via `ir_datasets`.
- **ClinicalTrials.gov** API v2 (public).
- All patient text in this repo is synthetic.
