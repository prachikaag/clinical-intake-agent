# Architecture: Clinical Intake and Trial Matching Agent

Research demo on synthetic data only. Not medical advice.

## Agent flow

```mermaid
flowchart TD
    A[Patient input<br/>voice, text or transcript] --> B[1. Transcribe<br/>st.audio_input + transcription API]
    B --> C[2. Redact PII<br/>Presidio + regex recognizers]
    C --> D[3. Extract + group symptoms<br/>body system, severity, duration, outliers]
    D --> S{Red flags?<br/>chest pain, breathing, etc.}
    S -- yes --> X[Stop: seek emergency care]
    S -- no --> E[4. Adaptive multi-select questions<br/>DDXPlus question bank, pain level]
    E --> F[5. Rank possible conditions<br/>top 5 with reasons]
    F --> G[6. Find trials<br/>ClinicalTrials.gov API v2 live search]
    G --> H[7. Check eligibility<br/>criterion by criterion, quoted evidence]
    H --> I[Results page<br/>conditions, trials, met/not met checklist]

    subgraph Offline evals - run on laptop, not on Streamlit Cloud
      E1[TREC CT 2021/2022<br/>trial matching]
      E2[DDXPlus<br/>condition ranking]
      E3[Planted-PII test set<br/>redaction recall]
    end
    E1 -.-> H
    E2 -.-> F
    E3 -.-> C
```

## Two modes

| | Demo mode (Streamlit Community Cloud) | Eval mode (your laptop) |
|---|---|---|
| Trial search | ClinicalTrials.gov API v2, live, no local index | Local BM25 + embeddings over TREC judged trials |
| Data on disk | Small: DDXPlus question/condition JSON, demo cases | Large: TREC corpus, DDXPlus test patients |
| LLM calls | Rate-limited per session, cached demo cases cost nothing | Uncapped, with `--limit` for cost control |
| Output | Interactive app | `results/*.md` tables for the README |

## Why it's split this way (Streamlit Cloud limits)

| Constraint | Design choice |
|---|---|
| About 1 GB RAM per app | No local 375K-trial index; live API search instead. No torch or local Whisper. |
| Small, cold-starting containers | Lean `requirements.txt`; heavy eval deps live in `requirements-dev.txt` |
| Presidio's large spaCy model (~500 MB) | Use `en_core_web_sm` plus regex recognizers; report the recall tradeoff in evals |
| API keys | `st.secrets`, never committed |
| Public app, paid LLM | Spending cap at the provider, per-session call limit, precomputed demo cases |
| App sleeps when idle | `st.cache_resource` for loaded data so wake-up is fast |

## Data contracts between steps

| Step output | Shape |
|---|---|
| Redacted text | `str` with `<PERSON>`, `<DATE>`, `<PHONE>` placeholders |
| Symptom groups | `{"groups": [{"system": "cardio", "symptoms": [...], "severity": 1-10, "duration": "...", "outlier": bool}]}` |
| Answers | `{evidence_code: value}` using DDXPlus evidence codes |
| Conditions | `[{"condition": "...", "likelihood": 0-1, "reasons": [...]}]` (top 5) |
| Trial decisions | `{"nct_id": ..., "label": 2/1/0, "criteria": [{"status": ..., "evidence": ...}]}` |
