"""Benchmark tables. Reads results/*.json written by the scripts/run_*_eval.py scripts (run on a laptop)."""
import json

import pandas as pd
import streamlit as st

import ui_common

ui_common.bootstrap()

from ctm.config import RESULTS_DIR  # noqa: E402

ui_common.page_setup("Evals")
st.title("📊 Benchmark evals")
st.caption("Each step of the agent is measured on a public or synthetic benchmark. Evals run offline on a laptop "
           "(`scripts/run_*_eval.py`); this page reads the saved results.")


def load(name: str) -> dict | None:
    p = RESULTS_DIR / name
    return json.loads(p.read_text()) if p.exists() else None


def pct(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    return df.style.format({c: "{:.1%}" for c in cols})


tab_ddx, tab_trec, tab_pii = st.tabs(["📋 Condition ranking", "🔬 Trial matching", "🛡️ PII redaction"])

with tab_ddx:
    ddx = load("ddx.json")
    if not ddx:
        st.info("Run `python scripts/run_ddx_eval.py --n 200` to create this table.")
    else:
        st.markdown(f"**{ddx['source']}** · {ddx['patients']} test patients · accuracy that the true condition "
                    "is in the top 1 / 3 / 5")
        df = pd.DataFrame(ddx["rows"]).rename(columns={"setting": "Ranker · evidence", "top1": "Top-1",
                                                       "top3": "Top-3", "top5": "Top-5"})
        st.dataframe(pct(df, ["Top-1", "Top-3", "Top-5"]), hide_index=True, use_container_width=True)
        st.bar_chart(df.set_index("Ranker · evidence")[["Top-1", "Top-5"]], horizontal=True, stack=False)
        st.markdown(
            f"- **initial**: only the patient's first complaint. **adaptive x1/x2**: plus one or two rounds of the "
            f"agent's follow-up questions, answered by a simulated patient "
            f"({ddx['avg_question_items_asked']:.0f} yes/no items on average). **full**: every symptom the patient has.\n"
            "- The jump from *initial* to *adaptive* measures the question-selection step itself.\n"
            "- Caveat: DDXPlus patients were generated from the same knowledge base the naive-Bayes ranker uses, "
            "so its scores are optimistic; Claude rows (`--llm`) are the fairer comparison.")

with tab_trec:
    trec = [(n, load(f"results_{n}.json")) for n in ("trec2022", "trec2021", "sample")]
    trec = [(n, r) for n, r in trec if r]
    if not trec:
        st.info("Run `python scripts/run_trec_eval.py --source trec2022` to create this table.")
    for name, r in trec:
        st.markdown(f"**{name}** · {r['patients']} patients" + (" · offline rules" if r.get("offline_mode") else ""))
        if name == "sample":
            st.caption("Bundled 12-trial synthetic set for wiring tests. Its scores mean nothing; TREC numbers are the real result.")
        df = pd.DataFrame(r["runs"]).T.reset_index().rename(columns={"index": "Run"})
        st.dataframe(df.style.format({c: "{:.3f}" for c in df.columns if c != "Run"}), hide_index=True,
                     use_container_width=True)
        c1, c2, c3 = st.columns(3)
        c1.metric("Eligibility label accuracy", f"{r['label_accuracy']:.1%}", help=f"{r['labeled_pairs_checked']} labeled pairs")
        c2.metric("Citation faithfulness", f"{r['citation_faithfulness']:.1%}", help="Evidence quotes found verbatim in the note")
        c3.metric("Seconds per patient", f"{r['seconds_per_patient']:.1f}")
    st.caption("NIST TREC Clinical Trials 2021 (development) and 2022 (held-out). Labels: 2 eligible, 1 excluded, 0 not relevant. "
               "The live app uses ClinicalTrials.gov search; these evals use local BM25 (+ embeddings) over the judged trials.")

with tab_pii:
    pii = load("pii.json")
    if not pii:
        st.info("Run `python scripts/run_pii_eval.py` to create this table.")
    else:
        st.markdown(f"**{pii['notes']} synthetic notes** with planted identifiers, plus clinical facts that must survive.")
        rows = []
        for engine, r in pii["runs"].items():
            row = {"Engine": engine, "Recall": r["recall"], "Precision": r["precision"],
                   "Clinical facts kept": r["clinical_retention"]}
            row.update({t: v["recall"] for t, v in r["per_entity"].items()})
            rows.append(row)
        df = pd.DataFrame(rows)
        st.dataframe(pct(df, [c for c in df.columns if c != "Engine"]), hide_index=True, use_container_width=True)
        st.markdown("- **Recall**: planted identifiers removed (≥ 50% of characters covered).\n"
                    "- **Clinical facts kept**: ages, durations, drugs and doses left intact. Over-redaction hurts the "
                    "later steps, so durations are never redacted as dates.\n"
                    "- The app uses spaCy's small model to fit Streamlit Cloud's 1 GB memory; the large model would raise "
                    "name recall at about 500 MB more RAM.")
