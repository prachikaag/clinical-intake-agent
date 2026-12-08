"""Clinical Intake and Trial Matching Agent. Entry point for Streamlit Community Cloud.
Run locally: streamlit run streamlit_app.py
"""
import streamlit as st

import ui_common

ui_common.bootstrap()

st.set_page_config(page_title="Clinical Intake & Trial Matcher", page_icon="🩺", layout="wide")


def home() -> None:
    ui_common.page_setup("Home")
    st.title("🩺 Clinical Intake & Trial Matcher")
    st.markdown(
        "Describe how you feel in your own words, by typing or speaking. The agent removes personal details, "
        "groups your symptoms, asks a few follow-up questions, lists **possible conditions to discuss with "
        "a doctor**, and finds **recruiting clinical trials**. Each trial comes with a criterion-by-criterion "
        "eligibility checklist.")
    st.warning(ui_common.DISCLAIMER, icon="⚕️")

    c1, c2 = st.columns([1, 1])
    with c1:
        if st.button("Start intake →", type="primary", use_container_width=True):
            st.switch_page("pages/1_Intake.py")
    with c2:
        if st.button("See benchmark evals", use_container_width=True):
            st.switch_page("pages/3_Evals.py")

    st.subheader("How the agent works")
    steps = [
        ("🎙️", "Transcribe", "Voice or text input. Audio goes to a hosted speech-to-text API."),
        ("🛡️", "Redact PII", "Presidio + regex remove names, phones, emails, dates and addresses before any LLM call."),
        ("🧩", "Group symptoms", "Symptoms grouped by body system, with severity, duration and outliers."),
        ("🚨", "Red flags", "Rule-based emergency checks run first and stop the flow if triggered."),
        ("❓", "Ask adaptively", "3-5 multi-select questions from the DDXPlus bank, chosen to best separate the likely conditions."),
        ("📋", "Possible conditions", "Top 5 with reasons. Benchmarked on DDXPlus."),
        ("🔬", "Match trials", "Live ClinicalTrials.gov search, then every eligibility criterion checked with quoted evidence."),
    ]
    cols = st.columns(4)
    for i, (icon, name, text) in enumerate(steps):
        with cols[i % 4].container(border=True):
            st.markdown(f"**{icon} {name}**")
            st.caption(text)

    st.subheader("Evaluated on public benchmarks")
    st.markdown(
        "- **Trial matching:** NIST TREC Clinical Trials 2021/2022 (nDCG@10, P@10, MRR)\n"
        "- **Condition ranking:** DDXPlus synthetic patients (top-1 / top-5 accuracy)\n"
        "- **PII redaction:** synthetic notes with planted identifiers (recall / precision per entity type)")


pg = st.navigation([
    st.Page(home, title="Home", icon="🏠", default=True),
    st.Page("pages/1_Intake.py", title="Intake", icon="📝"),
    st.Page("pages/2_Results.py", title="Results", icon="📋"),
    st.Page("pages/3_Evals.py", title="Evals", icon="📊"),
])
pg.run()
