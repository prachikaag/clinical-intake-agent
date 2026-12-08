"""Results: possible conditions with reasons + matched trials with a criterion checklist."""
import json

import streamlit as st

import ui_common

ui_common.bootstrap()

from ctm.config import MATCH_THRESHOLD  # noqa: E402
from ctm.diagnosis.kb import render_answers  # noqa: E402

ui_common.page_setup("Results")
ss = st.session_state

results, intake = ss.get("results"), ss.get("intake")
if not results or not intake:
    st.title("Results")
    st.info("No results yet. Start with the intake, or load one of the demo cases.")
    if st.button("Go to intake →", type="primary"):
        st.switch_page("pages/1_Intake.py")
    st.stop()

ui_common.steps(3)

if results.get("stage") == "stopped":
    st.title("Please seek help now")
    ui_common.render_red_flags(results["red_flags"])
    st.stop()

st.title("Your results")
st.warning(ui_common.DISCLAIMER, icon="⚕️")

conditions, trials = results.get("conditions", []), results.get("trials", [])
screened = [t for t in trials if t.get("decision")]
usage = results.get("usage", {})
m1, m2, m3, m4 = st.columns(4)
m1.metric("Possible conditions", len(conditions))
m2.metric("Trials found", len(trials))
m3.metric("Likely matches", sum(ui_common.trial_match(t)["tier"] == "likely" for t in screened),
          help=f"{len(screened)} trials screened criterion by criterion")
m4.metric("AI calls", usage.get("calls", 0),
          help=f"{usage.get('input_tokens', 0):,} input / {usage.get('output_tokens', 0):,} output tokens · "
               f"{results.get('seconds', 0)}s · engine: {results.get('mode')}")

tab_c, tab_t, tab_i = st.tabs(["📋 Possible conditions", "🔬 Clinical trials", "🧾 What you told us"])

with tab_c:
    known = intake.get("symptoms", {}).get("known_conditions") or []
    if known:
        st.success("**Diagnosis you reported:** " + "; ".join(k[:1].upper() + k[1:] for k in known)
                   + ". Trials are searched for this first.")
    st.caption("Ranked by how well they fit what you reported. These are conditions to discuss with a doctor, not a diagnosis.")
    for i, c in enumerate(conditions, 1):
        with st.container(border=True):
            a, b = st.columns([4, 1])
            a.markdown(f"**{i}. {c['condition']}**" + (f"  ·  ICD-10 `{c['icd10'].upper()}`" if c.get("icd10") else ""))
            b.markdown(f"<div style='text-align:right; font-weight:600'>{c['likelihood']:.0%}</div>",
                       unsafe_allow_html=True)
            st.markdown(ui_common.bar(c["likelihood"]), unsafe_allow_html=True)
            for r in c.get("reasons", []):
                st.markdown(f"- {r}")
    if results.get("mode") == "offline":
        st.caption("Engine: offline naive-Bayes over the DDXPlus knowledge base. Add an API key for Claude's ranking.")

with tab_t:
    if results.get("trial_errors"):
        st.caption("Some searches or checks failed: " + "; ".join(results["trial_errors"][:4]))
    if not trials:
        st.info("No recruiting trials found for these conditions with your age and sex.")
    else:
        st.caption("Recruiting studies from ClinicalTrials.gov, filtered by your age and sex. The top studies for each "
                   "condition are screened criterion by criterion against what you told us. ❔ means the study team "
                   "would need to confirm. Contact the study team to ask about joining.")
        with st.expander("👤 Your profile used for matching (age, sex, ethnicity, conditions)", expanded=False):
            ui_common.render_profile(intake.get("symptoms", {}))
            st.caption("Each trial's criteria are checked against these. Missing details show as ❔ and can't count "
                       "towards a match. Add them in *About you* on the Intake page.")
        pct_needed = f"{MATCH_THRESHOLD:.0%}"
        groups = {"likely": [], "possible": [], "no": []}
        unscreened = []
        for t in trials:
            if t.get("decision"):
                t["_match"] = ui_common.trial_match(t)
                groups[t["_match"]["tier"]].append(t)
            else:
                unscreened.append(t)
        for g in groups.values():
            g.sort(key=lambda t: (-t["_match"]["score"], t["_match"]["blockers"]))

        tl, tp, tn = st.tabs([f"✅ Likely match ({len(groups['likely'])})",
                              f"❔ Possible, needs more info ({len(groups['possible'])})",
                              f"❌ Not eligible ({len(groups['no'])})"])
        with tl:
            st.caption(f"Suggested trials: at least {pct_needed} of the inclusion criteria are met by what you told us, "
                       "and nothing you told us rules you out. The study team still makes the final call.")
            if not groups["likely"]:
                st.info(f"No screened trial reached the {pct_needed} threshold. Check the *Possible* tab: those trials "
                        "had no blockers but need details you didn't mention.")
            for t in groups["likely"]:
                ui_common.render_trial(t)
        with tp:
            st.caption(f"Nothing rules you out, but fewer than {pct_needed} of the inclusion criteria could be confirmed "
                       "from your description. Not suggested; worth asking the study team about.")
            if not groups["possible"]:
                st.caption("None.")
            for t in groups["possible"]:
                ui_common.render_trial(t)
        with tn:
            st.caption("At least one inclusion criterion isn't met, an exclusion applies to you, or the study isn't "
                       "about your conditions. The ❌ / ⛔ lines in each checklist show why.")
            if not groups["no"]:
                st.caption("None.")
            for t in groups["no"]:
                ui_common.render_trial(t)
        if unscreened:
            with st.expander(f"{len(unscreened)} more trials found but not screened"):
                for t in unscreened:
                    ui_common.render_trial(t)

with tab_i:
    st.markdown("**Your description (personal details removed)**")
    ui_common.render_redaction(intake["redaction"])
    st.markdown("**Profile used for trial matching**")
    ui_common.render_profile(intake.get("symptoms", {}))
    st.markdown("**Symptom groups**")
    ui_common.render_groups(intake["symptoms"])
    answered = render_answers(results.get("answers", {}))
    if answered:
        st.markdown("**Follow-up answers**")
        st.markdown(answered)

st.divider()
c1, c2 = st.columns(2)
export = {"intake": intake, "answers": results.get("answers", {}), "results": results}
c1.download_button("Download results (JSON)", json.dumps(export, indent=2), file_name="intake_results.json",
                   mime="application/json", use_container_width=True)
if c2.button("Start a new intake", use_container_width=True):
    ui_common.new_intake_dialog()
