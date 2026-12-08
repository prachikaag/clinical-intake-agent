"""Intake: voice/text input -> redaction + symptom groups -> adaptive follow-up questions."""
import json

import streamlit as st

import ui_common

ui_common.bootstrap()

from ctm.config import DEMO_DIR  # noqa: E402
from ctm.intake import transcribe  # noqa: E402
from ctm.intake.facts import ETHNICITIES  # noqa: E402
from ctm.intake.questions import Question, answers_from_form  # noqa: E402
from ctm.llm import LLMError  # noqa: E402
from ctm.pipeline import finish_intake, more_questions, start_intake  # noqa: E402

ui_common.page_setup("Intake")
ss = st.session_state


@st.cache_data
def load_demo_cases() -> list[dict]:
    path = DEMO_DIR / "cases.json"
    return json.loads(path.read_text()) if path.exists() else []


def load_cached(case_id: str) -> dict | None:
    path = DEMO_DIR / "cache" / f"{case_id}.json"
    return json.loads(path.read_text()) if path.exists() else None


def run_with_status(label: str, fn, *args, **kwargs):
    with st.status(label, expanded=True) as status:
        try:
            out = fn(*args, progress=lambda msg: status.write(msg), **kwargs)
        except LLMError as e:
            status.update(label="The AI step failed", state="error")
            st.error(f"{e} Please try again or rephrase.")
            return None
        except Exception as e:
            status.update(label="Something went wrong", state="error")
            st.error(f"{type(e).__name__}: {e}")
            return None
        status.update(label="Done", state="complete", expanded=False)
    return out


# ------------------------------------------------------------------ stage 1: describe

def describe_stage() -> None:
    ui_common.steps(0)
    st.title("What's going on?")
    st.caption("Describe your symptoms in your own words: what you feel, where, how bad (0-10), and for how long. "
               "Personal details are removed automatically before anything is analysed.")

    # Widget values can't be changed after the widget is drawn, so transcripts and demo texts are staged
    # here and copied into the text box at the top of the next run.
    if "pending_draft" in ss:
        ss["draft"] = ss.pop("pending_draft")
    ss.setdefault("draft", "")
    if "pending_start_mode" in ss:
        ss["start_mode"] = ss.pop("pending_start_mode")

    ss.setdefault("start_mode", ui_common.START_NEW)
    mode = st.segmented_control("How would you like to start?", [ui_common.START_DEMO, ui_common.START_NEW],
                                key="start_mode", label_visibility="collapsed")
    if mode == ui_common.START_DEMO:
        demo_picker()
    elif mode == ui_common.START_NEW:
        new_intake_form()
    else:
        st.info("Choose **Walk through a demo** or **New intake** to begin.")


ETHNICITY_OPTIONS = list(ETHNICITIES)


def about_you() -> dict:
    """Optional structured details. They override what's read from the description."""
    with st.expander("👤 About you (optional, improves trial matching)", expanded=False):
        st.caption("Trials often recruit by age, sex, ethnicity or existing conditions. Anything you enter here "
                   "takes priority over what's read from your description, and goes through the same redaction.")
        a, b, c = st.columns(3)
        age = a.number_input("Age", min_value=0, max_value=120, value=None, step=1, key="about_age")
        sex = b.selectbox("Sex", ["Not given", "female", "male"], key="about_sex")
        eth = c.multiselect("Ethnicity", ETHNICITY_OPTIONS, key="about_ethnicity",
                            help="Optional. Some trials recruit specific groups (NIH categories).")
        diagnoses = st.text_input("Diagnosis you want trials for", key="about_diagnoses",
                                  placeholder="e.g. relapsing-remitting multiple sclerosis")
        d, e = st.columns(2)
        conditions = d.text_input("Other existing conditions", key="about_conditions",
                                  placeholder="e.g. type 2 diabetes, high blood pressure")
        meds = e.text_input("Current medications", key="about_medications", placeholder="e.g. ocrelizumab, metformin")
    return {"age": age, "sex": sex if sex != "Not given" else None, "ethnicity": eth,
            "diagnoses": diagnoses, "conditions": conditions, "medications": meds}


def new_intake_form() -> None:
    voice_ok = transcribe.available()
    method = st.radio("Input method", ["⌨️ Type", "🎙️ Speak"], horizontal=True, key="input_method",
                      help="Speech is transcribed into the text box below, where you can edit it before analysing.")

    if method == "🎙️ Speak":
        if not voice_ok:
            st.info("Voice input isn't available: no `OPENAI_API_KEY` is configured. "
                    "Type your description in the box below instead.")
        else:
            st.caption("Your recording is sent to OpenAI's transcription API. Redaction runs on the transcript, "
                       "so avoid saying your name or other details if you prefer.")
            audio = st.audio_input("Record your description")
            if audio is not None and st.button("Transcribe into the text box", disabled=not ui_common.can_run_live()):
                ui_common.count_live_run()
                with st.spinner("Transcribing…"):
                    try:
                        text = transcribe.transcribe(audio.getvalue(), audio.name or "audio.wav",
                                                     audio.type or "audio/wav")
                    except Exception as e:
                        st.error(f"Transcription failed: {e}. You can type your description below instead.")
                    else:
                        ss["pending_draft"] = text
                        ss["transcribed"] = True
                        st.rerun()
            if ss.pop("transcribed", False):
                st.success("Transcribed. Review or edit the text below, then press Analyse.")

    st.text_area("Your description", key="draft", height=180,
                 placeholder="e.g. I'm a 34-year-old woman. For the past 5 days I've had a cough with yellow "
                             "phlegm, fever and chills, and it hurts when I breathe deeply…")
    about = about_you()
    disabled = not ui_common.can_run_live()
    if disabled:
        st.warning("You've used this session's live AI runs. Try a demo: they're precomputed and free.")
    if st.button("Analyse my description", type="primary", disabled=disabled or not ss["draft"].strip()):
        ui_common.count_live_run()
        state = run_with_status("Reading your description…", start_intake, ss["draft"], about=about)
        if state:
            ss["intake"], ss["answers"], ss["round"] = state, {}, 1
            ss["free_finish"] = True  # one intake = one live run, including its results step
            ss.pop("results", None)
            ss.pop("demo_case", None)
            st.rerun()


def demo_picker() -> None:
    cases = load_demo_cases()
    st.caption("Scripted synthetic patients with precomputed results: walk through every step at zero cost.")
    for case in cases:
        with st.container(border=True):
            a, b = st.columns([5, 1])
            a.markdown(f"**{case['title']}**  \n{case['text']}")
            cached = load_cached(case["id"])
            if b.button("Walk through", key=f"demo_{case['id']}", use_container_width=True, type="primary"):
                if cached:
                    ss["intake"], ss["answers"] = cached["intake"], cached.get("answers", {})
                    ss["demo_case"], ss["round"] = case["id"], 1
                    ss["pending_draft"] = case["text"]
                    ss.pop("results", None)
                    st.rerun()
                else:
                    ss["pending_draft"] = case["text"]
                    ss["pending_start_mode"] = ui_common.START_NEW
                    st.toast("No cached run for this case yet: its text is in the New intake form. Press Analyse.")
                    st.rerun()
            if cached:
                b.caption(f"cached · {cached['intake'].get('mode', '?')}")


# ------------------------------------------------------------------ stage 2+3: review + follow-up

def _defaults(q: Question, answers: dict):
    if q.kind == "multi":
        return [c for c, _ in q.options if answers.get(c) is True]
    if q.kind == "scale":
        return int(answers.get(q.code, 0) or 0)
    v = answers.get(q.code)
    return v if isinstance(v, list) else ([v] if v else [])


def render_question(q: Question, answers: dict):
    default = _defaults(q, answers)
    if q.kind == "multi":
        st.markdown(f"**{q.prompt}**")
        picked = []
        for code, label in q.options:
            if st.checkbox(label, value=code in default, key=f"q_{q.id}_{code}_{ss.get('round', 1)}"):
                picked.append(code)
        if q.help:
            st.caption(q.help)
        return picked
    if q.kind == "scale":
        return st.slider(q.prompt, 0, 10, value=default, key=f"q_{q.id}_{ss.get('round', 1)}")
    labels = dict(q.options)
    if len(q.options) <= 16:
        return st.pills(q.prompt, options=list(labels), format_func=labels.get, selection_mode="multi",
                        default=[d for d in default if d in labels], key=f"q_{q.id}_{ss.get('round', 1)}") or []
    return st.multiselect(q.prompt, options=list(labels), format_func=labels.get,
                          default=[d for d in default if d in labels], key=f"q_{q.id}_{ss.get('round', 1)}")


def questions_stage() -> None:
    state = ss["intake"]
    if state.get("stage") == "stopped":
        ui_common.steps(1)
        st.title("Please seek help now")
        ui_common.render_red_flags(state["red_flags"])
        with st.expander("What the tool read (personal details removed)"):
            ui_common.render_redaction(state["redaction"])
        if st.button("← Edit my description"):
            ss.pop("intake", None)
            st.rerun()
        return

    ui_common.steps(2)
    st.title("A few follow-up questions")
    if ss.get("demo_case"):
        st.caption(f"Demo case · answers are pre-filled from the script ({state.get('mode')} run). Change any to re-run live.")

    left, right = st.columns([1, 1], gap="large")
    with left:
        st.markdown("#### What we understood")
        ui_common.render_groups(state["symptoms"])
        with st.expander("👤 Profile for trial matching (age, sex, ethnicity, conditions)"):
            ui_common.render_profile(state["symptoms"])
        with st.expander("What the AI saw (personal details removed)", expanded=True):
            ui_common.render_redaction(state["redaction"])

    with right:
        st.markdown("#### Tell us a bit more")
        questions = [Question.from_dict(q) for q in state["questions"]]
        answers = dict(ss.get("answers", {}))
        with st.form("followup"):
            form = {}
            for q in questions:
                form[q.id] = render_question(q, answers)
                st.write("")
            c1, c2 = st.columns(2)
            more = c1.form_submit_button("Ask me more questions", use_container_width=True,
                                         disabled=ss.get("round", 1) >= 2)
            done = c2.form_submit_button("See possible conditions & trials →", type="primary",
                                         use_container_width=True)

        if more or done:
            answers.update(answers_from_form(questions, form))
            ss["answers"] = answers
        if more:
            state["questions"] = more_questions(state, answers)
            ss["round"] = ss.get("round", 1) + 1
            st.rerun()
        if done:
            cached = load_cached(ss["demo_case"]) if ss.get("demo_case") else None
            if cached and cached.get("answers") == answers and cached.get("results"):
                ss["results"] = cached["results"]
            elif not ss.get("free_finish") and not ui_common.can_run_live():
                st.warning("No live runs left this session. Load a demo case without changing its answers to see cached results.")
                return
            else:
                if not ss.pop("free_finish", False):
                    ui_common.count_live_run()
                results = run_with_status("Working on your results…", finish_intake, state, answers)
                if results is None:
                    return
                ss["results"] = results
            st.switch_page("pages/2_Results.py")

    if st.button("← Edit my description"):
        ss.pop("intake", None)
        st.rerun()


if "intake" in ss:
    questions_stage()
else:
    describe_stage()
