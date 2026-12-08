"""Headless UI tests with Streamlit's AppTest (offline mode, cached demo cases)."""
import json
import os
from pathlib import Path

os.environ["CTM_OFFLINE"] = "1"
from streamlit.testing.v1 import AppTest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "demo_cases" / "cache"


def _no_errors(at):
    assert not at.exception, [e.value for e in at.exception]


def test_home_renders():
    at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60).run()
    _no_errors(at)
    assert any("Clinical Intake" in t.value for t in at.title)


def test_intake_describe_stage():
    at = AppTest.from_file(str(ROOT / "pages" / "1_Intake.py"), default_timeout=60).run()
    _no_errors(at)
    assert at.text_area(key="draft") is not None


def test_intake_live_offline_run_and_questions():
    at = AppTest.from_file(str(ROOT / "pages" / "1_Intake.py"), default_timeout=120).run()
    at.text_area(key="draft").input("I'm a 40-year-old man with a cough and fever for 3 days. Call 415-555-0199.").run()
    next(b for b in at.button if "Analyse" in b.label).click().run()
    _no_errors(at)
    state = at.session_state["intake"]
    assert state["stage"] == "questions" and "<PHONE>" in state["redaction"]["text"]
    assert any(t.value == "A few follow-up questions" for t in at.title)


def test_demo_red_flag_stops():
    cached = json.loads((CACHE / "red_flag.json").read_text())
    at = AppTest.from_file(str(ROOT / "pages" / "1_Intake.py"), default_timeout=60)
    at.session_state["intake"] = cached["intake"]
    at.run()
    _no_errors(at)
    assert any("seek help" in t.value for t in at.title)


def test_results_page_from_cache():
    cached = json.loads((CACHE / "chest_infection.json").read_text())
    at = AppTest.from_file(str(ROOT / "pages" / "2_Results.py"), default_timeout=60)
    at.session_state["intake"] = cached["intake"]
    at.session_state["results"] = cached["results"]
    at.run()
    _no_errors(at)
    assert any(t.value == "Your results" for t in at.title)


def test_evals_page():
    at = AppTest.from_file(str(ROOT / "pages" / "3_Evals.py"), default_timeout=60).run()
    _no_errors(at)


def test_speak_without_openai_key_falls_back_to_typing(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    at = AppTest.from_file(str(ROOT / "pages" / "1_Intake.py"), default_timeout=60).run()
    at.radio(key="input_method").set_value("🎙️ Speak").run()
    _no_errors(at)
    assert any("OPENAI_API_KEY" in i.value for i in at.info)
    assert at.text_area(key="draft") is not None  # typing still available


def test_transcript_fills_text_box(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    at = AppTest.from_file(str(ROOT / "pages" / "1_Intake.py"), default_timeout=60).run()
    at.session_state["pending_draft"] = "Cough and fever for 3 days."  # what a transcription stages
    at.run()
    _no_errors(at)
    assert at.text_area(key="draft").value == "Cough and fever for 3 days."


def test_start_choice_shows_demo_picker():
    at = AppTest.from_file(str(ROOT / "pages" / "1_Intake.py"), default_timeout=60)
    at.session_state["start_mode"] = "🧪 Walk through a demo"
    at.run()
    _no_errors(at)
    assert any("Walk through" in b.label for b in at.button)
    assert not any(t.key == "draft" for t in at.text_area)


def test_about_you_overrides_profile():
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from ctm.pipeline import start_intake
    state = start_intake("I have had numbness in my legs for 2 weeks.",
                         about={"age": 40, "sex": "female", "ethnicity": ["Asian"],
                                "diagnoses": "multiple sclerosis", "conditions": "type 2 diabetes", "medications": ""})
    s = state["symptoms"]
    assert s["age"] == 40 and s["ethnicity"] == ["Asian"]
    assert "multiple sclerosis" in s["known_conditions"] and "type 2 diabetes" in s["history"]


def test_offline_checker_uses_profile():
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from ctm.data import Trial
    from ctm.trials.checker import check_trial
    trial = Trial(doc_id="NCT0", title="Study in multiple sclerosis", condition="Multiple Sclerosis", summary="",
                  eligibility="Inclusion Criteria:\n- Self-identified Black or African American\n- Age 18 to 60 years\n"
                              "Exclusion Criteria:\n- History of cancer\n- Type 1 diabetes")
    profile = {"age": 32, "sex": "female", "ethnicity": ["Hispanic or Latino"], "diagnosed_conditions": ["multiple sclerosis"],
               "pre_existing_conditions": [], "denied_conditions": ["cancer"]}
    by_text = {r.text: r for r in check_trial("Patient note.", profile, trial).results}
    assert by_text["Self-identified Black or African American"].status == "not_met"
    assert by_text["Self-identified Black or African American"].basis == "ethnicity"
    assert by_text["Age 18 to 60 years"].status == "met"
    assert by_text["History of cancer"].status == "not_met"
