"""Headless UI tests with Streamlit's AppTest (offline mode, cached demo cases)."""
import json
import os
from pathlib import Path

import pytest

os.environ["CTM_OFFLINE"] = "1"
from streamlit.testing.v1 import AppTest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "demo_cases" / "cache"


def _no_errors(at):
    assert not at.exception, [e.value for e in at.exception]


def _cached(name):
    p = CACHE / f"{name}.json"
    if not p.exists():
        pytest.skip("run scripts/build_demo_cache.py first")
    return json.loads(p.read_text())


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
    cached = _cached("red_flag")
    at = AppTest.from_file(str(ROOT / "pages" / "1_Intake.py"), default_timeout=60)
    at.session_state["intake"] = cached["intake"]
    at.run()
    _no_errors(at)
    assert any("seek help" in t.value for t in at.title)


def test_results_page_from_cache():
    cached = _cached("chest_infection")
    at = AppTest.from_file(str(ROOT / "pages" / "2_Results.py"), default_timeout=60)
    at.session_state["intake"] = cached["intake"]
    at.session_state["results"] = cached["results"]
    at.run()
    _no_errors(at)
    assert any(t.value == "Your results" for t in at.title)


def test_evals_page():
    at = AppTest.from_file(str(ROOT / "pages" / "3_Evals.py"), default_timeout=60).run()
    _no_errors(at)
