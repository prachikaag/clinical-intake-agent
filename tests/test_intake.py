import os
import sys
from pathlib import Path

os.environ["CTM_OFFLINE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ctm.diagnosis.ddx import rank_bayes  # noqa: E402
from ctm.diagnosis.kb import conditions, parse_ddxplus_evidence  # noqa: E402
from ctm.diagnosis.safety import check_answers, check_text  # noqa: E402
from ctm.intake.questions import select_questions, simulated_patient_answers  # noqa: E402
from ctm.intake.redact import redact  # noqa: E402
from ctm.intake.symptoms import rule_based_symptoms  # noqa: E402
from ctm.trials.ctgov import _filters  # noqa: E402


def test_kb_loads():
    assert len(conditions()) == 49


def test_redact_keeps_clinical_facts():
    r = redact("I'm Maria Gomez, 58-year-old, cough for 3 weeks since 03/04/2025. Call 415-555-0199.", use_presidio=False)
    assert "Maria" not in r.text and "415" not in r.text and "03/04/2025" not in r.text
    assert "58-year-old" in r.text and "3 weeks" in r.text


def test_red_flags_and_negation():
    assert check_text("crushing chest pain spreading to my left arm and I'm sweating")
    assert check_text("I keep thinking I want to end my life")[0].name == "Self-harm risk"
    assert not check_text("No chest pain and no shortness of breath, just a runny nose.")
    assert check_answers({"E_159": True})


def test_symptom_groups_and_outlier():
    s = rule_based_symptoms("34-year-old woman. Cough with yellow phlegm and fever for 5 days. Also an itchy rash.")
    systems = {g["system"]: g for g in s["groups"]}
    assert s["age"] == 34 and s["sex"] == "female"
    assert systems["skin"]["outlier"] and not systems["respiratory"]["outlier"]
    assert s["evidence"]["E_201"] and s["evidence"]["E_91"]


def test_adaptive_questions_improve_ranking():
    truth = parse_ddxplus_evidence(["E_173", "E_215", "E_217", "E_201", "E_70", "E_98", "E_53", "E_55_@_V_197", "E_56_@_5"])
    known = {"E_173": True}  # the complaint a GERD patient would type
    qs = select_questions(known)
    assert 3 <= len(qs) <= 5
    known.update(simulated_patient_answers(qs, truth))
    known.update(simulated_patient_answers(select_questions(known), truth))
    assert "GERD" in [c["condition"] for c in rank_bayes(known, 3)]


def test_ctgov_filters():
    f = _filters(45, "female")
    assert "RANGE[MIN, 45 years]" in f and "FEMALE" in f
