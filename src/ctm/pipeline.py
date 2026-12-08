"""Orchestration.

Demo mode (the app): `start_intake` -> follow-up form -> `finish_intake`
  redact PII -> red flags -> symptom groups -> adaptive questions -> red flags on answers
  -> possible conditions -> live ClinicalTrials.gov search -> criterion-by-criterion checks

Eval mode (TREC CT): `Matcher` = profile -> hybrid retrieval -> criterion checks -> ranked trials.
All demo-mode state is plain dicts so it can be cached to JSON (data/demo_cases) and kept in st.session_state.
"""
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable

from . import llm
from .config import OFFLINE, RERANK_K, RETRIEVE_K, TRIAL_CONDITIONS, TRIALS_CHECKED_PER_CONDITION
from .data import Trial
from .diagnosis.ddx import rank_conditions
from .diagnosis.kb import render_answers
from .diagnosis.safety import check_answers, check_text
from .intake.questions import Question, select_questions
from .intake.redact import redact
from .intake.symptoms import apply_about, extract_symptoms
from .profile import extract_profile
from .trials import ctgov
from .trials.checker import Decision, check_trial, match_summary
from .trials.retrieval import HybridRetriever

Progress = Callable[[str], None]


def _noop(_: str) -> None:
    pass


# ---------------------------------------------------------------- demo mode: intake agent

def start_intake(raw_text: str, progress: Progress = _noop, about: dict | None = None) -> dict:
    """Steps 2-4. Returns state with stage "stopped" (red flag) or "questions"."""
    t0 = time.time()
    progress("Redacting personal details")
    red = redact(raw_text)
    state: dict = {"mode": "offline" if OFFLINE else "claude", "redaction": red.to_dict()}

    progress("Checking for emergency warning signs")
    flags = check_text(red.text)
    if flags:
        state.update(stage="stopped", red_flags=[f.to_dict() for f in flags])
        return state

    progress("Grouping your symptoms")
    symptoms = extract_symptoms(red.text)
    if about:  # free-text form fields are redacted too before anything uses them
        about = {k: (redact(v).text if isinstance(v, str) else v) for k, v in about.items()}
        symptoms = apply_about(symptoms, about)
    progress("Choosing follow-up questions")
    questions = select_questions(symptoms.get("evidence", {}))
    state.update(stage="questions", red_flags=[], symptoms=symptoms,
                 questions=[q.to_dict() for q in questions], seconds=round(time.time() - t0, 1))
    return state


def more_questions(state: dict, answers: dict) -> list[dict]:
    """Second adaptive round, conditioned on the answers so far."""
    known = {**state["symptoms"].get("evidence", {}), **answers}
    return [q.to_dict() for q in select_questions(known)]


def _patient_note(state: dict, answers: dict) -> str:
    s = state["symptoms"]
    demo = ", ".join(x for x in (f"{s['age']}-year-old" if s.get("age") else "", s.get("sex") or "") if x)
    parts = [f"Patient: {demo}." if demo else "", state["redaction"]["text"]]
    facts = [("Diagnosed conditions (reported by the patient)", s.get("known_conditions")),
             ("Ethnicity", s.get("ethnicity")), ("Pre-existing conditions", s.get("history")),
             ("Denies", s.get("denied")), ("Medications", s.get("medications"))]
    for i, (label, vals) in enumerate([f for f in facts if f[1]], 1):
        parts.insert(i, f"{label}: " + "; ".join(vals) + ".")
    rendered = render_answers(answers, include_negatives=True)
    if rendered:
        parts.append("Follow-up answers:\n" + rendered)
    return "\n\n".join(p for p in parts if p)


def finish_intake(state: dict, answers: dict, progress: Progress = _noop, search_trials: bool = True) -> dict:
    """Steps 5-7. Returns results: red flags, possible conditions, screened trials, usage."""
    t0 = time.time()
    calls0 = dict(llm.USAGE)
    flags = check_answers(answers, state["symptoms"].get("age"))
    results: dict = {"mode": state.get("mode"), "answers": answers}
    if flags:
        results.update(stage="stopped", red_flags=[f.to_dict() for f in flags])
        return results

    symptoms = state["symptoms"]
    all_answers = {**symptoms.get("evidence", {}), **answers}
    progress("Ranking possible conditions")
    conditions = rank_conditions(state["redaction"]["text"], symptoms, all_answers)
    results.update(stage="done", red_flags=[], conditions=conditions, trials=[], trial_errors=[])

    if search_trials:
        note = _patient_note(state, answers)
        known = symptoms.get("known_conditions") or []
        profile = {"age": symptoms.get("age"), "sex": symptoms.get("sex"),
                   "ethnicity": symptoms.get("ethnicity") or [],
                   "diagnosed_conditions": known,
                   "pre_existing_conditions": symptoms.get("history") or [],
                   "denied_conditions": symptoms.get("denied") or [],
                   "medications": symptoms.get("medications") or [],
                   "possible_conditions_unconfirmed": [c["condition"] for c in conditions],
                   "symptoms": [s for g in symptoms.get("groups", []) for s in g.get("symptoms", [])]}
        # Diagnoses the patient already has come first: that's who trials recruit.
        targets = [{"condition": k[:1].upper() + k[1:], "search_term": k, "known": True} for k in known]
        if not targets:  # no reported diagnosis: search the top possible conditions instead
            targets = conditions[:TRIAL_CONDITIONS]
        results["trials"], results["trial_errors"] = _find_and_check_trials(targets, profile, note, progress)

    results["usage"] = {k: llm.USAGE[k] - calls0.get(k, 0) for k in llm.USAGE}
    results["seconds"] = round(time.time() - t0, 1)
    return results


def _find_and_check_trials(conditions: list[dict], profile: dict, note: str, progress: Progress):
    found, errors, seen = [], [], set()
    # same total screening budget whether we search one diagnosis or several possible conditions
    per_cond = max(TRIALS_CHECKED_PER_CONDITION, TRIALS_CHECKED_PER_CONDITION * TRIAL_CONDITIONS // max(1, len(conditions)))
    progress("Searching ClinicalTrials.gov for " + ", ".join(c["search_term"] for c in conditions))

    def search(c):
        try:
            return ctgov.search(c["search_term"], profile.get("age"), profile.get("sex")), None
        except Exception as e:  # network or API error: keep going with other conditions
            return [], f"{c['search_term']}: {type(e).__name__}"

    with ThreadPoolExecutor(max_workers=3) as pool:
        searches = list(pool.map(search, conditions))
    for c, (hits, err) in zip(conditions, searches):
        if err:
            errors.append(err)
        n = 0
        for trial, meta in hits:
            if trial.doc_id in seen or not trial.eligibility.strip():
                continue
            seen.add(trial.doc_id)
            found.append({"condition": c["condition"], "known": c.get("known", False), "trial": trial,
                          "meta": meta.to_dict(),
                          "check": n < per_cond})
            n += 1
            if n >= per_cond + 5:
                break

    to_check = [f for f in found if f["check"]]
    progress(f"Checking eligibility criteria for {len(to_check)} trials")

    def run(f):
        try:
            return check_trial(note, profile, f["trial"]), None
        except Exception as e:
            return None, f"{f['trial'].doc_id}: {type(e).__name__}: {e}"[:200]

    with ThreadPoolExecutor(max_workers=6) as pool:
        outcomes = list(pool.map(run, to_check))
    decisions = {}
    for f, (d, err) in zip(to_check, outcomes):
        if d:
            decisions[f["trial"].doc_id] = d
        if err:
            errors.append(err)

    out = []
    for f in found:
        t: Trial = f["trial"]
        d = decisions.get(t.doc_id)
        out.append({"condition": f["condition"], "known_condition": bool(f.get("known")), "nct_id": t.doc_id, "title": t.title, "summary": t.summary,
                    "conditions": t.condition, "meta": f["meta"], "decision": _decision_dict(d) if d else None})
    return out, errors


def _decision_dict(d: Decision) -> dict:
    crit = [{"kind": r.kind, "text": r.text, "status": r.status, "evidence": r.evidence, "basis": r.basis}
            for r in d.results]
    counts = {s: sum(r["status"] == s for r in crit) for s in ("met", "not_met", "unknown")}
    return {"label": d.label, "criteria": crit, "counts": counts, "met_fraction": round(d.met_fraction, 3),
            "match": match_summary(crit, d.label)}


# ---------------------------------------------------------------- eval mode: TREC matcher

@dataclass
class MatchResult:
    query_id: str
    profile: dict
    retrieved: list[tuple[str, float]]  # retrieval-only ranking
    decisions: list[Decision]  # checked candidates
    ranking: list[str]  # final ranking after checking


class Matcher:
    def __init__(self, trials: dict[str, Trial], use_embeddings: bool = True):
        self.trials = trials
        self.retriever = HybridRetriever(trials, use_embeddings=use_embeddings)

    def match(self, note: str, query_id: str = "adhoc", check: bool = True) -> MatchResult:
        profile = extract_profile(note)
        query = profile.get("search_query") or note
        retrieved = self.retriever.search(query, RETRIEVE_K)
        if not check:
            return MatchResult(query_id, profile, retrieved, [], [d for d, _ in retrieved])

        score = dict(retrieved)
        decisions = [check_trial(note, profile, self.trials[d]) for d, _ in retrieved[:RERANK_K]]
        checked = sorted(
            decisions,
            key=lambda x: (x.label, x.met_fraction, score[x.doc_id]),
            reverse=True,
        )
        tail = [d for d, _ in retrieved[RERANK_K:]]
        return MatchResult(query_id, profile, retrieved, decisions, [d.doc_id for d in checked] + tail)


__all__ = ["start_intake", "more_questions", "finish_intake", "Matcher", "MatchResult", "Question"]
