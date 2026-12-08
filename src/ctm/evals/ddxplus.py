"""Condition-ranking eval on DDXPlus test patients.

Settings (each scored on top-1 / top-3 / top-5 accuracy against the patient's true pathology):
- initial:      only the patient's initial complaint (what a free-text intake usually gives)
- adaptive x1:  initial + one round of adaptive questions, answered by a simulated patient
- adaptive x2:  initial + two rounds
- full:         every evidence the patient has (upper bound for the ranker)
The adaptive settings measure whether questions.py asks useful questions.
"""
import ast
import csv
import io
import json
import random

import requests

from ..config import CACHE_DIR
from ..diagnosis.ddx import rank_bayes, rank_llm
from ..diagnosis.kb import parse_ddxplus_evidence, render_answers
from ..intake.questions import select_questions, simulated_patient_answers

TEST_URL = "https://huggingface.co/datasets/aai530-group6/ddxplus/resolve/main/test.csv"


def load_patients(n: int, seed: int = 13, pool: int = 4000) -> list[dict]:
    """Stream the first `pool` rows of the DDXPlus test split (no 88 MB download), sample n with a fixed seed."""
    cache = CACHE_DIR / f"ddxplus_test_{pool}.jsonl"
    if not cache.exists():
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        rows = []
        with requests.get(TEST_URL, stream=True, timeout=60) as r:
            r.raise_for_status()
            lines = []
            for line in r.iter_lines(decode_unicode=True):
                lines.append(line)
                if len(lines) > pool:
                    break
        for row in csv.DictReader(io.StringIO("\n".join(lines))):
            rows.append({"age": int(row["AGE"]), "sex": row["SEX"], "pathology": row["PATHOLOGY"],
                         "evidences": ast.literal_eval(row["EVIDENCES"]), "initial": row["INITIAL_EVIDENCE"]})
        cache.write_text("\n".join(json.dumps(r) for r in rows))
    rows = [json.loads(line) for line in cache.read_text().splitlines()]
    return random.Random(seed).sample(rows, min(n, len(rows)))


def _hits(ranked: list[dict], truth: str) -> dict[str, int]:
    names = [r["condition"] for r in ranked]
    return {f"top{k}": int(truth in names[:k]) for k in (1, 3, 5)}


def run_patient(p: dict, use_llm: bool = False) -> dict[str, dict]:
    truth = parse_ddxplus_evidence(p["evidences"])
    initial = {p["initial"]: True}
    known = dict(initial)
    settings = {"initial": dict(known)}
    asked = 0
    for rnd in (1, 2):
        qs = select_questions(known)
        asked += sum(len(q.options) if q.kind == "multi" else 1 for q in qs)
        known.update(simulated_patient_answers(qs, truth))
        settings[f"adaptive x{rnd}"] = dict(known)
    settings["full"] = truth

    out = {}
    for name, answers in settings.items():
        out[f"bayes · {name}"] = _hits(rank_bayes(answers), p["pathology"])
    if use_llm:
        sym = {"age": p["age"], "sex": "female" if p["sex"] == "F" else "male", "groups": []}
        for name in ("adaptive x2", "full"):
            ranked = rank_llm(render_answers(settings[name]), sym, settings[name], restrict=True)
            out[f"claude · {name}"] = _hits(ranked, p["pathology"])
    out["_asked"] = {"items": asked}
    return out
