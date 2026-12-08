"""DDXPlus knowledge base: 49 conditions, 223 evidence questions (symptoms and history).

Source: DDXPlus (Fansi Tchango et al., NeurIPS 2022, CC-BY 4.0). Only the two small release JSON
files are committed; the patient CSVs are downloaded by scripts/run_ddx_eval.py.
"""
import json
import re
from dataclasses import dataclass
from functools import lru_cache

from ..config import DDXPLUS_DIR

# Some DDXPlus English labels are literal machine translations of the French originals.
LABEL_FIXES = {
    "heartbreaking": "tearing", "haunting": "shooting / stabbing", "tedious": "dull / nagging",
    "sensitive": "tender", "a knife stroke": "like a knife", "a pulse": "pulsing / throbbing",
    "sickening": "nauseating", "palace": "palate", "ischio jambier(R)": "hamstring(R)",
    "ischio jambier(L)": "hamstring(L)", "Caraibes": "Caribbean", "N": "No", "Y": "Yes",
}

PAIN = {"present": "E_53", "location": "E_55", "character": "E_54", "intensity": "E_56",
        "radiation": "E_57", "precision": "E_58", "onset_speed": "E_59"}


@dataclass
class Evidence:
    code: str
    question: str
    data_type: str  # B boolean, C categorical/scale, M multi-choice
    is_antecedent: bool
    parent: str  # code_question: the gating question
    values: dict[str, str]  # value code -> English label (C/M with named values)
    scale: list  # numeric possible values (C scales)
    default: object


@dataclass
class Condition:
    name: str
    icd10: str
    severity: int  # 1 = most severe ... 5 = least
    symptoms: set[str]
    antecedents: set[str]

    @property
    def evidence(self) -> set[str]:
        return self.symptoms | self.antecedents


def _fix(label: str) -> str:
    return LABEL_FIXES.get(label, label)


@lru_cache(maxsize=1)
def evidences() -> dict[str, Evidence]:
    raw = json.loads((DDXPLUS_DIR / "release_evidences.json").read_text())
    out = {}
    for code, v in raw.items():
        values = {k: _fix(m["en"]) for k, m in v.get("value_meaning", {}).items()}
        scale = [x for x in v.get("possible-values", []) if isinstance(x, (int, float))]
        out[code] = Evidence(code, v["question_en"].strip(), v["data_type"], bool(v["is_antecedent"]),
                             v.get("code_question", code), values, scale, v.get("default_value"))
    return out


@lru_cache(maxsize=1)
def conditions() -> dict[str, Condition]:
    raw = json.loads((DDXPLUS_DIR / "release_conditions.json").read_text())
    return {
        name: Condition(name, c.get("icd10-id", ""), int(c.get("severity", 3)),
                        set(c.get("symptoms", {})), set(c.get("antecedents", {})))
        for name, c in raw.items()
    }


def condition_names() -> list[str]:
    return sorted(conditions())


def short_question(code: str) -> str:
    """Turn 'Do you have a fever (either felt or measured with a thermometer)?' into a checkbox label."""
    q = evidences()[code].question.strip()
    return re.sub(r"\s+", " ", q.replace("((", "(")) or code


def parse_ddxplus_evidence(items: list[str]) -> dict:
    """['E_91', 'E_55_@_V_89', 'E_56_@_6'] -> {'E_91': True, 'E_55': ['V_89'], 'E_56': 6}"""
    ev = evidences()
    answers: dict = {}
    for item in items:
        if "_@_" in item:
            code, val = item.split("_@_")
            e = ev.get(code)
            if e and e.data_type == "M":
                answers.setdefault(code, []).append(val)
            else:
                answers[code] = int(val) if val.lstrip("-").isdigit() else val
        else:
            answers[item] = True
    return answers


def render_answers(answers: dict, include_negatives: bool = True) -> str:
    """Plain-English summary of answered evidence, for the LLM prompt and the UI."""
    ev = evidences()
    pos, neg = [], []
    for code, val in answers.items():
        e = ev.get(code)
        if e is None:
            continue
        q = e.question.rstrip("?")
        if e.data_type == "B":
            (pos if val else neg).append(q)
        elif e.data_type == "M":
            vals = [e.values.get(v, v) for v in (val or []) if v != "V_123"]
            if vals:
                pos.append(f"{q}: {', '.join(vals)}")
        else:
            if isinstance(val, str):
                label = e.values.get(val, val)
                if label not in ("No", "NA"):
                    pos.append(f"{q}: {label}")
            elif val:
                pos.append(f"{q}: {val}/10" if e.scale and max(e.scale) == 10 else f"{q}: {val}")
    lines = [f"- YES: {p}" for p in pos]
    if include_negatives:
        lines += [f"- NO: {n}" for n in neg]
    return "\n".join(lines)
