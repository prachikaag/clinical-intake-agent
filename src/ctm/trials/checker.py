"""Step 3: check each eligibility criterion against the patient and combine into a TREC-style label.

Labels follow TREC CT: 2 = eligible, 1 = excluded (relevant but ineligible), 0 = not relevant.
"""
import json
import re
from dataclasses import dataclass, field

from ..config import CHECKER_MODEL, OFFLINE
from .criteria import Criterion, split_criteria
from ..data import Trial
from ..llm import call_json
from .retrieval import tokenize

CHECK_PROMPT = """You are screening a patient for a clinical trial.
For each numbered criterion, decide its status using only the patient note:
- "met": the note supports it
- "not_met": the note contradicts it
- "unknown": the note does not say
For exclusion criteria, "met" means the exclusion applies to this patient.
For every "met" or "not_met", copy the exact supporting words from the note into "evidence".
Also say whether the trial is about this patient's conditions at all ("relevant").

Return only JSON:
{"relevant": true/false, "criteria": [{"id": 1, "status": "met", "evidence": "..."}]}

Patient profile: <profile>{profile}</profile>
Patient note: <note>{note}</note>
Trial: <trial>{title}. Condition: {condition}</trial>
Criteria:
{criteria}"""


@dataclass
class CriterionResult:
    kind: str
    text: str
    status: str  # met / not_met / unknown
    evidence: str = ""


@dataclass
class Decision:
    doc_id: str
    label: int
    results: list[CriterionResult] = field(default_factory=list)

    @property
    def met_fraction(self) -> float:
        inc = [r for r in self.results if r.kind == "inclusion"]
        return sum(r.status == "met" for r in inc) / len(inc) if inc else 0.0


def aggregate(results: list[CriterionResult], relevant: bool) -> int:
    if not relevant:
        return 0
    if any(r.kind == "exclusion" and r.status == "met" for r in results):
        return 1
    if any(r.kind == "inclusion" and r.status == "not_met" for r in results):
        return 1
    return 2


def check_trial(note: str, profile: dict, trial: Trial) -> Decision:
    criteria = split_criteria(trial.eligibility)
    if OFFLINE:
        results = [_rule_check(c, note, profile) for c in criteria]
        relevant = any(r.status == "met" and not _is_demographic(r.text) for r in results)
    else:
        numbered = "\n".join(f"{i}. [{c.kind}] {c.text}" for i, c in enumerate(criteria, 1))
        prompt = (
            CHECK_PROMPT.replace("{profile}", json.dumps(profile))
            .replace("{note}", note)
            .replace("{title}", trial.title)
            .replace("{condition}", trial.condition)
            .replace("{criteria}", numbered)
        )
        out = call_json(CHECKER_MODEL, prompt, effort="low")
        by_id = {int(c["id"]): c for c in out.get("criteria", [])}
        results = []
        for i, c in enumerate(criteria, 1):
            r = by_id.get(i, {})
            results.append(CriterionResult(c.kind, c.text, r.get("status", "unknown"), r.get("evidence", "")))
        relevant = bool(out.get("relevant", False))
    return Decision(trial.doc_id, aggregate(results, relevant), results)


# ---------- Offline rule-based checker (wiring and tests only; low accuracy by design) ----------

_NEGATION = re.compile(r"\b(no|not|never|denies|without|quit)\b", re.I)
_SKIP = {"diagnosis", "current", "currently", "history", "taking", "therapy", "prior", "least",
         "disease", "between", "diagnosed"}
_AGE_RANGE = re.compile(r"age\s+(\d+)\s+to\s+(\d+)", re.I)
_AGE_MIN = re.compile(r"age\s+(\d+)\s+years?\s+or\s+older", re.I)
_AGE_UNDER = re.compile(r"age\s+under\s+(\d+)", re.I)


def _is_demographic(text: str) -> bool:
    return bool(re.match(r"\s*(age\b|female\b|male\b)", text, re.I))


def _sentences(note: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", note) if s.strip()]


def _rule_check(c: Criterion, note: str, profile: dict) -> CriterionResult:
    age, sex = profile.get("age"), profile.get("sex")
    text = c.text
    if age is not None:
        for pattern, test in (
            (_AGE_RANGE, lambda m: int(m.group(1)) <= age <= int(m.group(2))),
            (_AGE_MIN, lambda m: age >= int(m.group(1))),
            (_AGE_UNDER, lambda m: age < int(m.group(1))),
        ):
            m = pattern.search(text)
            if m:
                return CriterionResult(c.kind, text, "met" if test(m) else "not_met", f"{age}-year-old")
    if text.strip().lower() in {"female", "male"} and sex:
        word = re.search(r"\b(woman|female|girl|man|male|boy)\b", note, re.I)
        status = "met" if text.strip().lower() == sex else "not_met"
        return CriterionResult(c.kind, text, status, word.group(0) if word else "")

    terms = [t for t in tokenize(text) if t not in _SKIP]
    if not terms:
        return CriterionResult(c.kind, text, "unknown")
    for sentence in _sentences(note):
        if all(t in tokenize(sentence) for t in terms):
            status = "not_met" if _NEGATION.search(sentence) else "met"
            return CriterionResult(c.kind, text, status, sentence)
    return CriterionResult(c.kind, text, "unknown")
