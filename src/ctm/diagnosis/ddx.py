"""Step 5: rank possible conditions (top 5, with reasons). Never a diagnosis.

Two rankers:
- `rank_llm`: Claude reads the redacted description, symptom groups and follow-up answers.
- `rank_bayes`: naive Bayes over the DDXPlus condition -> evidence table. Runs offline, is the
  eval baseline, and drives question selection (questions.py) in both modes.
"""
import difflib
import json
import math

from ..config import DDX_MODEL, OFFLINE
from ..llm import call_json
from .kb import conditions, evidences, render_answers

# ClinicalTrials.gov-friendly search terms for DDXPlus labels
SEARCH_TERMS = {
    "URTI": "upper respiratory tract infection", "Possible NSTEMI / STEMI": "myocardial infarction",
    "Bronchospasm / acute asthma exacerbation": "asthma", "PSVT": "supraventricular tachycardia",
    "GERD": "gastroesophageal reflux disease", "SLE": "systemic lupus erythematosus",
    "HIV (initial infection)": "HIV", "Acute COPD exacerbation / infection": "COPD exacerbation",
    "Larygospasm": "laryngospasm", "Chagas": "Chagas disease", "Boerhaave": "esophageal perforation",
    "Scombroid food poisoning": "food poisoning", "Spontaneous rib fracture": "rib fracture",
    "Localized edema": "edema", "Acute pulmonary edema": "pulmonary edema",
    "Pulmonary neoplasm": "lung cancer", "Pancreatic neoplasm": "pancreatic cancer",
}

# P(evidence present | condition): in the condition's list vs not
P_SYMPTOM, P_ANTECEDENT, P_OTHER = 0.65, 0.35, 0.03
# Naive Bayes double-counts correlated evidence; dividing log-odds by T gives saner probabilities.
TEMPERATURE = 4.0


def search_term(condition: str) -> str:
    return SEARCH_TERMS.get(condition, condition)


def _present(val) -> bool | None:
    """True/False for an answered evidence, None if it carries no yes/no information."""
    if isinstance(val, bool):
        return val
    if isinstance(val, list):
        return bool([v for v in val if v != "V_123"])
    if isinstance(val, (int, float)):
        return val > 0
    if isinstance(val, str):
        return val not in ("V_10", "V_11", "V_123")
    return None


def bayes_scores(answers: dict) -> dict[str, float]:
    """Posterior over the 49 DDXPlus conditions given answered evidence (uniform prior)."""
    ev = evidences()
    logp = {}
    for name, c in conditions().items():
        s = 0.0
        for code, val in answers.items():
            present = _present(val)
            if present is None or code not in ev:
                continue
            if code in c.symptoms:
                p = P_SYMPTOM
            elif code in c.antecedents:
                p = P_ANTECEDENT
            else:
                p = P_OTHER
            s += math.log(p if present else 1 - p)
        logp[name] = s
    m = max(logp.values())
    z = sum(math.exp((v - m) / TEMPERATURE) for v in logp.values())
    return {k: math.exp((v - m) / TEMPERATURE) / z for k, v in logp.items()}


def rank_bayes(answers: dict, k: int = 5) -> list[dict]:
    post = bayes_scores(answers)
    ev, conds = evidences(), conditions()
    out = []
    for name, p in sorted(post.items(), key=lambda x: x[1], reverse=True)[:k]:
        c = conds[name]
        support = [ev[code].question.rstrip("?") for code, v in answers.items()
                   if code in c.evidence and _present(v)]
        against = [ev[code].question.rstrip("?") for code, v in answers.items()
                   if code in c.symptoms and _present(v) is False]
        reasons = [f"Reported: {s}" for s in support[:3]] + [f"Not reported: {a}" for a in against[:1]]
        out.append({"condition": name, "likelihood": round(p, 3), "reasons": reasons or ["Weak match on the answers given"],
                    "icd10": c.icd10, "search_term": search_term(name), "source": "bayes"})
    return out


DDX_PROMPT = """You support a clinical intake tool. Based on the patient's description and answers, list the
{k} most likely possible conditions for the patient to discuss with a doctor. This is not a diagnosis.

{vocab}

For each condition give:
- "likelihood": your probability estimate from 0 to 1 (the list need not sum to 1)
- "reasons": 1-3 short reasons that cite what the patient reported or denied
- "search_term": a short term for searching ClinicalTrials.gov for this condition

Return only JSON:
{{"conditions": [{{"condition": "...", "likelihood": 0.4, "reasons": ["..."], "search_term": "..."}}]}}

Age: {age}  Sex: {sex}
Patient description (personal details redacted):
<description>{text}</description>

Symptom groups:
{groups}

Follow-up answers:
{answers}"""


def rank_llm(text: str, symptoms: dict, answers: dict, k: int = 5, restrict: bool = False) -> list[dict]:
    names = sorted(conditions())
    if restrict:
        vocab = "Choose only from this list of conditions:\n" + "\n".join(f"- {n}" for n in names)
    else:
        vocab = ("Prefer these labels when they fit, otherwise use standard medical names:\n"
                 + ", ".join(names))
    prompt = DDX_PROMPT.format(
        k=k, vocab=vocab, age=symptoms.get("age") or "unknown", sex=symptoms.get("sex") or "unknown",
        text=text or "(none)", groups=json.dumps(symptoms.get("groups", []), indent=1),
        answers=render_answers(answers) or "(none)")
    out = call_json(DDX_MODEL, prompt).get("conditions", [])
    ranked = []
    lower = {n.lower(): n for n in names}
    for c in out[:k]:
        name = str(c.get("condition", "")).strip()
        if restrict:
            hit = lower.get(name.lower()) or next(iter(difflib.get_close_matches(name, names, n=1, cutoff=0.6)), None)
            if not hit:
                continue
            name = hit
        cond = conditions().get(name)
        ranked.append({
            "condition": name,
            "likelihood": float(c.get("likelihood", 0) or 0),
            "reasons": list(c.get("reasons", []))[:3],
            "icd10": cond.icd10 if cond else "",
            "search_term": c.get("search_term") or search_term(name),
            "source": "claude",
        })
    return sorted(ranked, key=lambda x: x["likelihood"], reverse=True)


def rank_conditions(text: str, symptoms: dict, answers: dict, k: int = 5) -> list[dict]:
    if OFFLINE:
        return rank_bayes(answers, k)
    return rank_llm(text, symptoms, answers, k)
