"""Step 4: pick 3-5 adaptive multi-select follow-up questions from the DDXPlus question bank.

Selection: take the current naive-Bayes posterior over conditions (ddx.bayes_scores), then rank each
unanswered yes/no evidence by how evenly it splits that posterior, p(yes) * (1 - p(yes)). Questions that
every likely condition agrees on (or that none mention) carry little information and are skipped.
Pain gets its own questions (intensity 0-10, location, character) whenever pain is in play.
"""
from dataclasses import asdict, dataclass, field

from ..diagnosis.ddx import P_ANTECEDENT, P_OTHER, P_SYMPTOM, bayes_scores
from ..diagnosis.kb import PAIN, conditions, evidences, short_question

PAIN_CODES = set(PAIN.values())
# Common pain sites shown first in the location picker (DDXPlus value codes)
COMMON_SITES = ["V_101", "V_29", "V_56", "V_55", "V_197", "V_187", "V_89", "V_62", "V_124", "V_166", "V_167",
                "V_148", "V_26", "V_40", "V_127", "V_128", "V_103", "V_104", "V_87", "V_88"]


@dataclass
class Question:
    id: str
    kind: str  # "multi" (checkboxes over yes/no evidence), "scale" (0-10), "values" (multi-select values)
    prompt: str
    options: list[tuple[str, str]] = field(default_factory=list)  # (code or value code, label)
    code: str = ""  # evidence code for "scale" / "values"
    help: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Question":
        d = dict(d)
        d["options"] = [tuple(o) for o in d.get("options", [])]
        return cls(**d)


def _split_scores(known: dict, top_n: int = 8) -> tuple[dict[str, float], dict[str, float]]:
    post = bayes_scores(known)
    top = dict(sorted(post.items(), key=lambda x: x[1], reverse=True)[:top_n])
    z = sum(top.values()) or 1.0
    weights = {k: v / z for k, v in top.items()}
    conds = conditions()
    scores = {}
    for code, e in evidences().items():
        if code in known or e.data_type != "B" or code in PAIN_CODES:
            continue
        mentioned = [c for c in weights if code in conds[c].evidence]
        if not mentioned:
            continue
        p_yes = 0.0
        for c, w in weights.items():
            cond = conds[c]
            p = P_SYMPTOM if code in cond.symptoms else P_ANTECEDENT if code in cond.antecedents else P_OTHER
            p_yes += w * p
        scores[code] = p_yes * (1 - p_yes)
    return scores, weights


def select_questions(known: dict, n_symptoms: int = 6, n_history: int = 5) -> list[Question]:
    ev = evidences()
    scores, weights = _split_scores(known)
    ranked = sorted(scores, key=scores.get, reverse=True)
    symptoms = [c for c in ranked if not ev[c].is_antecedent][:n_symptoms]
    history = [c for c in ranked if ev[c].is_antecedent][:n_history]

    qs: list[Question] = []
    if symptoms:
        qs.append(Question("symptoms", "multi", "Do you also have any of these? Select all that apply.",
                           [(c, short_question(c)) for c in symptoms],
                           help="Leave unticked anything you don't have."))
    if history:
        qs.append(Question("history", "multi", "Do any of these apply to you or your history? Select all that apply.",
                           [(c, short_question(c)) for c in history]))

    conds = conditions()
    pain_likely = known.get("E_53") is True or sum(
        w for c, w in weights.items() if "E_53" in conds[c].symptoms) > 0.5
    if pain_likely and known.get("E_53") is not False:
        qs.append(Question("pain_intensity", "scale", "How intense is the pain right now? (0 = none, 10 = worst imaginable)",
                           code=PAIN["intensity"]))
        sites = ev[PAIN["location"]].values
        ordered = [s for s in COMMON_SITES if s in sites] + sorted(
            (s for s in sites if s not in COMMON_SITES and s != "V_123"), key=lambda s: sites[s])
        qs.append(Question("pain_location", "values", "Where is the pain? Select all that apply.",
                           [(s, sites[s]) for s in ordered], code=PAIN["location"]))
        chars = ev[PAIN["character"]].values
        qs.append(Question("pain_character", "values", "How would you describe the pain? Select all that apply.",
                           [(v, label) for v, label in chars.items() if v != "V_11"], code=PAIN["character"]))

    travel = "E_204"
    if travel not in known and sum(w for c, w in weights.items() if travel in conds[c].evidence) > 0.05:
        vals = ev[travel].values
        qs.append(Question("travel", "values", "Have you travelled out of the country in the last 4 weeks? Where?",
                           [(v, label) for v, label in vals.items() if v != "V_10"], code=travel))
    return qs[:5]


def answers_from_form(questions: list[Question], form: dict) -> dict:
    """form: question id -> list of selected option codes (multi/values) or an int (scale)."""
    answers: dict = {}
    for q in questions:
        val = form.get(q.id)
        if q.kind == "multi":
            chosen = set(val or [])
            for code, _ in q.options:
                answers[code] = code in chosen
        elif q.kind == "scale":
            if val is not None:
                answers[q.code] = int(val)
                if q.code == PAIN["intensity"]:
                    answers[PAIN["present"]] = int(val) > 0
        elif q.kind == "values":
            if val:
                answers[q.code] = sorted(val) if evidences()[q.code].data_type == "M" else val[0]
    return answers


def simulated_patient_answers(questions: list[Question], truth: dict) -> dict:
    """Answer questions from a DDXPlus patient's true evidence (used by the eval, no UI)."""
    form: dict = {}
    for q in questions:
        if q.kind == "multi":
            form[q.id] = [c for c, _ in q.options if truth.get(c)]
        elif q.kind == "scale":
            form[q.id] = truth.get(q.code, 0)
        elif q.kind == "values":
            v = truth.get(q.code)
            form[q.id] = v if isinstance(v, list) else ([v] if v else [])
    return answers_from_form(questions, form)
