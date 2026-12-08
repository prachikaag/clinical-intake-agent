"""Step 3: check each eligibility criterion against the patient and combine into a TREC-style label.

Labels follow TREC CT: 2 = eligible, 1 = excluded (relevant but ineligible), 0 = not relevant.
"""
import json
import re
from dataclasses import dataclass, field

from ..config import CHECKER_MODEL, MATCH_THRESHOLD, OFFLINE
from ..intake.facts import criterion_conditions, criterion_ethnicity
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
Use the profile as well as the note: age, sex, ethnicity, diagnosed and pre-existing conditions, conditions the
patient denies, and medications. If a criterion depends on ethnicity and the profile has none, use "unknown".
For every "met" or "not_met", copy the exact supporting words from the note into "evidence".
Give each criterion a "basis": one of age, sex, ethnicity, diagnosis, condition, medication, pregnancy, lab,
administrative, other.
Also say whether the trial is about this patient's conditions at all ("relevant").

Return only JSON:
{"relevant": true/false, "criteria": [{"id": 1, "status": "met", "evidence": "...", "basis": "age"}]}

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
    basis: str = ""  # age / sex / ethnicity / diagnosis / condition / medication / pregnancy / lab / administrative / other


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


_ADMIN = re.compile(
    r"informed consent|\bconsent\b|willing|able to (understand|comply|read|speak|attend)|comply with|"
    r"insurance|social security|affiliated to|speak and read|read and speak|fluent in|language|"
    r"\bown (a|an)\b|smartphone|internet access|availability of|data(set)? (is )?available|follow-?up data|"
    r"participat(e|ion) in (another|other|an interventional)|investigator'?s? (judg|opinion|discretion)|"
    r"deemed (physically|mentally|able)|surrogate|case report form|participating cent|at the time of the inclusion visit$",
    re.I)


def criterion_basis(text: str) -> str:
    if is_administrative(text):
        return "administrative"
    if re.match(r"\W*(age[ds]?\b|adults?\b)", text, re.I) or re.search(r"\d+\s*(years|yrs)\s*(of age|old)", text, re.I):
        return "age"
    if re.match(r"\W*(wo)?m[ae]n\b|\W*(fe)?males?\b", text, re.I):
        return "sex"
    if criterion_ethnicity(text):
        return "ethnicity"
    named = criterion_conditions(text)
    if named:
        return "pregnancy" if named[0][0] == "pregnancy" else "condition"
    if re.search(r"EDSS|\b(level|count|score|mg/dl|g/dl|ng/ml|egfr|alt|ast|hba1c)\b", text, re.I):
        return "lab"
    return "other"


def is_administrative(text: str) -> bool:
    """Consent, insurance, language, logistics: things a symptom description can never confirm."""
    return bool(_ADMIN.search(text))


def match_summary(criteria: list[dict], label: int, threshold: float = MATCH_THRESHOLD) -> dict:
    """Patient-facing match tier from criterion results (dicts with kind/status).

    likely   : relevant, no blockers, and >= threshold of clinical inclusion criteria confirmed met
               (administrative ones such as consent, insurance or language are left to the study team)
    possible : relevant, no blockers, but too many criteria still unconfirmed
    no       : not relevant, or a blocker (an inclusion criterion not met, or an exclusion that applies)
    """
    inc = [c for c in criteria if c["kind"] == "inclusion" and not is_administrative(c["text"])]
    met = sum(c["status"] == "met" for c in inc)
    score = met / len(inc) if inc else 0.0
    blockers = [c for c in criteria if (c["kind"] == "inclusion" and c["status"] == "not_met")
                or (c["kind"] == "exclusion" and c["status"] == "met")]
    if label == 0 or blockers:
        tier = "no"
    else:
        tier = "likely" if score >= threshold else "possible"
    admin = sum(is_administrative(c["text"]) for c in criteria)
    return {"tier": tier, "score": round(score, 3), "inclusion_met": met, "inclusion_total": len(inc),
            "blockers": len(blockers), "relevant": label != 0, "administrative": admin}


def check_trial(note: str, profile: dict, trial: Trial) -> Decision:
    criteria = split_criteria(trial.eligibility)
    if OFFLINE:
        results = [_rule_check(c, note, profile) for c in criteria]
        relevant = (any(r.status == "met" and not _is_demographic(r.text) for r in results)
                    or _about_known_condition(trial, profile))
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
            results.append(CriterionResult(c.kind, c.text, r.get("status", "unknown"), r.get("evidence", ""),
                                           r.get("basis") or criterion_basis(c.text)))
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


def _acronym(name: str) -> str:
    words = [w for w in re.split(r"[\s-]+", name) if w]
    return "".join(w[0] for w in words).upper() if len(words) >= 2 else ""


def _condition_aliases(name: str) -> list[str]:
    name = name.lower()
    aliases = {name, re.sub(r"^(relapsing[- ]remitting|primary progressive|secondary progressive|chronic|acute) ", "", name)}
    for a in list(aliases):
        if _acronym(a):
            aliases.add(_acronym(a))
    return [a for a in aliases if a]


def _mentions(text: str, alias: str) -> bool:
    if alias.isupper():  # acronyms are case-sensitive: "MS", "RRMS"
        return bool(re.search(rf"\b{re.escape(alias)}\b", text))
    return bool(re.search(rf"\b{re.escape(alias)}\b", text, re.I))


def _about_known_condition(trial: Trial, profile: dict) -> bool:
    hay = f"{trial.title} {trial.condition}"
    return any(_mentions(hay, a) for k in profile.get("diagnosed_conditions") or [] for a in _condition_aliases(k))


_AGE_BETWEEN = re.compile(r"(?:between|aged?|from)?\s*(\d{1,2})\s*(?:and|to|-|–)\s*(\d{1,3})\s*(?:years|yrs|y\b)", re.I)
_AGE_GE = re.compile(r"(?:≥|>=|>|\\>|over|above the age of|at least)\s*(\d{1,2})\s*(?:years|yrs)?|(\d{1,2})\s*(?:years|yrs)\s*(?:of age\s*)?(?:or|and)\s*(?:older|over|above)", re.I)
_AGE_LT = re.compile(r"(?:<|\\<|under|younger than|below)\s*(\d{1,2})\s*(?:years|yrs)", re.I)
_AGE_LE = re.compile(r"(?:≤|<=)\s*(\d{1,3})\s*(?:years|yrs)?", re.I)
_EDSS_NOTE = re.compile(r"EDSS[^0-9.]{0,25}(\d+(?:\.\d)?)", re.I)
_EDSS_RANGE = re.compile(r"EDSS[^0-9]{0,30}(\d+(?:\.\d)?)\s*(?:to|-|–|and)\s*(\d+(?:\.\d)?)", re.I)
_EDSS_MAX = re.compile(r"EDSS[^0-9<≤]{0,30}(?:<|\\<|≤|<=)\s*(\d+(?:\.\d)?)", re.I)

def _clinical_rules(c: Criterion, note: str, profile: dict) -> CriterionResult | None:
    text, age, sex = c.text, profile.get("age"), profile.get("sex")
    def yes_no(ok: bool, ev: str, basis: str) -> CriterionResult:
        return CriterionResult(c.kind, text, "met" if ok else "not_met", ev, basis)

    sex_only = r"\b(?! and| or| patients| participants| subjects| who| must| of child| with| partners)"
    if sex and re.match(r"\s*(men|man|males?)" + sex_only, text, re.I):
        return yes_no(sex == "male", sex, "sex")
    if sex and re.match(r"\s*(women|woman|females?)" + sex_only, text, re.I):
        return yes_no(sex == "female", sex, "sex")
    # Only criteria that are *about* age/sex; "PSA > 2.5 for an age under 49" or "Male patients must:" are not.
    about_age = re.match(r"\W*(age[ds]?\b|adults?|(wo)?m[ae]n\b|(fe)?males?\b|(patients?|participants?|subjects?)"
                         r" (aged|between|≥|>)|between \d|[≥>]?\s*\d{1,2}\s*(-|to|years|yrs))", text, re.I)
    if age is not None and about_age and re.search(r"\bage|years|yrs", text, re.I):
        ev = f"{age}-year-old"
        if m := _AGE_BETWEEN.search(text):
            return yes_no(int(m.group(1)) <= age <= int(m.group(2)), ev, "age")
        lo, hi = _AGE_GE.search(text), _AGE_LE.search(text)
        if lo and hi:
            return yes_no(int(lo.group(1) or lo.group(2)) <= age <= int(hi.group(1)), ev, "age")
        if lo:
            return yes_no(age >= int(lo.group(1) or lo.group(2)), ev, "age")
        if m := _AGE_LT.search(text):
            return yes_no(age < int(m.group(1)), ev, "age")
    if (m := _EDSS_NOTE.search(note)) and "EDSS" in text.upper():
        score = float(m.group(1))
        if r := _EDSS_RANGE.search(text):
            return yes_no(float(r.group(1)) <= score <= float(r.group(2)), m.group(0), "lab")
        if r := _EDSS_MAX.search(text):
            return yes_no(score < float(r.group(1)), m.group(0), "lab")
    known = profile.get("diagnosed_conditions") or []
    if c.kind == "inclusion" and known and re.search(r"diagnos|confirmed|patients? with|participants? with", text, re.I) \
            and not re.search(r"\bmust\b|within|since|duration", text, re.I):
        for k in known:
            if any(_mentions(text, a) for a in _condition_aliases(k)):
                low = text.lower()
                if "progressive" in low and "relapsing" not in low and "progressive" not in k:
                    return CriterionResult(c.kind, text, "not_met", k, "diagnosis")
                return CriterionResult(c.kind, text, "met", k, "diagnosis")
    if c.kind == "exclusion":
        if known and "progressive" in text.lower() and "relapsing" not in text.lower() \
                and "relapsing" in " ".join(known) and \
                any(_mentions(text, a) for k in known for a in _condition_aliases(k)):
            return CriterionResult(c.kind, text, "not_met", known[0], "diagnosis")
    return _profile_rules(c, profile)


_QUALIFIED = re.compile(r"uncontrolled|poorly controlled|unstable|severe|significant|active|acute|advanced|"
                        r"decompensated|recent|within|other than|clinically|requiring|stage\b|grade\b", re.I)
_TEST = re.compile(r"\btest|level|count|screening|serum|urine|biops|scan|mri\b", re.I)


def _profile_rules(c: Criterion, profile: dict) -> CriterionResult | None:
    """Ethnicity and pre-existing-condition criteria, checked against the patient profile."""
    text = c.text
    groups = criterion_ethnicity(text)
    if groups:
        eth = profile.get("ethnicity") or []
        if not eth:
            return CriterionResult(c.kind, text, "unknown", "", "ethnicity")
        hit = [g for g in groups if g in eth]
        return CriterionResult(c.kind, text, "met" if hit else "not_met", ", ".join(hit or eth), "ethnicity")
    named = criterion_conditions(text)
    if named and _TEST.search(text):
        return None  # "negative pregnancy test", "HBV serology": a test result, not something the patient reports
    if named:
        has = set(profile.get("pre_existing_conditions") or []) | set(profile.get("diagnosed_conditions") or [])
        has |= {"multiple sclerosis" for d in has if "multiple sclerosis" in d}
        has |= {"diabetes" for d in has if "diabetes" in d}
        denied = set(profile.get("denied_conditions") or [])
        diagnoses = " ".join(profile.get("diagnosed_conditions") or []).lower()
        qualified = _QUALIFIED.search(text)
        for name, negated in named:
            basis = "pregnancy" if name == "pregnancy" else "condition"
            if name.lower() in diagnoses:
                continue  # criteria about the trial's own disease (type, relapses, documentation) need the study team
            if name in has:
                if qualified:  # "uncontrolled hypertension", "active malignancy": having it isn't enough to decide
                    continue
                return CriterionResult(c.kind, text, "not_met" if negated else "met", name, basis)
            if name in denied:
                return CriterionResult(c.kind, text, "met" if negated else "not_met", f"no {name}", basis)
        return None  # profile is silent: fall back to wording match against the note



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
                return CriterionResult(c.kind, text, "met" if test(m) else "not_met", f"{age}-year-old", "age")
    if text.strip().lower() in {"female", "male"} and sex:
        word = re.search(r"\b(woman|female|girl|man|male|boy)\b", note, re.I)
        status = "met" if text.strip().lower() == sex else "not_met"
        return CriterionResult(c.kind, text, status, word.group(0) if word else "", "sex")

    if (r := _clinical_rules(c, note, profile)) is not None:
        return r
    basis = criterion_basis(text)
    terms = [t for t in tokenize(text) if t not in _SKIP]
    if not terms:
        return CriterionResult(c.kind, text, "unknown", "", basis)
    for sentence in _sentences(note):
        if all(t in tokenize(sentence) for t in terms):
            status = "not_met" if _NEGATION.search(sentence) else "met"
            return CriterionResult(c.kind, text, status, sentence, basis)
    return CriterionResult(c.kind, text, "unknown", "", basis)
