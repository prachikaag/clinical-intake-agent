"""Patient facts that trial eligibility depends on: ethnicity, pre-existing conditions, denials, medications.

Used by both the offline and the Claude paths (Claude's extraction is merged with these), and by the
offline eligibility checker to evaluate criteria such as "self-identified Black or African American",
"history of type 2 diabetes" or "no active malignancy".
"""
import re

# US NIH / OMB categories (what ClinicalTrials.gov eligibility text usually refers to)
ETHNICITIES: dict[str, str] = {
    "American Indian or Alaska Native": r"american indian|alaska(n)? native|native american|indigenous|first nations",
    "Asian": r"\basian\b|chinese|japanese|korean|vietnamese|filipin[oa]|south asian|east asian|indian descent|"
             r"\bindian\b(?! descent)(?=.{0,20}(descent|origin|ancestry|heritage|woman|man|patient|american))|"
             r"pakistani|bangladeshi|thai\b",
    "Black or African American": r"\bblack\b|african[- ]american|african descent|afro-?caribbean|\bafrican\b",
    "Hispanic or Latino": r"hispanic|latin[oax]\b|latine|mexican|puerto rican|cuban|dominican|salvadoran",
    "Middle Eastern or North African": r"middle eastern|north african|arab\b|persian|iranian|lebanese|egyptian",
    "Native Hawaiian or Other Pacific Islander": r"native hawaiian|pacific islander|samoan|tongan|chamorro",
    "White": r"\bwhite\b(?! blood| matter| patch| spots?| coating)|caucasian|european (descent|ancestry|origin)",
}
_ETH_RE = {k: re.compile(v, re.I) for k, v in ETHNICITIES.items()}
_ETH_CONTEXT = re.compile(r"self-?identif|ethnic|\brace\b|racial|descent|ancestry|origin|heritage|population", re.I)

# Pre-existing conditions trial criteria often name. canonical name -> pattern
CONDITIONS: dict[str, str] = {
    "type 1 diabetes": r"type (1|i|one) diabet|\bt1dm?\b|insulin[- ]dependent diabet",
    "type 2 diabetes": r"type (2|ii|two) diabet|\bt2dm?\b",
    "diabetes": r"diabet",
    "hypertension": r"hypertension|high blood pressure",
    "heart disease": r"heart (disease|failure|attack)|coronary|myocardial infarction|cardiomyopathy|\bchf\b|angina",
    "stroke": r"\bstroke\b|cerebrovascular|\btia\b",
    "cancer": r"cancer|malignan|neoplas|tumou?r|carcinoma|lymphoma|leuk(a)?emia|melanoma",
    "kidney disease": r"kidney|renal (disease|failure|impairment|insufficiency)|\bckd\b|dialysis",
    "liver disease": r"liver (disease|failure|impairment)|hepatic (impairment|disease)|cirrhosis",
    "hepatitis": r"hepatitis|\bhbv\b|\bhcv\b",
    "HIV": r"\bhiv\b|human immunodeficiency",
    "tuberculosis": r"tuberculosis|\btb\b",
    "asthma": r"asthma",
    "COPD": r"\bcopd\b|emphysema|chronic obstructive",
    "epilepsy": r"epilep|seizure disorder",
    "depression": r"depress",
    "autoimmune disease": r"autoimmune|lupus|\bsle\b|rheumatoid arthritis",
    "thyroid disease": r"thyroid",
    "multiple sclerosis": r"multiple sclerosis|\bR?RMS\b|\bMS\b",
    "obesity": r"obes|\bbmi\b\s*(>|≥|over)\s*3\d",
    "pregnancy": r"pregnan|lactat|breast-?feed|nursing",
}
_COND_RE = {k: re.compile(v, re.I if k != "multiple sclerosis" else 0) for k, v in CONDITIONS.items()}
_MS_TEXT = re.compile(r"multiple sclerosis", re.I)

_NEG_WORDS = re.compile(r"\b(no|not|never|denies|deny|without|negative for|free of|haven'?t had|don'?t have|"
                        r"doesn'?t have|absence of|excluding)\b", re.I)
_DRUG = re.compile(r"\b[a-z]{3,}(?:mab|nib|pril|sartan|olol|statin|formin|prazole|azole|cillin|mycin|tide|lukast|"
                   r"sone|olone|vir|parin|xaban|gatran|dipine|thiazide|semide|oxetine|aline|amine|mod|limus)\b", re.I)


def _negated(text: str, start: int) -> bool:
    """Negation earlier in the same clause, allowing lists: "no history of cancer, hepatitis or HIV"."""
    clause = re.split(r"[.;!?]|\bbut\b|\bhowever\b", text[:start])[-1]
    neg = list(_NEG_WORDS.finditer(clause))
    return bool(neg) and len(clause) - neg[-1].end() < 70


def find_ethnicity(text: str) -> list[str]:
    return [k for k, rx in _ETH_RE.items() if rx.search(text)]


def find_conditions(text: str) -> tuple[list[str], list[str]]:
    """(conditions the patient has, conditions the patient denies)."""
    has, denied = [], []
    for name, rx in _COND_RE.items():
        if name == "diabetes" and any(n in has + denied for n in ("type 1 diabetes", "type 2 diabetes")):
            continue
        for m in (_MS_TEXT if name == "multiple sclerosis" else rx).finditer(text):
            (denied if _negated(text, m.start()) else has).append(name)
            break
    has = [c for c in dict.fromkeys(has) if c not in denied]
    return has, list(dict.fromkeys(denied))


def find_medications(text: str) -> list[str]:
    return list(dict.fromkeys(m.group(0).lower() for m in _DRUG.finditer(text) if not _negated(text, m.start())))


def extract_facts(text: str) -> dict:
    has, denied = find_conditions(text)
    return {"ethnicity": find_ethnicity(text), "history": has, "denied": denied,
            "medications": find_medications(text)}


# ---------------------------------------------------------------- criterion checks (offline checker)

def criterion_ethnicity(text: str) -> list[str]:
    """Ethnic groups a criterion is about, or [] if it isn't an ethnicity criterion."""
    groups = [k for k, rx in _ETH_RE.items() if rx.search(text)]
    if not groups:
        return []
    # "White blood cell count" etc. are excluded by the pattern; still require context for single loose words
    if _ETH_CONTEXT.search(text) or re.match(r"\W*(self|participants?|patients?|subjects?|adults?)?\W*"
                                             r"(of\s+)?(\w+\s+){0,2}(black|white|asian|hispanic|latin)", text, re.I):
        return groups
    return []


def criterion_conditions(text: str) -> list[tuple[str, bool]]:
    """[(condition, negated_in_criterion)] for pre-existing conditions a criterion names."""
    out = []
    for name, rx in _COND_RE.items():
        rx = _MS_TEXT if name == "multiple sclerosis" and not re.search(r"\bR?RMS\b|\bMS\b", text) else rx
        if m := rx.search(text):
            out.append((name, _negated(text, m.start())))
    names = [n for n, _ in out]
    if "diabetes" in names and ("type 1 diabetes" in names or "type 2 diabetes" in names):
        out = [o for o in out if o[0] != "diabetes"]
    return out
