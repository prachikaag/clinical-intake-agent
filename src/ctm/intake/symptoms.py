"""Step 3: extract symptoms from the (redacted) description and group them by body system.

Output contract (see ARCHITECTURE.md):
  {"age": int|None, "sex": "male"|"female"|None, "chief_complaint": str,
   "groups": [{"system": str, "symptoms": [str], "severity": 1-10|None, "duration": str|None, "outlier": bool}],
   "evidence": {DDXPlus code: True|False},   # what the description already tells us
   "known_conditions": [str],                # diagnoses the patient says they already have
   "ethnicity": [str], "history": [str], "denied": [str], "medications": [str]}   # see facts.py
"""
import json
import re

from ..config import OFFLINE, SYMPTOM_MODEL
from ..diagnosis.kb import evidences
from .facts import ETHNICITIES, extract_facts
from ..llm import call_json

SYSTEMS = ["cardiovascular", "respiratory", "ENT", "gastrointestinal", "neurological", "musculoskeletal",
           "skin", "genitourinary", "psychological", "general"]

SYMPTOM_PROMPT = """You are a clinical intake assistant. Read the patient's own description of how they feel
(personal details have been replaced with placeholders like <PERSON>).

1. List each distinct symptom in plain words and group them by body system. Allowed systems: {systems}.
   For each group give severity (1-10, from the patient's words, null if unclear), duration (as stated,
   null if not stated) and "outlier": true if the group does not fit with the main complaint
   (for example a rash mentioned alongside a cough).
2. Map the description to the DDXPlus evidence codes listed below. Include a code with true only when
   the patient clearly reports it, and with false only when they clearly deny it. Leave everything else out.
3. Extract age and sex if stated, and a one-line chief complaint.
4. List any condition the patient says a doctor has already diagnosed ("known_conditions"), in standard
   medical wording (for example "relapsing-remitting multiple sclerosis"). Leave it empty if none.
5. Facts trial eligibility depends on: "ethnicity" (any of {ethnicities}, only if stated), "history"
   (pre-existing conditions the patient has), "denied" (conditions the patient says they do NOT have,
   e.g. "no history of cancer" -> "cancer"; "not pregnant" -> "pregnancy") and "medications".

Return only JSON:
{{"age": int|null, "sex": "male"|"female"|null, "chief_complaint": "...",
  "groups": [{{"system": "...", "symptoms": ["..."], "severity": int|null, "duration": str|null, "outlier": bool}}],
  "evidence": {{"E_91": true}}, "known_conditions": ["..."],
  "ethnicity": [], "history": [], "denied": [], "medications": []}}

DDXPlus evidence codes:
{bank}

Patient description:
<description>{text}</description>"""


def _evidence_bank() -> str:
    return "\n".join(f"{c}: {e.question}" for c, e in evidences().items() if e.data_type == "B")


def extract_symptoms(text: str) -> dict:
    if OFFLINE:
        out = rule_based_symptoms(text)
        out["known_conditions"] = find_known_conditions(text)
        return _with_facts(out, text)
    prompt = SYMPTOM_PROMPT.format(systems=", ".join(SYSTEMS), bank=_evidence_bank(), text=text,
                                   ethnicities="; ".join(ETHNICITIES))
    out = call_json(SYMPTOM_MODEL, prompt)
    ev = evidences()
    out["evidence"] = {k: bool(v) for k, v in (out.get("evidence") or {}).items() if k in ev}
    out.setdefault("groups", [])
    out["known_conditions"] = list(dict.fromkeys(
        [str(c) for c in out.get("known_conditions") or []] + find_known_conditions(text)))
    return _with_facts(out, text)


def _with_facts(out: dict, text: str) -> dict:
    """Union the model's (or nothing's) facts with the rule-based ones."""
    facts = extract_facts(text)
    for k, v in facts.items():
        out[k] = list(dict.fromkeys([str(x) for x in out.get(k) or []] + v))
    out["history"] = [h for h in out["history"] if h not in out["denied"]]
    return out


def apply_about(symptoms: dict, about: dict | None) -> dict:
    """Merge the optional "About you" form. Form answers win over what was read from the text."""
    if not about:
        return symptoms
    if about.get("age"):
        symptoms["age"] = int(about["age"])
    if about.get("sex") in ("male", "female"):
        symptoms["sex"] = about["sex"]
    if about.get("ethnicity"):
        symptoms["ethnicity"] = list(about["ethnicity"])
    for key, field in (("diagnoses", "known_conditions"), ("conditions", "history"), ("medications", "medications")):
        items = [x.strip().lower() for x in re.split(r"[,;\n]", about.get(key) or "") if x.strip()]
        symptoms[field] = list(dict.fromkeys((symptoms.get(field) or []) + items))
    for d in symptoms.get("known_conditions") or []:  # a diagnosis is also part of the history
        if d not in symptoms.setdefault("history", []):
            symptoms["history"].append(d)
    symptoms["about_form"] = True
    return symptoms


_KNOWN = re.compile(
    r"\b(?:diagnosed with|diagnosis of|living with|known case of)\s+(?:a |an )?"
    r"([a-z][a-z'\-]*(?:\s+[a-z'\-]+){0,5}?)"
    r"(?=\s+(?:\d|in|about|around|since|for|over|last|years?|and|which|that|when|by|at|back)\b|[,.;()]|$)",
    re.I)
_NOT_DX = re.compile(r"\b(never|not|no|wasn'?t|haven'?t been)\s+(?:been\s+)?$", re.I)


def find_known_conditions(text: str) -> list[str]:
    """Diagnoses the patient reports ("I was diagnosed with relapsing-remitting MS ...")."""
    found = []
    for m in _KNOWN.finditer(text):
        if _NOT_DX.search(text[max(0, m.start() - 25):m.start()]):
            continue
        name = re.sub(r"\s+", " ", m.group(1)).strip(" -").lower()
        name = re.sub(r"\bms\b", "multiple sclerosis", name)
        if len(name) > 3 and name not in found:
            found.append(name)
    return found


# ---------- Offline rule-based extraction (wiring, tests and zero-cost demo) ----------

# phrase regex -> (symptom label, body system, DDXPlus code or None)
LEXICON: list[tuple[str, str, str, str | None]] = [
    (r"chest (pain|tightness|pressure|discomfort)|pain in (my|the) chest", "chest pain", "cardiovascular", "E_53"),
    (r"palpitation|heart (is )?(racing|pounding|fluttering)|racing heart|irregular heartbeat", "palpitations", "cardiovascular", "E_155"),
    (r"short(ness)? of breath|breathless|can'?t (catch my )?breath|difficulty breathing|trouble breathing|winded", "shortness of breath", "respiratory", "E_66"),
    (r"out of breath (with|after) (little|minimal)|breathless (on|with) exertion", "breathless on minimal effort", "respiratory", "E_64"),
    (r"\bcough(ing)? up blood|blood in (my )?(sputum|phlegm)", "coughing blood", "respiratory", "E_45"),
    (r"\bcough", "cough", "respiratory", "E_201"),
    (r"(yellow|green|colou?red) (sputum|phlegm|mucus)|productive cough", "coloured sputum", "respiratory", "E_77"),
    (r"wheez", "wheezing", "respiratory", "E_214"),
    (r"coughing fits|fits of coughing", "coughing fits", "respiratory", "E_203"),
    (r"pain (when|on) (i )?breath(e|ing)|hurts to breathe|deep breath", "pain on deep breathing", "respiratory", "E_220"),
    (r"sore throat|throat (is )?(sore|hurts|scratchy)", "sore throat", "ENT", "E_97"),
    (r"runny nose|stuffy nose|nasal congestion|blocked nose|congested", "nasal congestion", "ENT", "E_181"),
    (r"(green|yellow)(ish)? (nasal )?discharge|(green|yellow) snot", "coloured nasal discharge", "ENT", "E_182"),
    (r"(lost|loss of) (my )?(sense of )?smell", "loss of smell", "ENT", "E_103"),
    (r"hoarse|voice (is )?(deeper|raspy)|lost my voice", "hoarse voice", "ENT", "E_212"),
    (r"(trouble|difficulty|pain(ful)?) swallowing|hard to swallow", "difficulty swallowing", "ENT", "E_65"),
    (r"itchy (nose|throat)", "itchy nose or throat", "ENT", "E_169"),
    (r"swollen (glands|lymph nodes)", "swollen lymph nodes", "ENT", "E_9"),
    (r"\bfevers?\b|feverish|high temperature|temperature of \d", "fever", "general", "E_91"),
    (r"chills|shiver", "chills", "general", "E_94"),
    (r"night sweats|sweating a lot|sweaty|sweating", "sweating", "general", "E_50"),
    (r"tired|fatigue|exhausted|no energy|worn out", "fatigue", "general", "E_89"),
    (r"(lost|losing) weight|weight loss", "weight loss", "general", "E_162"),
    (r"gained weight|weight gain", "weight gain", "general", "E_96"),
    (r"pale\b|paler", "pale skin", "general", "E_154"),
    (r"(muscle aches|body aches|aching all over|achy)", "muscle aches", "musculoskeletal", "E_144"),
    (r"swelling|swollen (ankles|legs|feet)", "swelling", "general", "E_151"),
    (r"nause|feel(ing)? sick to my stomach|queasy", "nausea", "gastrointestinal", "E_148"),
    (r"vomit|throwing up|threw up", "vomiting", "gastrointestinal", "E_211"),
    (r"diarrh|loose stools", "diarrhea", "gastrointestinal", "E_51"),
    (r"heartburn|acid reflux|burning .{0,20}(stomach|throat)|sour taste", "heartburn", "gastrointestinal", "E_173"),
    (r"bloat", "bloating", "gastrointestinal", "E_30"),
    (r"black (stools?|poop)|tarry stool", "black stools", "gastrointestinal", "E_140"),
    (r"blood in (my )?(stool|poop)", "blood in stool", "gastrointestinal", "E_179"),
    (r"(no|poor|lost my|loss of) appetite|not hungry", "loss of appetite", "gastrointestinal", "E_32"),
    (r"worse after (eating|meals)", "worse after eating", "gastrointestinal", "E_215"),
    (r"stomach (pain|ache)|abdominal pain|belly (pain|ache)|tummy ache", "abdominal pain", "gastrointestinal", "E_53"),
    (r"headache|migraine|head (is )?(pounding|hurts)", "headache", "neurological", "E_53"),
    (r"dizz|lightheaded|light-headed", "dizziness", "neurological", "E_82"),
    (r"faint(ed)?\b|passed out|blacked out|lost consciousness", "fainting", "neurological", "E_159"),
    (r"confus|disoriented", "confusion", "neurological", "E_39"),
    (r"numb|tingl|pins and needles", "numbness or tingling", "neurological", "E_177"),
    (r"double vision|seeing double", "double vision", "neurological", "E_52"),
    (r"slurred speech|trouble (speaking|talking)", "difficulty speaking", "neurological", "E_63"),
    (r"(face|facial) (droop|weakness)|one side of (my )?face", "facial weakness", "neurological", "E_156"),
    (r"weak(ness)? in (my )?(arms|legs)", "limb weakness", "neurological", "E_84"),
    (r"seizure|convulsion", "seizure", "neurological", "E_43"),
    (r"(back|neck|joint|knee|shoulder|hip) pain|pain in (my )?(back|neck|joints?|knee|shoulder|hip)", "joint or back pain", "musculoskeletal", "E_53"),
    (r"stiff neck", "stiff neck", "musculoskeletal", "E_192"),
    (r"rash|hives|red (spots|patches)|itchy skin|skin (lesion|redness)", "rash or skin changes", "skin", "E_129"),
    (r"bruis|unusual bleeding", "bruising or bleeding", "skin", "E_178"),
    (r"(itchy|red|watery) eyes?|eyes? (are|is) (itchy|red|watery)", "eye irritation", "ENT", "E_74"),
    (r"anxious|anxiety|panic|nervous", "anxiety", "psychological", "E_16"),
    (r"(feel(ing)? like i'?m|afraid i'?m|going to) dying|sense of doom", "fear of dying", "psychological", "E_111"),
    (r"irritable|mood swings", "irritability", "psychological", "E_114"),
    (r"(burning|pain(ful)?) (when|on) (urinat|peeing)|burning urine", "painful urination", "genitourinary", None),
    (r"vaginal discharge", "vaginal discharge", "genitourinary", "E_163"),
    (r"(heavy|long) periods", "heavy periods", "genitourinary", "E_145"),
    # history / risk factors (no symptom group, evidence only)
    (r"\bsmok(e|er|ing)\b|cigarettes", "", "", "E_79"),
    (r"asthma|inhaler", "", "", "E_124"),
    (r"\bdiabet", "", "", "E_69"),
    (r"high blood pressure|hypertension", "", "", "E_104"),
    (r"high cholesterol", "", "", "E_71"),
    (r"\bcopd\b|emphysema", "", "", "E_123"),
    (r"pregnan", "", "", "E_167"),
    (r"(sick|ill) (family|friend|coworker|kids?)|everyone at (work|home) (is|has been) sick|contact with .{0,20}sick", "", "", "E_41"),
    (r"(recent|had a) cold", "", "", "E_116"),
    (r"daycare", "", "", "E_49"),
    (r"overweight|obese", "", "", "E_70"),
    (r"\bhiv\b", "", "", "E_2"),
    (r"(ibuprofen|advil|motrin|naproxen|aleve|nsaid)", "", "", "E_10"),
    (r"surgery (last|this) (month|week)|recent surgery", "", "", "E_196"),
    (r"(long )?(flight|plane trip)|bed ?rest|immobil", "", "", "E_110"),
    (r"blood clot|\bdvt\b", "", "", "E_109"),
]
_COMPILED = [(re.compile(p, re.I), *rest) for p, *rest in LEXICON]

_NEG = re.compile(r"\b(no|not|never|denies|deny|without|haven'?t|don'?t|doesn'?t|didn'?t|isn'?t|wasn'?t|nor)\b[^.;,]*$", re.I)
_DURATION = re.compile(r"\b(?:for|since|past|last|over)\s+(?:the\s+)?((?:\d+|a|an|one|two|three|four|five|six|seven|few|several|couple of)\s+(?:\w+\s+)?(?:minutes?|hours?|days?|weeks?|months?|years?))", re.I)
_SEVERITY_NUM = re.compile(r"\b(\d{1,2})\s*(?:/|out of)\s*10\b", re.I)
_SEVERITY_WORD = {"unbearable": 9, "excruciating": 10, "worst": 10, "severe": 8, "terrible": 8, "really bad": 7,
                  "bad": 6, "moderate": 5, "mild": 3, "slight": 2, "a little": 2}


def _negated(text: str, start: int) -> bool:
    window = text[max(0, start - 40):start]
    window = re.split(r"[.;!?]|\bbut\b", window)[-1]
    return bool(_NEG.search(window))


def rule_based_symptoms(text: str) -> dict:
    age_m = re.search(r"\b(\d{1,3})[- ](?:year|yr)s?[- ]old\b|\bI(?:'m| am) (\d{1,3})\b|\baged? (\d{1,3})\b", text, re.I)
    age = int(next(g for g in age_m.groups() if g)) if age_m else None
    sex = None
    if re.search(r"\b(woman|female|girl|mother|wife|pregnant)\b", text, re.I):
        sex = "female"
    elif re.search(r"\b(man|male|boy|father|husband)\b", text, re.I):
        sex = "male"

    groups: dict[str, dict] = {}
    evidence: dict[str, bool] = {}
    for pat, label, system, code in _COMPILED:
        for m in pat.finditer(text):
            neg = _negated(text, m.start())
            if code and code not in evidence:
                evidence[code] = not neg
            if label and not neg:
                g = groups.setdefault(system, {"system": system, "symptoms": [], "severity": None,
                                               "duration": None, "outlier": False, "_pos": m.start()})
                if label not in g["symptoms"]:
                    g["symptoms"].append(label)
            break

    # per-group duration/severity: nearest mention in the same sentence
    sentences = [(s.start(), s.group(0)) for s in re.finditer(r"[^.!?]+[.!?]?", text)]
    for g in groups.values():
        sent = next((s for st, s in reversed(sentences) if st <= g["_pos"]), text)
        d = _DURATION.search(sent) or _DURATION.search(text)
        g["duration"] = d.group(1) if d else None
        n = _SEVERITY_NUM.search(sent)
        if n:
            g["severity"] = min(int(n.group(1)), 10)
        else:
            for w, v in _SEVERITY_WORD.items():
                if re.search(rf"\b{w}\b", sent, re.I):
                    g["severity"] = v
                    break

    ordered = sorted(groups.values(), key=lambda g: (g["_pos"]))
    if len(ordered) >= 2:
        main = max(ordered, key=lambda g: (len(g["symptoms"]), -g["_pos"]))
        related = {"cardiovascular": {"respiratory", "general", "psychological", "neurological"},
                   "respiratory": {"cardiovascular", "ENT", "general"},
                   "ENT": {"respiratory", "general"},
                   "gastrointestinal": {"general"},
                   "neurological": {"general", "psychological", "cardiovascular"},
                   "musculoskeletal": {"general", "neurological"},
                   "skin": {"general"}, "genitourinary": {"general"},
                   "psychological": {"cardiovascular", "neurological", "general"},
                   "general": set(SYSTEMS)}
        for g in ordered:
            if g is not main and g["system"] not in related.get(main["system"], set()) | {main["system"]}:
                g["outlier"] = True
    for g in ordered:
        g.pop("_pos")

    sents = re.split(r"(?<=[.!?])\s+", text.strip()) if text.strip() else [""]
    chief = next((s for s in sents if any(p.search(s) for p, label, *_ in _COMPILED if label)), sents[0])
    return {"age": age, "sex": sex, "chief_complaint": chief[:160], "groups": ordered, "evidence": evidence}


def to_json(d: dict) -> str:
    return json.dumps(d, indent=2)
