"""Red-flag rules, checked before anything else. Rule-based on purpose: deterministic, testable,
and never skipped because an LLM call failed. A match stops the flow with an emergency message."""
import re
from dataclasses import asdict, dataclass

EMERGENCY = ("These symptoms can be signs of a medical emergency. Call your local emergency number "
             "(911 in the US) or go to the nearest emergency department now. Do not wait for an online tool.")
CRISIS = ("If you are thinking about harming yourself, please reach out now: call or text 988 "
          "(Suicide & Crisis Lifeline, US) or your local emergency number.")


@dataclass
class RedFlag:
    name: str
    message: str
    matched: str

    def to_dict(self) -> dict:
        return asdict(self)


_CHEST = r"(chest (pain|pressure|tightness|discomfort)|pain in (my|the) chest|crushing)"
_NEG = re.compile(r"\b(no|not|never|denies|without|don'?t have|haven'?t had|no longer)\b[^.;!?]{0,30}$", re.I)

RULES: list[tuple[str, re.Pattern, str]] = [
    ("Possible heart attack", re.compile(
        _CHEST + r"[^.]{0,80}(arm|jaw|shoulder|sweat|short(ness)? of breath|nause|faint)"
        r"|(arm|jaw|sweat|short(ness)? of breath)[^.]{0,80}" + _CHEST, re.I), EMERGENCY),
    ("Severe breathing difficulty", re.compile(
        r"can'?t breathe|cannot breathe|unable to breathe|gasping|struggling to breathe|lips (are |turning )?(blue|grey|gray)|turning blue", re.I), EMERGENCY),
    ("Possible stroke", re.compile(
        r"face (is )?droop|drooping face|slurred speech|sudden(ly)? (weakness|numbness) (on|in) one side|"
        r"one side of my (body|face) (is )?(weak|numb)|can'?t (move|feel) (my )?(left|right) (arm|leg|side)", re.I), EMERGENCY),
    ("Thunderclap headache", re.compile(r"worst headache of my life|thunderclap|sudden,? severe headache", re.I), EMERGENCY),
    ("Possible anaphylaxis", re.compile(
        r"(throat|tongue|lips?) (is |are |feels? )?(swelling|swollen|closing)|can'?t swallow[^.]{0,40}(swell|allerg)", re.I), EMERGENCY),
    ("Loss of consciousness or seizure", re.compile(r"passed out|lost consciousness|unconscious|seizure|convuls", re.I), EMERGENCY),
    ("Heavy bleeding", re.compile(
        r"(bleeding|blood) (that )?(won'?t|will not|doesn'?t) stop|vomit(ing|ed)? blood|coughing up (a lot of )?blood|heavy bleeding", re.I), EMERGENCY),
    ("Self-harm risk", re.compile(
        r"suicid|kill myself|end my life|want to die|harm(ing)? myself|self[- ]harm", re.I), CRISIS),
    ("Possible meningitis", re.compile(r"stiff neck[^.]{0,60}(fever|rash|light)|(fever|rash)[^.]{0,60}stiff neck", re.I), EMERGENCY),
]


def _negated(text: str, start: int) -> bool:
    return bool(_NEG.search(text[max(0, start - 45):start]))


def check_text(text: str) -> list[RedFlag]:
    flags = []
    for name, pat, msg in RULES:
        for m in pat.finditer(text):
            if not _negated(text, m.start()):
                flags.append(RedFlag(name, msg, m.group(0)))
                break
    return flags


def check_answers(answers: dict, age: int | None = None) -> list[RedFlag]:
    """Red flags from the structured follow-up answers (DDXPlus codes)."""
    flags = []
    pain_sites = set(answers.get("E_55") or [])
    chest_sites = {"V_101", "V_29", "V_55", "V_56", "V_159", "V_160", "V_197"}  # chest, breast, epigastric
    intensity = answers.get("E_56") or 0
    if answers.get("E_159") or answers.get("E_43"):
        flags.append(RedFlag("Loss of consciousness or seizure", EMERGENCY, "answer: lost consciousness"))
    if answers.get("E_45") or answers.get("E_210"):
        flags.append(RedFlag("Heavy bleeding", EMERGENCY, "answer: coughing or vomiting blood"))
    if answers.get("E_156") and answers.get("E_63"):
        flags.append(RedFlag("Possible stroke", EMERGENCY, "answer: facial weakness + speech difficulty"))
    if (pain_sites & chest_sites) and isinstance(intensity, (int, float)) and intensity >= 8 and (
            answers.get("E_66") or answers.get("E_50")):
        flags.append(RedFlag("Possible heart attack", EMERGENCY, "answer: severe chest pain with breathlessness or sweating"))
    return flags
