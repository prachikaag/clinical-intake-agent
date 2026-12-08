"""Step 2: redact PII before any text reaches the LLM.

Regex recognizers handle structured identifiers (phone, email, SSN, MRN, calendar dates, street
addresses, URLs). Presidio + spaCy `en_core_web_sm` adds PERSON and LOCATION names when installed;
without it a few name patterns ("my name is ...", "Dr. ...") still catch the common cases.

Durations and ages ("for 3 days", "58-year-old") are clinical facts and are deliberately kept:
Presidio's DATE_TIME recognizer would remove them, so we only use calendar-date regexes.
"""
import re
from dataclasses import asdict, dataclass, field
from functools import lru_cache


@dataclass
class Entity:
    type: str
    text: str
    start: int
    end: int
    source: str  # regex / presidio


@dataclass
class Redaction:
    text: str
    entities: list[Entity] = field(default_factory=list)
    engine: str = "regex"

    def to_dict(self) -> dict:
        return {"text": self.text, "engine": self.engine, "entities": [asdict(e) for e in self.entities]}

    @classmethod
    def from_dict(cls, d: dict) -> "Redaction":
        return cls(d["text"], [Entity(**e) for e in d.get("entities", [])], d.get("engine", "regex"))


_MONTHS = r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
_STREET = r"(?:street|st|avenue|ave|road|rd|boulevard|blvd|lane|ln|drive|dr|court|ct|way|place|pl|terrace|parkway|pkwy)"
_NAME = r"[A-Z][a-z]+(?:[ -][A-Z][a-z]+){0,2}"

PATTERNS: list[tuple[str, re.Pattern]] = [
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
    ("URL", re.compile(r"\b(?:https?://|www\.)\S+?(?=[,.;:!?)]?(?:\s|$))", re.I)),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("PHONE", re.compile(r"(?<!\w)(?:\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}\b")),
    ("MRN", re.compile(r"\b(?:MRN|medical record(?: number)?|patient id|record #?)\s*[:#]?\s*[A-Z]{0,3}\d{5,10}\b", re.I)),
    ("DATE", re.compile(
        r"\b\d{1,2}[/-]\d{1,2}[/-](?:\d{4}|\d{2})\b"
        r"|\b\d{4}-\d{2}-\d{2}\b"
        rf"|\b{_MONTHS}\.?\s+\d{{1,2}}(?:st|nd|rd|th)?(?:,?\s+\d{{4}})?\b"
        rf"|\b\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?{_MONTHS}(?:,?\s+\d{{4}})?\b",
        re.I)),
    # Street names must be capitalised, so "3 weeks and Dr" is not an address
    ("ADDRESS", re.compile(rf"\b\d{{1,5}}\s+(?:[A-Z][a-z]+\s+){{1,3}}(?i:{_STREET})\b\.?(?:,?\s+(?i:apt|unit|suite|#)\s*\w+)?")),
    ("ZIP", re.compile(r"\b(?:zip(?: code)?:?\s*)\d{5}(?:-\d{4})?\b", re.I)),
    # Name fallbacks for when Presidio is not available
    ("PERSON", re.compile(rf"(?:(?<=my name is )|(?<=I am )|(?<=I'm )|(?<=this is )|(?<=named ))(?-i:{_NAME})", re.I)),
    ("PERSON", re.compile(rf"\b(?:Dr|Mr|Mrs|Ms|Miss|Prof)\.?\s+{_NAME}")),
]

# Words that follow "I am"/"I'm" but are not names
_NOT_NAMES = {"Feeling", "Having", "Not", "Very", "So", "Really", "Pregnant", "Allergic", "Taking", "On",
              "Worried", "Scared", "Experiencing", "Still", "Also", "Currently", "Diabetic", "In", "A", "An"}


@lru_cache(maxsize=1)
def _presidio():
    """Load Presidio with the small spaCy model; return None if it is not installed."""
    try:
        from presidio_analyzer import AnalyzerEngine
        from presidio_analyzer.nlp_engine import NlpEngineProvider

        provider = NlpEngineProvider(nlp_configuration={
            "nlp_engine_name": "spacy",
            "models": [{"lang_code": "en", "model_name": "en_core_web_sm"}],
        })
        return AnalyzerEngine(nlp_engine=provider.create_engine(), supported_languages=["en"])
    except Exception:
        return None


# Medical words spaCy's small model sometimes tags as PERSON/LOCATION
_CLINICAL_FALSE_POSITIVES = re.compile(
    r"^(?:chest|head|left|right|arm|jaw|back|neck|stomach|abdomen|throat|heart|metformin|insulin|"
    r"ibuprofen|tylenol|advil|aspirin|lisinopril|albuterol|covid|her2|hba1c|ct|mri|er|icu)$", re.I)


def _find(text: str, use_presidio: bool) -> tuple[list[Entity], str]:
    found: list[Entity] = []
    for etype, pat in PATTERNS:
        for m in pat.finditer(text):
            if etype == "PERSON" and m.group(0).split()[0] in _NOT_NAMES:
                continue
            found.append(Entity(etype, m.group(0), m.start(), m.end(), "regex"))

    engine = "regex"
    analyzer = _presidio() if use_presidio else None
    if analyzer is not None:
        engine = "presidio+regex"
        for r in analyzer.analyze(text=text, language="en", entities=["PERSON", "LOCATION"], score_threshold=0.6):
            span = text[r.start:r.end]
            if _CLINICAL_FALSE_POSITIVES.match(span.strip()):
                continue
            found.append(Entity(r.entity_type, span, r.start, r.end, "presidio"))
    return found, engine


def _merge(entities: list[Entity]) -> list[Entity]:
    """Drop spans contained in, or overlapping, an earlier longer span."""
    entities = sorted(entities, key=lambda e: (e.start, -(e.end - e.start)))
    kept: list[Entity] = []
    for e in entities:
        if kept and e.start < kept[-1].end:
            if e.end > kept[-1].end:  # partial overlap: extend
                last = kept[-1]
                kept[-1] = Entity(last.type, last.text, last.start, e.end, last.source)
            continue
        kept.append(e)
    return kept


def redact(text: str, use_presidio: bool = True) -> Redaction:
    entities, engine = _find(text, use_presidio)
    entities = _merge(entities)
    out, pos = [], 0
    for e in entities:
        out.append(text[pos:e.start])
        out.append(f"<{e.type}>")
        pos = e.end
    out.append(text[pos:])
    for e in entities:
        e.text = text[e.start:e.end]
    return Redaction("".join(out), entities, engine)
