"""Step 1: turn a free-text patient note into a structured profile."""
import json
import re

from .config import OFFLINE, PROFILE_MODEL
from .llm import call_json

PROFILE_PROMPT = """Extract a structured profile from this patient note.
Return only JSON with these keys:
{"age": int or null, "sex": "male" | "female" | null, "conditions": [str],
 "medications": [str], "labs": {name: value}, "negations": [str], "search_query": str}
"negations" lists things the note says the patient does NOT have or does not take.
"search_query" is a short keyword query for finding relevant clinical trials.

Patient note:
<note>{note}</note>"""


def extract_profile(note: str) -> dict:
    if OFFLINE:
        return _rule_based_profile(note)
    return call_json(PROFILE_MODEL, PROFILE_PROMPT.replace("{note}", note))


def _rule_based_profile(note: str) -> dict:
    """Offline stand-in: good enough to wire up and test the pipeline, not for real evals."""
    age = re.search(r"(\d{1,3})-year-old", note)
    sex = None
    if re.search(r"\b(woman|female|girl)\b", note, re.I):
        sex = "female"
    elif re.search(r"\b(man|male|boy)\b", note, re.I):
        sex = "male"
    return {
        "age": int(age.group(1)) if age else None,
        "sex": sex,
        "conditions": [],
        "medications": [],
        "labs": {},
        "negations": [],
        "search_query": note,
    }
