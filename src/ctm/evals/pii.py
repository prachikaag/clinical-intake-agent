"""PII redaction eval: synthetic patient notes with planted identifiers at known character spans.

- Recall per planted type: an identifier counts as removed if redaction covers >= 50% of its characters.
- Precision: share of redacted spans that overlap a planted identifier.
- Clinical retention: share of planted clinical facts (ages, durations, doses, pain scores) left intact.
  Over-redaction destroys exactly the details the rest of the pipeline needs.
"""
import random

FIRST = ["Sarah", "James", "Maria", "David", "Aisha", "Wei", "Priya", "Carlos", "Emily", "Omar", "Hannah",
         "Lucas", "Fatima", "Noah", "Grace", "Mateo", "Chloe", "Daniel", "Yuki", "Ethan"]
LAST = ["Lee", "Johnson", "Garcia", "Nguyen", "Patel", "Kim", "Okafor", "Smith", "Rossi", "Haddad",
        "Brown", "Martinez", "Chen", "Walker", "Silva", "Novak", "Khan", "Murphy", "Tanaka", "Lopez"]
CITIES = ["Boston", "Chicago", "Seattle", "Denver", "Atlanta", "Phoenix", "Portland", "Austin", "Miami", "Detroit"]
STREETS = ["Maple Street", "Oak Avenue", "Pine Road", "Cedar Lane", "Elm Drive", "Lake Boulevard", "Hill Court"]
MONTHS = ["January", "March", "April", "June", "August", "October", "November"]

CLINICAL = [
    ("I've had a dry cough for {dur} and a fever of 38.5.", ["{dur}"]),
    ("My chest hurts, about {pain}/10, worse when I breathe in.", ["{pain}/10"]),
    ("I'm a {age}-year-old and I take metformin 500 mg twice a day.", ["{age}-year-old", "metformin 500 mg"]),
    ("The headache started {dur} ago and comes with nausea.", ["{dur}"]),
    ("I get short of breath after one flight of stairs, for {dur} now.", ["{dur}"]),
    ("I take lisinopril 10 mg for blood pressure.", ["lisinopril 10 mg"]),
    ("My mother had Parkinson's disease and I take Advil 200 mg.", ["Parkinson's disease", "Advil 200 mg"]),
    ("It started after a trip to Mexico {dur} ago.", ["trip to Mexico", "{dur}"]),
    ("Tylenol helps a little with the pain in my left arm.", ["Tylenol", "left arm"]),
]


def _pii(rng: random.Random) -> list[tuple[str, str, str]]:
    """(template sentence with {x}, type, value) pairs."""
    first, last = rng.choice(FIRST), rng.choice(LAST)
    phone = f"({rng.randint(201, 989)}) {rng.randint(200, 999)}-{rng.randint(1000, 9999)}"
    return [
        ("My name is {x}.", "PERSON", f"{first} {last}"),
        ("You can reach me at {x}.", "PHONE", phone),
        ("My email is {x}.", "EMAIL", f"{first.lower()}.{last.lower()}{rng.randint(1, 99)}@example.com"),
        ("I was born on {x}.", "DATE", f"{rng.choice(MONTHS)} {rng.randint(1, 28)}, {rng.randint(1950, 2004)}"),
        ("Last visit was {x}.", "DATE", f"{rng.randint(1, 12)}/{rng.randint(1, 28)}/2025"),
        ("I live at {x}.", "ADDRESS", f"{rng.randint(10, 9999)} {rng.choice(STREETS)}"),
        ("My MRN is {x}.", "MRN", f"MRN {rng.randint(1000000, 9999999)}"),
        ("SSN {x} is on file.", "SSN", f"{rng.randint(100, 899)}-{rng.randint(10, 99)}-{rng.randint(1000, 9999)}"),
        ("I moved here from {x} last year.", "LOCATION", rng.choice(CITIES)),
        ("Dr. {x} referred me.", "PERSON", rng.choice(LAST)),
        # harder: no cue phrase, other formats
        ("{x} here, writing about my symptoms.", "PERSON", f"{rng.choice(FIRST)} {rng.choice(LAST)}"),
        ("My daughter {x} drove me in.", "PERSON", rng.choice(FIRST)),
        ("Text {x} if anything changes.", "PHONE", f"{rng.randint(201, 989)}.{rng.randint(200, 999)}.{rng.randint(1000, 9999)}"),
        ("It began on the {x}.", "DATE", f"{rng.randint(4, 20)}th of {rng.choice(MONTHS)}"),
        ("I was treated at a clinic in {x}.", "LOCATION", rng.choice(CITIES)),
    ]


def make_notes(n: int = 50, seed: int = 7) -> list[dict]:
    rng = random.Random(seed)
    notes = []
    for _ in range(n):
        pii = rng.sample(_pii(rng), k=rng.randint(4, 7))
        clin = rng.sample(CLINICAL, k=3)
        fill = {"dur": f"{rng.randint(2, 14)} {rng.choice(['days', 'weeks'])}", "pain": str(rng.randint(3, 9)),
                "age": str(rng.randint(19, 85))}
        parts = [(t, ty, v) for t, ty, v in pii] + [(c, "CLINICAL", keep) for c, keep in clin]
        rng.shuffle(parts)
        text, spans = "", []
        for template, ty, val in parts:
            if ty == "CLINICAL":
                sent = template.format(**fill)
                base = len(text) + (1 if text else 0)
                for k in val:
                    k = k.format(**fill)
                    i = sent.find(k)
                    spans.append({"type": "CLINICAL", "start": base + i, "end": base + i + len(k), "text": k})
            else:
                pre = template.split("{x}")[0]
                base = len(text) + (1 if text else 0)
                sent = template.replace("{x}", val)
                if ty == "PERSON" and template.startswith("Dr."):
                    start = base + len("Dr. ")
                else:
                    start = base + len(pre)
                spans.append({"type": ty, "start": start, "end": start + len(val), "text": val})
            text = f"{text} {sent}" if text else sent
        notes.append({"text": text, "spans": spans})
    return notes


def _covered(span: dict, preds: list[tuple[int, int]]) -> float:
    n = span["end"] - span["start"]
    hit = sum(max(0, min(e, span["end"]) - max(s, span["start"])) for s, e in preds)
    return hit / n if n else 0.0


def score(notes: list[dict], redact_fn) -> dict:
    per: dict[str, dict] = {}
    tp_pred = n_pred = kept = n_clin = 0
    engine = ""
    for note in notes:
        red = redact_fn(note["text"])
        engine = red.engine
        preds = [(e.start, e.end) for e in red.entities]
        planted = [s for s in note["spans"] if s["type"] != "CLINICAL"]
        for s in planted:
            d = per.setdefault(s["type"], {"found": 0, "support": 0})
            d["support"] += 1
            d["found"] += _covered(s, preds) >= 0.5
        for s in (x for x in note["spans"] if x["type"] == "CLINICAL"):
            n_clin += 1
            kept += _covered(s, preds) == 0
        for s, e in preds:
            n_pred += 1
            tp_pred += any(min(e, p["end"]) > max(s, p["start"]) for p in planted)
    found = sum(d["found"] for d in per.values())
    support = sum(d["support"] for d in per.values())
    return {
        "engine": engine, "notes": len(notes),
        "per_entity": {k: {"recall": d["found"] / d["support"], "support": d["support"]} for k, d in sorted(per.items())},
        "recall": found / support if support else 0.0,
        "precision": tp_pred / n_pred if n_pred else 0.0,
        "clinical_retention": kept / n_clin if n_clin else 0.0,
    }
