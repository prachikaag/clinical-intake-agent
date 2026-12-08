"""PII redaction eval on 50 synthetic notes with planted identifiers. Writes results/pii.json and results/pii.md.

  python scripts/run_pii_eval.py               # Presidio + regex (if installed) and regex-only
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ctm.config import RESULTS_DIR  # noqa: E402
from ctm.evals.pii import make_notes, score  # noqa: E402
from ctm.intake.redact import redact  # noqa: E402


def main(n: int = 50):
    notes = make_notes(n)
    runs = {"regex only": score(notes, lambda t: redact(t, use_presidio=False)),
            "presidio + regex": score(notes, redact)}
    if runs["presidio + regex"]["engine"] == "regex":
        runs.pop("presidio + regex")  # presidio not installed
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "pii.json").write_text(json.dumps({"notes": n, "runs": runs}, indent=2))

    types = sorted({t for r in runs.values() for t in r["per_entity"]})
    lines = [f"# PII redaction: {n} synthetic notes with planted identifiers", "",
             "| Engine | Recall | Precision | Clinical facts kept | " + " | ".join(types) + " |",
             "|---|---|---|---|" + "---|" * len(types)]
    for name, r in runs.items():
        cells = [f"{r['per_entity'].get(t, {}).get('recall', 0):.0%}" for t in types]
        lines.append(f"| {name} | {r['recall']:.1%} | {r['precision']:.1%} | {r['clinical_retention']:.1%} | "
                     + " | ".join(cells) + " |")
    out = "\n".join(lines)
    (RESULTS_DIR / "pii.md").write_text(out + "\n")
    print(out)


if __name__ == "__main__":
    main()
