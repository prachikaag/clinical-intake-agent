"""Precompute intake + results for the demo cases so visitors can explore at zero cost.

  python scripts/build_demo_cache.py [--only ID ...]   # uses Claude if ANTHROPIC_API_KEY is set, else offline rules
Writes data/demo_cases/cache/<id>.json. Re-run after changing prompts or models.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ctm.config import DEMO_DIR  # noqa: E402
from ctm.diagnosis.kb import parse_ddxplus_evidence  # noqa: E402
from ctm.intake.questions import Question, simulated_patient_answers  # noqa: E402
from ctm.llm import USAGE  # noqa: E402
from ctm.pipeline import finish_intake, start_intake  # noqa: E402


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help="case ids to rebuild (default: all)")
    args = ap.parse_args()
    cases = json.loads((DEMO_DIR / "cases.json").read_text())
    if args.only:
        cases = [c for c in cases if c["id"] in args.only]
    out_dir = DEMO_DIR / "cache"
    out_dir.mkdir(exist_ok=True)
    for case in cases:
        print(f"== {case['id']}")
        state = start_intake(case["text"], progress=lambda m: print("  ", m))
        record = {"case": case["id"], "intake": state, "answers": {}, "results": None}
        if state["stage"] == "questions":
            truth = parse_ddxplus_evidence(case["truth"])
            # answer exactly the questions the UI will show, so an unchanged form hits the cache
            qs = [Question.from_dict(q) for q in state["questions"]]
            answers = simulated_patient_answers(qs, truth)
            record["answers"] = answers
            record["results"] = finish_intake(state, answers, progress=lambda m: print("  ", m))
            top = [c["condition"] for c in record["results"]["conditions"][:3]]
            print(f"   conditions: {top}; trials: {len(record['results']['trials'])}")
        else:
            print(f"   stopped: {[f['name'] for f in state['red_flags']]}")
        (out_dir / f"{case['id']}.json").write_text(json.dumps(record, indent=1, default=str))
    print(f"LLM calls: {USAGE['calls']}, tokens in/out: {USAGE['input_tokens']}/{USAGE['output_tokens']}")


if __name__ == "__main__":
    main()
