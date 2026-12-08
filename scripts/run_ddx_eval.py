"""Condition-ranking eval on DDXPlus. Writes results/ddx.json and results/ddx.md.

Examples:
  python scripts/run_ddx_eval.py --n 200            # offline naive-Bayes settings, free
  python scripts/run_ddx_eval.py --n 20 --llm       # adds Claude rows (costs API calls)
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ctm.config import DDX_MODEL, RESULTS_DIR  # noqa: E402
from ctm.evals.ddxplus import load_patients, run_patient  # noqa: E402
from ctm.llm import USAGE  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200, help="number of DDXPlus test patients")
    ap.add_argument("--llm", action="store_true", help="also score Claude (needs ANTHROPIC_API_KEY)")
    args = ap.parse_args()

    patients = load_patients(args.n)
    totals: dict[str, dict[str, float]] = {}
    asked = 0
    start = time.time()
    for i, p in enumerate(patients, 1):
        out = run_patient(p, use_llm=args.llm)
        asked += out.pop("_asked")["items"]
        for setting, hits in out.items():
            t = totals.setdefault(setting, {"top1": 0, "top3": 0, "top5": 0})
            for k, v in hits.items():
                t[k] += v
        if i % 25 == 0:
            print(f"{i}/{len(patients)}")
    n = len(patients)
    rows = [{"setting": s, **{k: v / n for k, v in t.items()}} for s, t in totals.items()]
    res = {"source": "DDXPlus test split (49 conditions)", "patients": n, "rows": rows,
           "avg_question_items_asked": asked / n, "llm_model": DDX_MODEL if args.llm else None,
           "llm_calls": USAGE["calls"], "input_tokens": USAGE["input_tokens"], "output_tokens": USAGE["output_tokens"],
           "seconds": round(time.time() - start, 1)}
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "ddx.json").write_text(json.dumps(res, indent=2))
    lines = [f"# Condition ranking: DDXPlus ({n} test patients, 49 conditions)", "",
             "| Ranker · evidence | Top-1 | Top-3 | Top-5 |", "|---|---|---|---|"]
    lines += [f"| {r['setting']} | {r['top1']:.1%} | {r['top3']:.1%} | {r['top5']:.1%} |" for r in rows]
    lines += ["", f"- Adaptive questioning asked {res['avg_question_items_asked']:.1f} yes/no items per patient over 2 rounds",
              "- `initial` = only the first complaint; `full` = every symptom the patient has (upper bound)"]
    out = "\n".join(lines)
    (RESULTS_DIR / "ddx.md").write_text(out + "\n")
    print(out)


if __name__ == "__main__":
    main()
