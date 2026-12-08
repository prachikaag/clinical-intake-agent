"""Run the 3-way comparison (BM25, hybrid, hybrid + checker) and write results/results.md.

Examples:
  python scripts/run_eval.py                          # bundled sample set, offline
  python scripts/run_eval.py --source trec2021 --limit 10 --no-embeddings
  python scripts/run_eval.py --source trec2022         # held-out test year
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ctm.evals import metrics as evals  # noqa: E402
from ctm.config import OFFLINE, RESULTS_DIR  # noqa: E402
from ctm.data import load  # noqa: E402
from ctm.llm import USAGE  # noqa: E402
from ctm.pipeline import Matcher  # noqa: E402
from ctm.trials.retrieval import BM25Index  # noqa: E402


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def score_run(rankings, qrels):
    return {
        "nDCG@10": mean([evals.ndcg_at_k(rankings[q], qrels[q]) for q in rankings]),
        "P@10": mean([evals.precision_at_k(rankings[q], qrels[q]) for q in rankings]),
        "Recall@100": mean([evals.recall_at_k(rankings[q], qrels[q]) for q in rankings]),
        "MRR": mean([evals.reciprocal_rank(rankings[q], qrels[q]) for q in rankings]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="sample", help="sample | trec2021 | trec2022")
    ap.add_argument("--limit", type=int, default=None, help="only the first N patients (saves cost)")
    ap.add_argument("--no-embeddings", action="store_true")
    args = ap.parse_args()

    kwargs = {"limit_patients": args.limit} if args.source != "sample" else {}
    ds = load(args.source, **kwargs)
    patients = {q: t for q, t in ds.patients.items() if q in ds.qrels}
    if args.source == "sample" and args.limit:
        patients = dict(list(patients.items())[: args.limit])
    print(f"{len(ds.trials)} trials, {len(patients)} patients, offline={OFFLINE}")

    bm25 = BM25Index(ds.trials)
    matcher = Matcher(ds.trials, use_embeddings=not args.no_embeddings)

    runs = {"bm25": {}, "hybrid": {}, "hybrid+checker": {}}
    correct = total = cited = quotes = 0
    start = time.time()
    for qid, note in patients.items():
        runs["bm25"][qid] = [d for d, _ in bm25.search(note, 100)]
        res = matcher.match(note, qid)
        runs["hybrid"][qid] = [d for d, _ in res.retrieved]
        runs["hybrid+checker"][qid] = res.ranking
        c, t = evals.label_accuracy(res.decisions, ds.qrels[qid])
        s, n = evals.citation_faithfulness(res.decisions, note)
        correct, total, cited, quotes = correct + c, total + t, cited + s, quotes + n
    elapsed = time.time() - start

    table = {name: score_run(r, ds.qrels) for name, r in runs.items()}
    extra = {
        "label_accuracy": correct / total if total else 0.0,
        "labeled_pairs_checked": total,
        "citation_faithfulness": cited / quotes if quotes else 0.0,
        "seconds_per_patient": elapsed / max(len(patients), 1),
        "llm_calls": USAGE["calls"],
        "input_tokens": USAGE["input_tokens"],
        "output_tokens": USAGE["output_tokens"],
        "offline_mode": OFFLINE,
        "source": args.source,
        "patients": len(patients),
    }

    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / f"results_{args.source}.json").write_text(json.dumps({"runs": table, **extra}, indent=2))
    lines = [f"# Results: {args.source} ({len(patients)} patients{', offline mode' if OFFLINE else ''})", "",
             "| Run | nDCG@10 | P@10 | Recall@100 | MRR |", "|---|---|---|---|---|"]
    for name, m in table.items():
        lines.append(f"| {name} | {m['nDCG@10']:.3f} | {m['P@10']:.3f} | {m['Recall@100']:.3f} | {m['MRR']:.3f} |")
    lines += ["", f"- Eligibility label accuracy: {extra['label_accuracy']:.1%} over {total} labeled pairs",
              f"- Citation faithfulness: {extra['citation_faithfulness']:.1%} of {quotes} evidence quotes found in the note",
              f"- Time per patient: {extra['seconds_per_patient']:.2f}s; LLM calls: {USAGE['calls']}; "
              f"tokens in/out: {USAGE['input_tokens']}/{USAGE['output_tokens']}"]
    out = "\n".join(lines)
    (RESULTS_DIR / f"results_{args.source}.md").write_text(out + "\n")
    print(out)


if __name__ == "__main__":
    main()
