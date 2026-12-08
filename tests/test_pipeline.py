import os
import sys
from pathlib import Path

os.environ["CTM_OFFLINE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ctm.evals import metrics as evals  # noqa: E402
from ctm.trials.checker import CriterionResult, aggregate  # noqa: E402
from ctm.trials.criteria import split_criteria  # noqa: E402
from ctm.data import load_sample  # noqa: E402
from ctm.pipeline import Matcher  # noqa: E402
from ctm.trials.retrieval import rrf  # noqa: E402


def test_sample_data_loads():
    ds = load_sample()
    assert len(ds.trials) == 12 and len(ds.patients) == 5
    assert ds.qrels["P1"]["T001"] == 2


def test_split_criteria():
    crit = split_criteria("Inclusion Criteria:\n- Age 18 or older\n- Diabetes\nExclusion Criteria:\n- Pregnancy")
    assert [(c.kind, c.text) for c in crit] == [
        ("inclusion", "Age 18 or older"), ("inclusion", "Diabetes"), ("exclusion", "Pregnancy")]


def test_aggregate_labels():
    met_inc = CriterionResult("inclusion", "x", "met")
    excl = CriterionResult("exclusion", "y", "met")
    assert aggregate([met_inc], relevant=True) == 2
    assert aggregate([met_inc, excl], relevant=True) == 1
    assert aggregate([met_inc], relevant=False) == 0


def test_rrf_prefers_docs_ranked_high_in_both():
    fused = rrf([[("a", 1), ("b", 1)], [("b", 1), ("c", 1)]])
    assert fused[0][0] == "b"


def test_metrics():
    judged = {"A": 2, "B": 1, "C": 0}
    assert evals.ndcg_at_k(["A", "B", "C"], judged) == 1.0
    assert evals.reciprocal_rank(["C", "A"], judged) == 0.5
    assert evals.recall_at_k(["A"], judged) == 1.0


def test_end_to_end_offline():
    ds = load_sample()
    res = Matcher(ds.trials, use_embeddings=False).match(ds.patients["P1"], "P1")
    assert res.ranking[0] == "T001"  # diabetes + metformin trial ranks first
    by_id = {d.doc_id: d for d in res.decisions}
    assert by_id["T001"].label == 2
    assert by_id["T002"].label == 1  # type 1 diabetes trial excludes type 2 patients
    supported, total = evals.citation_faithfulness(res.decisions, ds.patients["P1"])
    assert total > 0 and supported == total
