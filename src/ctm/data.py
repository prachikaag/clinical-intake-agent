"""Load trials, patients and labels from the bundled sample set or from TREC CT via ir_datasets."""
import csv
import json
from dataclasses import dataclass, field

from .config import SAMPLE_DIR

TREC_IDS = {
    "2021": "clinicaltrials/2021/trec-ct-2021",
    "2022": "clinicaltrials/2021/trec-ct-2022",
}


@dataclass
class Trial:
    doc_id: str
    title: str
    condition: str
    summary: str
    eligibility: str

    @property
    def search_text(self) -> str:
        return f"{self.title} {self.condition} {self.summary}"


@dataclass
class Dataset:
    trials: dict[str, Trial]
    patients: dict[str, str]  # query_id -> patient note
    qrels: dict[str, dict[str, int]] = field(default_factory=dict)  # query_id -> doc_id -> 0/1/2


def load_sample() -> Dataset:
    trials = {}
    with open(SAMPLE_DIR / "trials.jsonl") as f:
        for line in f:
            t = json.loads(line)
            trials[t["doc_id"]] = Trial(**t)
    patients = {}
    with open(SAMPLE_DIR / "patients.jsonl") as f:
        for line in f:
            p = json.loads(line)
            patients[p["query_id"]] = p["text"]
    qrels: dict[str, dict[str, int]] = {}
    with open(SAMPLE_DIR / "qrels.tsv") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            qrels.setdefault(row["query_id"], {})[row["doc_id"]] = int(row["relevance"])
    return Dataset(trials, patients, qrels)


def load_trec(year: str = "2021", judged_only: bool = True, limit_patients: int | None = None) -> Dataset:
    """Load TREC CT. judged_only keeps just the trials that appear in the labels (~25K, not 375K),
    which keeps indexing fast and the evals valid."""
    import ir_datasets  # imported here so the sample set works without it

    ds = ir_datasets.load(TREC_IDS[year])
    qrels: dict[str, dict[str, int]] = {}
    for q in ds.qrels_iter():
        qrels.setdefault(q.query_id, {})[q.doc_id] = q.relevance

    patients = {q.query_id: q.text for q in ds.queries_iter()}
    if limit_patients:
        keep = sorted(patients)[:limit_patients]
        patients = {k: patients[k] for k in keep}
        qrels = {k: v for k, v in qrels.items() if k in patients}

    wanted = {d for judged in qrels.values() for d in judged} if judged_only else None
    trials = {}
    for doc in ds.docs_iter():
        if wanted is not None and doc.doc_id not in wanted:
            continue
        trials[doc.doc_id] = Trial(
            doc_id=doc.doc_id,
            title=doc.title or "",
            condition=doc.condition or "",
            summary=doc.summary or "",
            eligibility=doc.eligibility or "",
        )
    return Dataset(trials, patients, qrels)


def load(source: str = "sample", **kwargs) -> Dataset:
    if source == "sample":
        return load_sample()
    if source.startswith("trec"):
        return load_trec(source.removeprefix("trec").strip("-_") or "2021", **kwargs)
    raise ValueError(f"Unknown source: {source}")
