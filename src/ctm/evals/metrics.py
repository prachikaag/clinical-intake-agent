"""Step 4: metrics. Graded nDCG uses TREC labels as gains (2 eligible, 1 excluded, 0 not relevant)."""
import math
import re

from ..trials.checker import Decision


def ndcg_at_k(ranking: list[str], judged: dict[str, int], k: int = 10) -> float:
    dcg = sum(judged.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ranking[:k]))
    ideal = sorted(judged.values(), reverse=True)[:k]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def precision_at_k(ranking: list[str], judged: dict[str, int], k: int = 10) -> float:
    """Counts only eligible (label 2) trials, as in the TREC CT track."""
    return sum(judged.get(d, 0) == 2 for d in ranking[:k]) / k


def recall_at_k(ranking: list[str], judged: dict[str, int], k: int = 100) -> float:
    eligible = {d for d, g in judged.items() if g == 2}
    return len(eligible & set(ranking[:k])) / len(eligible) if eligible else 0.0


def reciprocal_rank(ranking: list[str], judged: dict[str, int]) -> float:
    for i, d in enumerate(ranking, 1):
        if judged.get(d, 0) == 2:
            return 1.0 / i
    return 0.0


def label_accuracy(decisions: list[Decision], judged: dict[str, int]) -> tuple[int, int]:
    """(correct, total) over checked trials that have a gold label."""
    pairs = [(d.label, judged[d.doc_id]) for d in decisions if d.doc_id in judged]
    return sum(p == g for p, g in pairs), len(pairs)


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def citation_faithfulness(decisions: list[Decision], note: str) -> tuple[int, int]:
    """(supported, total): evidence quotes that appear verbatim in the patient note.
    Demographic evidence such as '58-year-old' is checked the same way."""
    note_n = _norm(note)
    quotes = [r.evidence for d in decisions for r in d.results if r.status != "unknown" and r.evidence]
    return sum(_norm(q) in note_n for q in quotes), len(quotes)
