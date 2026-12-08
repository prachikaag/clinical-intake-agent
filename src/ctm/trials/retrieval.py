"""Step 2: hybrid retrieval (BM25 + optional embeddings) merged with reciprocal rank fusion."""
import re

from rank_bm25 import BM25Okapi

from ..data import Trial

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = {
    "a", "an", "and", "the", "of", "in", "with", "for", "to", "is", "has", "her", "his", "he",
    "she", "was", "are", "on", "at", "or", "no", "not", "does", "presents", "patient", "year",
    "old", "years", "who", "by", "after", "about", "per", "this", "that", "be", "as", "comes",
}


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


class BM25Index:
    def __init__(self, trials: dict[str, Trial]):
        self.ids = list(trials)
        self.bm25 = BM25Okapi([tokenize(trials[i].search_text) for i in self.ids])

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        scores = self.bm25.get_scores(tokenize(query))
        ranked = sorted(zip(self.ids, scores), key=lambda x: x[1], reverse=True)
        return ranked[:k]


class EmbeddingIndex:
    """Dense retrieval with Chroma's default embedding model. Optional: install chromadb to enable."""

    def __init__(self, trials: dict[str, Trial]):
        import chromadb

        self.collection = chromadb.Client().get_or_create_collection("trials")
        ids = list(trials)
        for start in range(0, len(ids), 500):
            batch = ids[start:start + 500]
            self.collection.add(ids=batch, documents=[trials[i].search_text for i in batch])

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        res = self.collection.query(query_texts=[query], n_results=k)
        return [(i, -d) for i, d in zip(res["ids"][0], res["distances"][0])]


def rrf(rankings: list[list[tuple[str, float]]], k: int = 60) -> list[tuple[str, float]]:
    """Reciprocal rank fusion: combine ranked lists without having to calibrate their scores."""
    fused: dict[str, float] = {}
    for ranking in rankings:
        for rank, (doc_id, _) in enumerate(ranking, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda x: x[1], reverse=True)


class HybridRetriever:
    def __init__(self, trials: dict[str, Trial], use_embeddings: bool = True):
        self.bm25 = BM25Index(trials)
        self.dense = None
        if use_embeddings:
            try:
                self.dense = EmbeddingIndex(trials)
            except Exception as e:  # chromadb missing or model download blocked
                print(f"[retrieval] embeddings disabled ({type(e).__name__}); using BM25 only")

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        rankings = [self.bm25.search(query, k)]
        if self.dense:
            rankings.append(self.dense.search(query, k))
        return rrf(rankings)[:k] if len(rankings) > 1 else rankings[0]
