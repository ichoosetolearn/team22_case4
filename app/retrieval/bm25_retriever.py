import pymorphy3
from rank_bm25 import BM25Okapi

class BM25Retriever:
    _morph: pymorphy3.MorphAnalyzer | None = None

    @classmethod
    def _get_morph(cls) -> pymorphy3.MorphAnalyzer:
        if cls._morph is None:
            cls._morph = pymorphy3.MorphAnalyzer()
        return cls._morph

    @classmethod
    def tokenize(cls, text: str) -> list[str]:
        morph = cls._get_morph()
        tokens: list[str] = []
        for raw in text.lower().split():
            cleaned = "".join(ch for ch in raw if ch.isalpha())
            if cleaned:
                tokens.append(morph.parse(cleaned)[0].normal_form)
        return tokens

    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        tokenized = [self.tokenize(c["text"]) or ["_empty_"] for c in chunks]
        self.bm25 = BM25Okapi(tokenized) if tokenized else None

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        if not self.chunks or self.bm25 is None:
            return []
        scores = self.bm25.get_scores(self.tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        results: list[dict] = []
        for rank, i in enumerate(order, start=1):
            c = self.chunks[i]
            results.append(
                {
                    "doc_id": c["doc_id"],
                    "source_type": "local",
                    "rank": rank,
                    "score": float(scores[i]),
                    "excerpt": c["text"][:400],
                }
            )
        return results
