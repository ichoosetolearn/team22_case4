import numpy as np
from sentence_transformers import SentenceTransformer


class VectorRetriever:
    def __init__(self, chunks: list[dict], embeddings: np.ndarray, model: SentenceTransformer):
        self.chunks = chunks
        self.embeddings = embeddings
        self.model = model

    @classmethod
    def from_chunks(cls, chunks: list[dict], model_name: str) -> "VectorRetriever":
        model = SentenceTransformer(model_name)
        texts = [c["text"] for c in chunks]
        if texts:
            embeddings = model.encode(
                texts, normalize_embeddings=True, show_progress_bar=False
            )
        else:
            embeddings = np.zeros((0, 1), dtype=np.float32)
        return cls(chunks, embeddings, model)

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        if not self.chunks or len(self.embeddings) == 0:
            return []

        q_emb = self.model.encode(
            [query], normalize_embeddings=True, show_progress_bar=False
        )[0]
        scores = self.embeddings @ q_emb
        top_idx = np.argsort(scores)[::-1][:top_k]
        results: list[dict] = []

        for rank, i in enumerate(top_idx, start=1):
            c = self.chunks[int(i)]
            results.append(
                {
                    "doc_id": c["doc_id"],
                    "source_type": "local",
                    "rank": rank,
                    "score": float(scores[int(i)]),
                    "excerpt": c["text"][:400],
                }
            )
        return results
