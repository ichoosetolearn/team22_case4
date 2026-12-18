import json
import os
import numpy as np

class IndexStore:
    """Файловое хранилище чанков и эмбеддингов."""

    def __init__(self, index_dir: str):
        self.index_dir = index_dir
        os.makedirs(index_dir, exist_ok=True)
        self.chunks_path = os.path.join(index_dir, "chunks.json")
        self.embeddings_path = os.path.join(index_dir, "embeddings.npy")
        self.meta_path = os.path.join(index_dir, "meta.json")

    def save(self, chunks: list[dict], embeddings: np.ndarray, meta: dict) -> None:
        with open(self.chunks_path, "w", encoding="utf-8") as f:
            json.dump(chunks, f, ensure_ascii=False)
        np.save(self.embeddings_path, embeddings)
        with open(self.meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False)

    def exists(self) -> bool:
        return all(
            os.path.exists(p)
            for p in (self.chunks_path, self.embeddings_path, self.meta_path)
        )

    def load(self) -> tuple[list[dict], np.ndarray, dict]:
        with open(self.chunks_path, encoding="utf-8") as f:
            chunks = json.load(f)
        embeddings = np.load(self.embeddings_path)
        with open(self.meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        return chunks, embeddings, meta
