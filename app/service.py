import time

from app.config import Settings
from app.indexing.loader import load_documents
from app.indexing.chunker import chunk_text
from app.indexing.store import IndexStore
from app.retrieval.vector_retriever import VectorRetriever
from app.retrieval.bm25_retriever import BM25Retriever
from app.generation.llm_client import LLMClient
from app.external.wikipedia import WikipediaAdapter

class RAGService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.store = IndexStore(settings.index_dir)
        self.vector_retriever: VectorRetriever | None = None
        self.bm25_retriever: BM25Retriever | None = None
        self.meta: dict = {"documents_indexed": 0, "chunks_indexed": 0}

        self.llm = LLMClient(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            model=settings.llm_model,
            timeout=settings.llm_timeout_sec,
        )
        self.wikipedia = WikipediaAdapter(
            base_url=settings.external_base_url,
            timeout=settings.external_timeout_sec,
            enabled=settings.external_enabled,
        )

        self._load_existing()

    def _load_existing(self) -> None:
        if not self.store.exists():
            return
        try:
            chunks, embeddings, meta = self.store.load()
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer(self.settings.embedding_model)
            self.vector_retriever = VectorRetriever(chunks, embeddings, model)
            self.bm25_retriever = BM25Retriever(chunks)
            self.meta = meta
        except Exception:
            self.vector_retriever = None
            self.bm25_retriever = None
            self.meta = {"documents_indexed": 0, "chunks_indexed": 0}

    def is_ready(self) -> bool:
        return self.vector_retriever is not None

    def index(self, data_dir: str) -> dict:
        start = time.time()
        docs, errors = load_documents(data_dir)

        all_chunks: list[dict] = []

        for d in docs:
            all_chunks.extend(
                chunk_text(
                    d["text"],
                    d["doc_id"],
                    chunk_size=self.settings.chunk_size,
                    overlap=self.settings.chunk_overlap,
                )
            )

        self.vector_retriever = VectorRetriever.from_chunks(
            all_chunks, self.settings.embedding_model
        )
        self.bm25_retriever = BM25Retriever(all_chunks)
        self.meta = {
            "documents_indexed": len(docs),
            "chunks_indexed": len(all_chunks),
            "data_dir": data_dir,
        }
        self.store.save(all_chunks, self.vector_retriever.embeddings, self.meta)

        return {
            "status": "ok",
            "documents_indexed": len(docs),
            "chunks_indexed": len(all_chunks),
            "elapsed_sec": round(time.time() - start, 2),
            "errors": errors,
        }

    async def ask(self, question: str, mode: str, top_k: int, retrieval_method: str = None) -> dict:
        external_info = {"used": False, "status": "disabled"}
        retrieved: list[dict] = []

        if not self.is_ready():
            return {
                "status": "error",
                "answer": "",
                "sources": [],
                "retrieved": [],
                "external_source": external_info,
                "error_message": "index is not ready; call POST /index first",
            }

        # 1) локальный поиск
        if retrieval_method == 'lexical':
            retrieved = self.bm25_retriever.search(question, top_k=top_k)
        else:
            retrieved = self.vector_retriever.search(question, top_k=top_k)

        # 2) внешний источник (только если запрошен)
        if mode == "local_plus_external":
            ext_results, ext_status = await self.wikipedia.search(question, top_k=3)
            external_info = {
                "used": ext_status == "ok" and bool(ext_results),
                "status": ext_status,
            }
            if ext_results:
                offset = len(retrieved)
                for i, r in enumerate(ext_results):
                    r["rank"] = offset + i + 1
                retrieved = retrieved + ext_results

        # 3) оценка достаточности: top-1 local-score
        top_local_score = max(
            (r["score"] for r in retrieved if r["source_type"] == "local"),
            default=0.0,
        )

        if not retrieved:
            return {
                "status": "insufficient_evidence",
                "answer": "Нет документов для поиска ответа.",
                "sources": [],
                "retrieved": retrieved,
                "external_source": external_info,
            }

        if top_local_score < self.settings.score_threshold:
            return {
                "status": "insufficient_evidence",
                "answer": "Документы не содержат подходящего ответа.",
                "sources": [],
                "retrieved": retrieved,
                "external_source": external_info,
            }

        # 4) генерация по локальным фрагментам
        local_contexts = [r for r in retrieved if r["source_type"] == "local"][:top_k]
        try:
            answer = await self.llm.generate(question, local_contexts)
        except Exception as e:
            return {
                "status": "error",
                "answer": "",
                "sources": [],
                "retrieved": retrieved,
                "external_source": external_info,
                "error_message": f"LLM error: {type(e).__name__}: {e}",
            }

        if not answer.strip() or "недостаточно данных" in answer.lower():
            return {
                "status": "insufficient_evidence",
                "answer": answer.strip(),
                "sources": [],
                "retrieved": retrieved,
                "external_source": external_info,
            }

        # 5) формируем sources
        sources: list[dict] = []
        seen: set[tuple] = set()
        for r in local_contexts:
            key = ("local", r["doc_id"], r["excerpt"])
            if key in seen:
                continue
            seen.add(key)
            sources.append(
                {
                    "doc_id": r["doc_id"],
                    "source_type": "local",
                    "excerpt": r["excerpt"],
                    "url": None,
                }
            )
        for r in retrieved:
            if r["source_type"] != "external":
                continue
            key = ("external", r["doc_id"], r["excerpt"])
            if key in seen:
                continue
            seen.add(key)
            sources.append(
                {
                    "doc_id": r["doc_id"],
                    "source_type": "external",
                    "excerpt": r["excerpt"],
                    "url": r.get("url"),
                }
            )

        return {
            "status": "answered",
            "answer": answer,
            "sources": sources,
            "retrieved": retrieved,
            "external_source": external_info,
        }
