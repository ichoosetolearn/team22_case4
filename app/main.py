import asyncio
from contextlib import asynccontextmanager

from fastapi import Body, FastAPI

from app.config import Settings
from app.schemas import (
    AskRequest,
    AskResponse,
    HealthResponse,
    IndexRequest,
    IndexResponse,
)
from app.service import RAGService

@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = Settings()
    app.state.settings = settings
    app.state.service = RAGService(settings)
    yield

app = FastAPI(title="RAG KB Service", version="1.0.0", lifespan=lifespan)

@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    svc: RAGService = app.state.service
    return HealthResponse(
        status="ok",
        index_ready=svc.is_ready(),
        documents_indexed=int(svc.meta.get("documents_indexed", 0)),
        external_enabled=bool(svc.settings.external_enabled),
    )

@app.post("/index", response_model=IndexResponse)
async def index(req: IndexRequest | None = Body(default=None)) -> IndexResponse:
    svc: RAGService = app.state.service
    data_dir = req.data_dir if req and req.data_dir else svc.settings.data_dir

    try:
        result = svc.index(data_dir)
        return IndexResponse(**result)
    except FileNotFoundError as e:
        return IndexResponse(
            status="error",
            documents_indexed=0,
            chunks_indexed=0,
            elapsed_sec=0.0,
            errors=[str(e)],
        )
    except Exception as e:
        return IndexResponse(
            status="error",
            documents_indexed=0,
            chunks_indexed=0,
            elapsed_sec=0.0,
            errors=[f"{type(e).__name__}: {e}"],
        )

@app.post("/ask", response_model=AskResponse)
async def ask(req: AskRequest) -> AskResponse:
    svc: RAGService = app.state.service
    try:
        result = await asyncio.wait_for(
            svc.ask(req.question, req.mode, req.top_k, req.retrieval_method),
            timeout=app.state.settings.llm_timeout_sec,
        )
        return AskResponse(**result)
    except asyncio.TimeoutError:
        return AskResponse(
            status="error",
            answer="",
            sources=[],
            retrieved=[],
            external_source={"used": False, "status": "error"},
            error_message="request timed out",
        )
    except Exception as e:
        return AskResponse(
            status="error",
            answer="",
            sources=[],
            retrieved=[],
            external_source={"used": False, "status": "error"},
            error_message=f"{type(e).__name__}: {e}",
        )
