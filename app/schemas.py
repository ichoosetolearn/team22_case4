from typing import Literal, Optional
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = "ok"
    index_ready: bool
    documents_indexed: int
    external_enabled: bool


class IndexRequest(BaseModel):
    data_dir: Optional[str] = None


class IndexResponse(BaseModel):
    status: str
    documents_indexed: int = 0
    chunks_indexed: int = 0
    elapsed_sec: float = 0.0
    errors: list[str] = Field(default_factory=list)


class AskRequest(BaseModel):
    question: str
    mode: Literal["local_only", "local_plus_external"] = "local_only"
    top_k: int = 5
    retrieval_method: Optional[str] = None


class SourceItem(BaseModel):
    doc_id: Optional[str] = None
    source_type: str  # "local" | "external"
    excerpt: str
    url: Optional[str] = None


class RetrievedItem(BaseModel):
    doc_id: Optional[str] = None
    source_type: str
    rank: int
    score: float
    excerpt: str
    url: Optional[str] = None


class ExternalSourceInfo(BaseModel):
    used: bool = False
    status: str = "disabled"  # ok | disabled | unavailable | timeout | error


class AskResponse(BaseModel):
    status: str  # answered | insufficient_evidence | error
    answer: str = ""
    sources: list[SourceItem] = Field(default_factory=list)
    retrieved: list[RetrievedItem] = Field(default_factory=list)
    external_source: ExternalSourceInfo
    error_message: Optional[str] = None
