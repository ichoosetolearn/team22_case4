from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    data_dir: str
    index_dir: str

    external_enabled: bool
    external_base_url: str
    external_timeout_sec: float = 5.0

    port: int

    llm_base_url: str
    llm_api_key: str = ""
    llm_model: str
    llm_timeout_sec: float = 30.0

    embedding_model: str = "cointegrated/rubert-tiny2"
    chunk_size: int = 500
    chunk_overlap: int = 50

    score_threshold: float = 0.25
    default_top_k: int = 5
