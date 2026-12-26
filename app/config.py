from functools import lru_cache
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    model_name: str = Field(validation_alias="MODEL_NAME")
    model_provider: str = Field(default="google_genai", validation_alias="MODEL_PROVIDER")
    model_api_key: SecretStr | None = Field(validation_alias="MODEL_API_KEY")
    tavily_api_key: SecretStr | None = Field(validation_alias="TAVILY_API_KEY")
    checkpointer_type: str
    artifacts_dir: str = "artifacts"
    log_level: str = "INFO"
    
    max_analysts: int = Field(default=3, ge=1, le=5)
    max_search_results: int = Field(default=5, ge=1, le=10)
    max_interview_turns: int = Field(default=2, ge=1, le=5)
    max_page_content: int = Field(default=24000, ge=4000, le=50000)
    max_no_progress_turns: int = Field(default=2, ge=1, le=5)

    retrieval_timeout_seconds: float = Field(default=25.0, gt=0, le=120)
    retrieval_max_retries: int = Field(default=1, ge=0, le=3)

    model_temperature: float = Field(default=0.2, ge=0, le=2)
    model_top_p: float = Field(default=0.95, gt=0, le=1)
    model_max_tokens: int = Field(default=8192, ge=256, le=32768)
    model_timeout_seconds: float = Field(default=120.0, gt=0, le=600)

    langsmith_tracing: bool = False
    langsmith_api_key: SecretStr | None = Field(validation_alias="LANGSMITH_API_KEY")
    langsmith_project: str = "deep-research-assistant"

@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()