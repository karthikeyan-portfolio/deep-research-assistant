from functools import lru_cache
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    model_name: str
    model_provider: str
    model_api_key: SecretStr | None = Field(validation_alias="MODEL_API_KEY")
    tavily_api_key: SecretStr | None = Field(validation_alias="TAVILY_API_KEY")
    checkpointer_type: str
    artifacts_dir: str
    database_url: SecretStr | None = Field(validation_alias="DATABASE_URL")
    max_analysts: int = Field(default=3, ge=1, le=5)
    max_search_results: int = Field(default=5, ge=1, le=10)
    max_interview_turns: int = Field(default=2, ge=1, le=5)
    max_page_content: int = Field(default=24000, ge=4000, le=50000)
    langsmith_tracing: bool = False
    langsmith_api_key: SecretStr | None = Field(validation_alias="LANGSMITH_API_KEY")
    langsmith_project: str = "deep-research-assistant"

@lru_cache
def get_settings() -> Settings:
    return Settings()