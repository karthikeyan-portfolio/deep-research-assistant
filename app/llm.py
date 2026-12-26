import os
from functools import lru_cache
from langchain.chat_models import init_chat_model
from app.config import get_settings

@lru_cache(maxsize=1)
def get_llm():
    settings = get_settings()
    api_key = settings.model_api_key.get_secret_value()

    if settings.langsmith_tracing:
        os.environ["LANGSMITH_TRACING"] = "true"
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project
        os.environ["LANGSMITH_API_KEY"] = settings.langsmith_api_key.get_secret_value()

    return init_chat_model(
        model=settings.model_name,
        model_provider=settings.model_provider,
        api_key=api_key,
        temperature=settings.model_temperature,
        top_p=settings.model_top_p,
        max_tokens=settings.model_max_tokens,
        timeout=settings.model_timeout_seconds,
    )

llm = get_llm()