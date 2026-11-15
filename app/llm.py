from langchain.chat_models import init_chat_model
from app.config import get_settings

settings = get_settings()

llm = init_chat_model(
    model=settings.model_name,
    model_provider=settings.model_provider,  # must be "nvidia"
    api_key=settings.model_api_key.get_secret_value(),
    temperature=1,
    top_p=0.95,
    max_tokens=16384,
    timeout=300,
)