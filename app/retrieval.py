import hashlib
import logging
import requests
from app.config import get_settings
from app.schemas import SearchResult, SourceDocument, RetrievalStatus

logger = logging.getLogger(__name__)

settings = get_settings()

TAVILY_URL = "https://api.tavily.com/search"

def make_source_id(url: str) -> str:
    digest = hashlib.sha256((url).encode("utf-8")).hexdigest()[:10]
    return f"S-{digest}"

def search_tavily(query: str) -> dict:
    
    if not query or not query.strip():
        raise ValueError("Search query cannot be empty.")

    response = requests.post(
        TAVILY_URL,
        json={
            "api_key": settings.tavily_api_key.get_secret_value(),
            "query": query,
            "max_results": settings.max_search_results,
            "include_raw_content": "text",
        }
    )
    response.raise_for_status()
    return response.json()

def retrieve_documents(query: str) -> tuple[list[SourceDocument], RetrievalStatus]:
    try:
        data = search_tavily(query)
        if not isinstance(data, dict):
            raise ValueError("Unexpected Tavily response format.")
        raw_results = data.get("results", [])
        if not isinstance(raw_results, list):
            raise ValueError("Invalid search results format.")
        documents = []
        seen_urls = set()
        for result in raw_results:
            try:
                validated = SearchResult.model_validate(result)
                url = str(validated.url)
                if url in seen_urls:
                    continue
                seen_urls.add(url)
                content = result.get("raw_content") or validated.content
                if not content.strip():
                    continue
                documents.append(
                    SourceDocument(
                        source_id=make_source_id(url),
                        title=validated.title or url,
                        url=validated.url,
                        content=content[: settings.max_page_content],
                        score=validated.score,
                    )
                )

            except Exception:
                logger.warning("Skipping an invalid search result.")

        documents.sort(
            key=lambda document: document.score,
            reverse=True,
        )

        return documents, RetrievalStatus(status="success", result_count=len(documents),)

    except Exception:
        logger.exception("Research retrieval failed.")

        return [], RetrievalStatus(
            status="failed",
            error="The search provider could not complete retrieval.",
            result_count=0,
        )