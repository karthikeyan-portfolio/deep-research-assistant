import re
import logging
from datetime import datetime
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    get_buffer_string,
)
from langchain_core.runnables import RunnableConfig
from langgraph.types import Send
from app.config import get_settings
from app.llm import llm
from app.retrieval import retrieve_documents
from app.schemas import (
    InterviewState,
    InterviewTurn,
    SearchQuery,
    InterviewOutput,
    ResearchGraphState,
    Perspectives,
)
from app.prompts import (
    QUESTION_PROMPT,
    SEARCH_QUERY_PROMPT,
    ANSWER_PROMPT,
    SECTION_PROMPT,
    ANALYST_PROMPT,
    REPORT_PROMPT,
    INTRO_CONCLUSION_PROMPT,
)

TIMESTAMP_FORMAT = "%Y-%m-%d_%H-%M-%S"
MAX_TOPIC_LENGTH = 80

logger = logging.getLogger(__name__)
settings = get_settings()

def generate_question(state: InterviewState):

    structured_llm = llm.with_structured_output(InterviewTurn)
    result = structured_llm.invoke(
        [
            SystemMessage(
                content=QUESTION_PROMPT.format(
                    persona=state["analyst"].persona,
                    topic=state["topic"],
                )
            )
        ] + state["messages"]
    )

    question = result.question.strip()
    complete = result.is_complete or not question
    updates: dict[str, Any] = {"interview_complete": complete}
    if question and not complete:
        updates["messages"] = [AIMessage(content=question, name="analyst")]
    return updates

def generate_search_query(state: InterviewState):

    structured_llm = llm.with_structured_output(SearchQuery)
    result = structured_llm.invoke(
        [
            SystemMessage(content=SEARCH_QUERY_PROMPT)
        ] + state["messages"]
    )

    query = " ".join(result.search_query.split()).strip()
    previous_queries = {item.casefold() for item in state.get("query_history", [])}

    if not query or query.casefold() in previous_queries:
        logger.info("Stopping analyst interview because the generated query repeated.")
        return {
            "search_query": "",
            "interview_complete": True,
        }

    return {
        "search_query": query,
        "query_history": [query],
    }

def route_after_query(state: InterviewState) -> str:
    if state.get("interview_complete") or not state.get("search_query", "").strip():
        return "save_interview"
    return "search_web"

def search_web(state: InterviewState):

    documents, status = retrieve_documents(
        state["search_query"]
    )

    existing_ids = {
        item.get("source_id")
        for item in state.get("context", [])
        if item.get("source_id")
    }
    new_documents = [
        document.model_dump(mode="json")
        for document in documents
        if document.source_id not in existing_ids
    ]

    no_progress_count = (
        state.get("no_progress_count", 0) + 1 if not new_documents else 0
    )

    status_data = status.model_dump(mode="json")
    status_data["new_source_count"] = len(new_documents)

    return {
        "context": new_documents,
        "retrieval_status": status_data,
        "no_progress_count": no_progress_count,
    }

def generate_answer(state: InterviewState):

    documents = state["context"]
    retrieval_status = state["retrieval_status"]

    if documents:
        context = "\n\n".join(
            [
                (
                    f"[{index}] {document['title']}\n"
                    f"URL: {document['url']}\n"
                    f"Relevance: {document['score']}\n"
                    f"Content: {document['content']}"
                )
                for index, document in enumerate(
                    documents,
                    start=1,
                )
            ]
        )
    else:
        context = "No usable research documents were retrieved."

    if retrieval_status["status"] == "failed":
        context += (
            "\n\nRetrieval status: FAILED. "
            "Do not interpret this as evidence that "
            "no information exists."
        )
    elif retrieval_status.get("status") == "empty":
        context += "\n\nLatest retrieval returned no usable documents."

    system_message = ANSWER_PROMPT.format(
        persona=state["analyst"].persona,
        topic=state["topic"],
        context=context,
    )

    answer = llm.invoke(
        [
            SystemMessage(content=system_message)
        ] + state["messages"]
    )

    expert_message = AIMessage(
        content=answer.content,
        name="expert",
    )

    return {
        "messages": [expert_message]
    }

def save_interview(state: InterviewState):

    return {
        "interview": get_buffer_string(state["messages"])
    }


def write_section(state: InterviewState):

    documents = state["context"]

    if documents:
        context = "\n\n".join(
            (
                f"[{document['source_id']}] {document['title']}\n"
                f"URL: {document['url']}\n"
                f"Content: {document['content']}"
            )
            for document in documents
        )
    else:
        context = "No usable sources were retrieved for this analyst."

    system_message = SECTION_PROMPT.format(
        topic=state["topic"],
        focus=state["analyst"].description,
        interview=state["interview"],
        context=context,
    )

    section = llm.invoke([SystemMessage(content=system_message)])

    unique_sources = {
        item["source_id"]: item
        for item in documents
        if item.get("source_id")
    }
    return {
        "sections": [section.content],
        "sources": list(unique_sources.values()),
    }

def route_after_question(state: InterviewState):

    if state["interview_complete"]:
        return "save_interview"

    return "generate_search_query"

def route_after_answer(state: InterviewState):
    expert_responses = sum(
        1
        for message in state["messages"]
        if isinstance(message, AIMessage) and message.name == "expert"
    )

    if (
        expert_responses >= state["max_num_turns"]
        or state.get("no_progress_count", 0) >= settings.max_no_progress_turns
    ):
        return "save_interview"

    return "generate_question"

def create_analysts(state: ResearchGraphState):

    max_analysts = state.get("max_analysts", settings.max_analysts)

    if not 1 <= max_analysts <= 5:
        raise ValueError("max_analysts must be between 1 and 5.")

    structured_llm = llm.with_structured_output(Perspectives)

    result = structured_llm.invoke(
        [
            SystemMessage(
                content=ANALYST_PROMPT.format(
                    topic=state["topic"],
                    feedback=state.get(
                        "human_analyst_feedback",
                        "",
                    ),
                    max_analysts=max_analysts,
                )
            ),
            HumanMessage(
                content="Create the research analyst team."
            ),
        ]
    )

    analysts = result.analysts

    if len(analysts) != max_analysts:
        raise ValueError(
            f"Expected {max_analysts} analysts, "
            f"received {len(analysts)}."
        )

    names = [
        analyst.name.strip().casefold()
        for analyst in analysts
    ]

    if len(names) != len(set(names)):
        raise ValueError("Analyst names must be unique.")

    roles = [
        analyst.role.strip().casefold()
        for analyst in analysts
    ]

    if len(roles) != len(set(roles)):
        raise ValueError("Analyst roles must be unique.")

    return {
        "analysts": analysts,
        "approved": False,
    }


def human_feedback(state: ResearchGraphState):
    """Pause for human review of the analyst team."""

    return {}


def initiate_all_interviews(state: ResearchGraphState):
    
    analysts = state.get("analysts", [])
    if not analysts:
        raise ValueError("Cannot start research without at least one analyst.")
    topic = state["topic"]

    return [
        Send(
            "conduct_interview",
            {
                "analyst": analyst,
                "topic": topic,
                "max_num_turns": settings.max_interview_turns,
                "messages": [
                    HumanMessage(
                        content=(
                            f"I am researching {topic}. "
                            "Please help me understand this topic."
                        )
                    )
                ],
                "context": [],
                "query_history": [],
                "no_progress_count": 0,
                "retrieval_status": {"status": "empty"},
                "sections": [],
                "sources": [],
                "interview_complete": False,
                "search_query": "",
            },
        )
        for analyst in analysts
    ]


def write_report(state: ResearchGraphState):
    
    sections = "\n\n".join(state["sections"])

    prompt = REPORT_PROMPT.format(
        topic=state["topic"],
        sections=sections,
    )

    report = llm.invoke(
        [
            SystemMessage(content=prompt)
        ]
    )

    return {
        "content": report.content
    }


def write_introduction(state: ResearchGraphState):
    
    sections = "\n\n".join(state["sections"])

    prompt = INTRO_CONCLUSION_PROMPT.format(
        topic=state["topic"],
        sections=sections,
        section_type="introduction",
    )

    introduction = llm.invoke(
        [
            SystemMessage(content=prompt)
        ]
    )

    return {
        "introduction": introduction.content
    }


def write_conclusion(state: ResearchGraphState):
    
    sections = "\n\n".join(state["sections"])

    prompt = INTRO_CONCLUSION_PROMPT.format(
        topic=state["topic"],
        sections=sections,
        section_type="conclusion",
    )

    conclusion = llm.invoke(
        [
            SystemMessage(content=prompt)
        ]
    )

    return {
        "conclusion": conclusion.content
    }


def finalize_report(state: ResearchGraphState):
    
    content = state["content"].strip()

    if content.startswith("## Insights"):
        content = content[len("## Insights"):].strip()

    unique_sources = {}

    for source in state["sources"]:
        url = str(source["url"])

        if url not in unique_sources:
            unique_sources[url] = source

    source_section = "\n".join(
        [
            f"[{index}] {source['title']} - {source['url']}"
            for index, source in enumerate(
                unique_sources.values(),
                start=1,
            )
        ]
    )

    if "\n## Sources" in content:
        content = content.split(
            "\n## Sources",
            1,
        )[0].strip()

    final_report = (
        f"{state['introduction'].strip()}\n\n"
        f"---\n\n"
        f"{content}\n\n"
        f"---\n\n"
        f"{state['conclusion'].strip()}\n\n"
        f"## Sources\n\n"
        f"{source_section}"
    )

    return {
        "final_report": final_report
    }

def route_after_review(state: ResearchGraphState):
    
    if state.get("approved", False):
        return initiate_all_interviews(state)

    if state.get("human_analyst_feedback", "").strip():
        return "create_analysts"

def _slugify(text: str, max_length: int = MAX_TOPIC_LENGTH) -> str:
    """Turn a topic into a safe file name part."""
    text = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", text)  # characters Windows forbids
    text = re.sub(r"\s+", "_", text.strip())
    text = re.sub(r"[^\w\-]", "", text)  # keep letters, digits, _ and -
    text = text[:max_length].strip("._-")
    return text or "report"


def save_report(state: ResearchGraphState):
    output_dir = Path(settings.artifacts_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    unique_suffix = uuid.uuid4().hex[:8]
    filename = f"{_slugify(state['topic'])}_{timestamp}_{unique_suffix}.md"
    destination = output_dir / filename
    temporary = destination.with_suffix(".md.tmp")

    temporary.write_text(state["final_report"], encoding="utf-8")
    temporary.replace(destination)

    logger.info("Research report saved: %s", destination)
    return {"artifact_path": str(destination)}