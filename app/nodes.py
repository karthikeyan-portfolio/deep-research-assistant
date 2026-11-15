import re
from datetime import datetime
from pathlib import Path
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

    return {
        "interview_complete": result.is_complete,
        "messages": (
            [AIMessage(content=result.question)]
            if result.question.strip()
            else []
        ),
    }

def generate_search_query(state: InterviewState):

    structured_llm = llm.with_structured_output(SearchQuery)
    result = structured_llm.invoke(
        [
            SystemMessage(content=SEARCH_QUERY_PROMPT)
        ] + state["messages"]
    )

    return {
        "search_query": result.search_query.strip()
    }

def search_web(state: InterviewState):

    documents, status = retrieve_documents(
        state["search_query"]
    )

    return {
        "context": [
            document.model_dump(mode="json")
            for document in documents
        ],
        "retrieval_status": status.model_dump(mode="json"),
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

    context = "\n\n".join(
        [
            (
                f"[{index}] {document['title']}\n"
                f"URL: {document['url']}\n"
                f"Content: {document['content']}"
            )
            for index, document in enumerate(
                documents,
                start=1,
            )
        ]
    )

    system_message = SECTION_PROMPT.format(
        topic=state["topic"],
        focus=state["analyst"].description,
        interview=state["interview"],
        context=context,
    )

    section = llm.invoke(
        [
            SystemMessage(content=system_message)
        ]
    )

    return {
        "sections": [section.content],
        "sources": documents,
    }

def route_after_question(state: InterviewState):

    if state["interview_complete"]:
        return "save_interview"

    return "generate_search_query"

def route_after_answer(state: InterviewState):
    """Check whether the maximum interview turns are reached."""

    expert_responses = len(
        [m for m in state["messages"] if isinstance(m, AIMessage) and m.name == "expert"]
    )

    if expert_responses >= state["max_num_turns"]:
        return "save_interview"

    return "generate_question"

def create_analysts(state: ResearchGraphState):

    max_analysts = state.get("max_analysts", settings.max_analysts)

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
                "sections": [],
                "sources": [],
                "interview_complete": False,
                "search_query": "",
            },
        )
        for analyst in state["analysts"]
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
    topic = state["topic"]
    report = state["final_report"]
    output_dir = settings.artifacts_dir
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime(TIMESTAMP_FORMAT)
    path = directory / f"{_slugify(topic)}_{timestamp}.md"

    path.write_text(report, encoding="utf-8")
    
    print(f"Report saved to: {path}")
    return {"artifact_path": str(path)}