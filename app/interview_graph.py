from langgraph.graph import StateGraph, START, END
from app.schemas import InterviewState, InterviewOutput
from app.nodes import (
    generate_answer,
    generate_question,
    generate_search_query,
    route_after_answer,
    route_after_query,
    route_after_question,
    save_interview,
    search_web,
    write_section,
)

def build_interview_graph():

    builder = StateGraph(InterviewState, output_schema=InterviewOutput)

    builder.add_node("generate_question", generate_question)
    builder.add_node("generate_search_query", generate_search_query)
    builder.add_node("search_web", search_web)
    builder.add_node("generate_answer", generate_answer)
    builder.add_node("save_interview", save_interview)
    builder.add_node("write_section", write_section)

    builder.add_edge(START, "generate_question")
    builder.add_conditional_edges(
        "generate_question",
        route_after_question,
        ["save_interview", "generate_search_query"],
    )
    builder.add_conditional_edges(
        "generate_search_query",
        route_after_query,
        ["save_interview", "search_web"],
    )
    builder.add_edge("search_web", "generate_answer")
    builder.add_conditional_edges(
        "generate_answer",
        route_after_answer,
        ["save_interview", "generate_question"],
    )
    builder.add_edge("save_interview", "write_section")
    builder.add_edge("write_section", END)

    return builder.compile()

interview_graph = build_interview_graph()