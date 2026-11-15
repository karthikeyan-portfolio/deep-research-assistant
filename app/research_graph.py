from langgraph.graph import StateGraph, START, END
from app.schemas import ResearchGraphState
from app.interview_graph import interview_graph
from app.nodes import (
    create_analysts,
    human_feedback,
    route_after_review,
    write_report,
    write_introduction,
    write_conclusion,
    finalize_report,
    save_report
)

def build_research_graph(checkpointer=None):
    
    builder = StateGraph(ResearchGraphState)

    builder.add_node("create_analysts", create_analysts)
    builder.add_node("human_feedback", human_feedback)
    builder.add_node("conduct_interview", interview_graph)
    builder.add_node("write_report", write_report)
    builder.add_node("write_introduction", write_introduction)
    builder.add_node("write_conclusion", write_conclusion)
    builder.add_node("finalize_report", finalize_report)
    builder.add_node("save_report", save_report)

    builder.add_edge(START, "create_analysts")
    builder.add_edge("create_analysts", "human_feedback")
    builder.add_conditional_edges(
        "human_feedback",
        route_after_review,
        [
            "create_analysts",
            "conduct_interview"
        ],
    )
    builder.add_edge("conduct_interview", "write_report")
    builder.add_edge("conduct_interview", "write_introduction")
    builder.add_edge("conduct_interview", "write_conclusion")
    builder.add_edge(
        [
            "write_report",
            "write_introduction",
            "write_conclusion",
        ],
        "finalize_report",
    )
    builder.add_edge("finalize_report", "save_report")
    builder.add_edge("save_report", END)

    return builder.compile(
        checkpointer=checkpointer,
        interrupt_before=["human_feedback"],
    )

graph = build_research_graph()