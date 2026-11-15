import uuid
from typing import Any, Literal
from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.responses import FileResponse, PlainTextResponse
from langgraph.checkpoint.memory import MemorySaver
from pydantic import BaseModel, Field
from app.config import get_settings
from app.research_graph import build_research_graph

settings = get_settings()

graph = build_research_graph(checkpointer=MemorySaver())

JOBS: dict[str, dict[str, Any]] = {}

app = FastAPI(title="Research Assistant API")

class StartRequest(BaseModel):
    topic: str = Field(description="Research topic")
    max_analysts: int = Field(default=settings.max_analysts)

class FeedbackRequest(BaseModel):
    approved: bool = Field(default=False, description="True to accept the analysts and start research")
    feedback: str = Field(default="", description="Changes you want when not approving")

class ResearchStatus(BaseModel):
    thread_id: str
    topic: str | None = None
    status: Literal["awaiting_review", "running", "completed", "failed"]
    analysts: list[dict[str, Any]] = []
    artifact_path: str | None = None
    error: str | None = None

def get_config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}

async def _get_values(thread_id: str) -> dict:
    snapshot = await graph.aget_state(get_config(thread_id))
    values = snapshot.values or {}
    if not values:
        raise HTTPException(status_code=404, detail="Research thread not found.")
    return values

async def _build_status(thread_id: str) -> ResearchStatus:
    values = await _get_values(thread_id)
    job = JOBS.get(thread_id, {})

    if job.get("status") == "running":
        status = "running"
    elif job.get("status") == "failed":
        status = "failed"
    elif values.get("final_report"):
        status = "completed"
    else:
        status = "awaiting_review"

    analysts = [
        a.model_dump() if hasattr(a, "model_dump") else a
        for a in values.get("analysts", [])
    ]

    return ResearchStatus(
        thread_id=thread_id,
        topic=values.get("topic"),
        status=status,
        analysts=analysts,
        artifact_path=values.get("artifact_path"),
        error=job.get("error"),
    )


async def _run_to_completion(thread_id: str) -> None:
    JOBS[thread_id] = {"status": "running"}
    try:
        await graph.ainvoke(None, get_config(thread_id))
        JOBS[thread_id] = {"status": "completed"}
    except Exception as exc:  # noqa: BLE001
        JOBS[thread_id] = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}

@app.get("/health")
async def health():
    return {"status": "ok"}

@app.post("/research", response_model=ResearchStatus, status_code=201)
async def start_research(request: StartRequest):
    thread_id = uuid.uuid4().hex

    try:
        await graph.ainvoke(
            {"topic": request.topic, "max_analysts": request.max_analysts},
            get_config(thread_id),
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Failed to create analysts: {exc}")

    return await _build_status(thread_id)


@app.post("/research/{thread_id}/feedback", response_model=ResearchStatus)
async def submit_feedback(
    thread_id: str,
    request: FeedbackRequest,
    background: BackgroundTasks,
):
    current = await _build_status(thread_id)

    if current.status == "running":
        raise HTTPException(status_code=409, detail="Research is already running.")
    if current.status == "completed":
        raise HTTPException(status_code=409, detail="Research is already completed.")

    if current.status == "failed":
        if not request.approved:
            raise HTTPException(
                status_code=409,
                detail="The run failed. Send approved=true to retry it.",
            )
        JOBS[thread_id] = {"status": "running"}
        background.add_task(_run_to_completion, thread_id)
        return await _build_status(thread_id)

    if not request.approved and not request.feedback.strip():
        raise HTTPException(
            status_code=422,
            detail="Provide feedback text, or set approved=true.",
        )

    await graph.aupdate_state(
        get_config(thread_id),
        {
            "approved": request.approved,
            "human_analyst_feedback": request.feedback,
        },
        as_node="human_feedback",
    )

    if request.approved:
        JOBS[thread_id] = {"status": "running"}
        background.add_task(_run_to_completion, thread_id)
        return await _build_status(thread_id)

    try:
        await graph.ainvoke(None, get_config(thread_id))
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Failed to regenerate analysts: {exc}")

    return await _build_status(thread_id)


@app.get("/research/{thread_id}", response_model=ResearchStatus)
async def get_research(thread_id: str):
    return await _build_status(thread_id)


@app.get("/research/{thread_id}/report")
async def get_report(thread_id: str, download: bool = False):
    values = await _get_values(thread_id)
    report = values.get("final_report")

    if not report:
        raise HTTPException(status_code=409, detail="Report is not ready yet.")

    artifact_path = values.get("artifact_path")
    if download and artifact_path:
        return FileResponse(
            artifact_path,
            media_type="text/markdown",
            filename=str(artifact_path).replace("\\", "/").split("/")[-1],
        )

    return PlainTextResponse(report, media_type="text/markdown")