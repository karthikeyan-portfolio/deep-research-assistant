import asyncio
import logging
import uuid
from pathlib import Path
from typing import Any, Literal
from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.responses import FileResponse, PlainTextResponse
from langgraph.checkpoint.memory import MemorySaver
from pydantic import BaseModel, Field
from app.config import get_settings
from app.research_graph import build_research_graph
from app.logging_config import configure_logging

settings = get_settings()
configure_logging()
logger = logging.getLogger(__name__)

graph = build_research_graph(checkpointer=MemorySaver())

JOBS: dict[str, dict[str, Any]] = {}
THREAD_LOCKS: dict[str, asyncio.Lock] = {}

app = FastAPI(
    title="Research Assistant API",
    description="Multi-analyst research orchestration with LangGraph and Tavily.",
)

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

def get_config(thread_id: str):
    return {"configurable": {"thread_id": thread_id}}

def _thread_lock(thread_id: str):
    return THREAD_LOCKS.setdefault(thread_id, asyncio.Lock())

async def _get_values(thread_id: str) -> dict:
    try:
        snapshot = await graph.aget_state(get_config(thread_id))
    except Exception as exc:
        logger.exception("Unable to read graph state for thread %s", thread_id)
        raise HTTPException(status_code=404, detail="Research thread not found.") from exc
    values = snapshot.values or {}
    if not values:
        raise HTTPException(status_code=404, detail="Research thread not found.")
    return values

async def _build_status(thread_id: str) -> ResearchStatus:
    values = await _get_values(thread_id)
    job = JOBS.get(thread_id, {})

    if job.get("status") in {"running", "failed"}:
        status = job["status"]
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
        snapshot = await graph.aget_state(get_config(thread_id))
        if (snapshot.values or {}).get("final_report"):
            JOBS[thread_id] = {"status": "completed"}
        else:
            JOBS[thread_id] = {"status": "awaiting_review"}
    except Exception as exc:
        logger.exception("Research execution failed for thread %s", thread_id)
        JOBS[thread_id] = {
            "status": "failed",
            "error": f"Execution failed ({type(exc).__name__}). Check server logs.",
        }

@app.get("/health")
async def health():
    return {"status": "ok"}

@app.post("/research", response_model=ResearchStatus, status_code=201)
async def start_research(request: StartRequest):
    thread_id = uuid.uuid4().hex
    topic = request.topic.strip()

    try:
        await graph.ainvoke(
            {"topic": topic, "max_analysts": request.max_analysts},
            get_config(thread_id),
        )

    except Exception as exc:  # noqa: BLE001
        logger.exception("Failed to generate analysts for thread %s", thread_id)
        JOBS[thread_id] = {
            "status": "failed",
            "error": f"Analyst generation failed ({type(exc).__name__}). Check server logs.",
        }
        raise HTTPException(
            status_code=502,
            detail="Unable to generate the analyst team. Check server logs.",
        ) from exc

    return await _build_status(thread_id)

@app.post("/research/{thread_id}/feedback", response_model=ResearchStatus)
async def submit_feedback(
    thread_id: str,
    request: FeedbackRequest,
    background: BackgroundTasks,
):
    async with _thread_lock(thread_id):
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
            return current.model_copy(update={"status": "running", "error": None})

        feedback = request.feedback.strip()
        if not request.approved and not feedback:
            raise HTTPException(
                status_code=422,
                detail="Provide feedback text, or set approved=true.",
            )

        try:
            await graph.aupdate_state(
                get_config(thread_id),
                {
                    "approved": request.approved,
                    "human_analyst_feedback": feedback,
                },
                as_node="human_feedback",
            )
        except Exception as exc:
            logger.exception("Unable to apply human feedback for thread %s", thread_id)
            raise HTTPException(
                status_code=409,
                detail="Unable to update this research checkpoint.",
            ) from exc

        if request.approved:
            JOBS[thread_id] = {"status": "running"}
            background.add_task(_run_to_completion, thread_id)
            return current.model_copy(update={"status": "running", "error": None})

        try:
            await graph.ainvoke(None, get_config(thread_id))
            JOBS[thread_id] = {"status": "awaiting_review"}
        except Exception as exc:
            logger.exception("Analyst regeneration failed for thread %s", thread_id)
            JOBS[thread_id] = {
                "status": "failed",
                "error": f"Analyst regeneration failed ({type(exc).__name__}). Check server logs.",
            }
            raise HTTPException(
                status_code=502,
                detail="Unable to regenerate the analyst team. Check server logs.",
            ) from exc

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

    if download:
        artifact_path = values.get("artifact_path")
        if not artifact_path:
            raise HTTPException(status_code=404, detail="Report artifact was not saved.")

        root = Path(settings.artifacts_dir).resolve()
        candidate = Path(artifact_path).resolve()
        if root not in candidate.parents:
            logger.error("Blocked report path outside artifact directory: %s", candidate)
            raise HTTPException(status_code=403, detail="Invalid report artifact path.")
        if not candidate.is_file():
            raise HTTPException(status_code=404, detail="Report artifact was not found.")

        return FileResponse(
            candidate,
            media_type="text/markdown",
            filename=candidate.name,
        )

    return PlainTextResponse(report, media_type="text/markdown")