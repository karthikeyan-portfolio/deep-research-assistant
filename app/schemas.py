import operator
from typing import Annotated, Optional
from typing_extensions import TypedDict
from pydantic import BaseModel, Field, HttpUrl
from langgraph.graph import MessagesState

class Analyst(BaseModel):
    name: str = Field(min_length=2)
    affiliation: str
    role: str
    description: str

    @property
    def persona(self) -> str:
        return (
            f"Name: {self.name}\n"
            f"Role: {self.role}\n"
            f"Affiliation: {self.affiliation}\n"
            f"Description: {self.description}"
        )

class Perspectives(BaseModel):
    analysts: list[Analyst] = Field(min_length=1)

class SearchQuery(BaseModel):
    search_query: str = Field(min_length=5, max_length=300)

class InterviewTurn(BaseModel):
    question: str = Field(default="")
    is_complete: bool = False

class SearchResult(BaseModel):
    title: str = ""
    url: HttpUrl
    content: str = ""
    score: float = Field(default=0.0, ge=0.0)

class SourceDocument(BaseModel):
    title: str
    url: HttpUrl
    content: str
    score: float = 0.0

class RetrievalStatus(BaseModel):
    status: str = "success"
    error: Optional[str] = None

class ResearchGraphState(TypedDict):
    topic: str
    max_analysts: int
    analysts: list[Analyst]
    human_analyst_feedback: str
    approved: bool
    sections: Annotated[list[str], operator.add]
    sources: Annotated[list[dict], operator.add]
    content: str
    introduction: str
    conclusion: str
    final_report: str
    artifact_path: str

class InterviewState(MessagesState):
    analyst: Analyst
    topic: str
    max_num_turns: int
    interview_complete: bool
    search_query: str
    context: Annotated[list[dict], operator.add]
    retrieval_status: dict
    interview: str
    sections: list[str]
    sources: list[dict]

class InterviewOutput(TypedDict):
    sections: list[str]
    sources: list[dict]