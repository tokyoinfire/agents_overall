from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints

Query = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)]


class SearchInput(BaseModel):
    query: Query


class ReadInput(BaseModel):
    filename: str = Field(pattern=r"^[\w -]+\.md$", max_length=120)


class Source(BaseModel):
    reference: str
    text: str


class Result(BaseModel):
    sources: list[Source] = Field(default_factory=list, max_length=3)
    error: str | None = None


class Decision(BaseModel):
    plan: Query
    done_criteria: Query
    min_sources: int = Field(ge=1)
    action: Literal["search_notes", "read_note", "search_wikipedia", "finish"]
    argument: str


class Review(BaseModel):
    satisfied: bool
    reason: Query


class ToolSummary(BaseModel):
    references: list[str]
    error: str | None = None


class AgentState(BaseModel):
    goal: Query
    messages: list[dict[str, str]] = Field(default_factory=list)
    current_step: int = 0
    max_steps: int = Field(default=5, ge=1, le=10)
    decision: Decision | None = None
    done_criteria: str = ""
    observations: list[str] = Field(default_factory=list)
    min_sources: int = 1
    pending_result: Result | None = None
    tool_results: list[ToolSummary] = Field(default_factory=list)
    notes: list[Source] = Field(default_factory=list)
    stop_reason: str = ""
    status: Literal["complete", "partial", "empty"] = "empty"
    final_answer: str | None = None
