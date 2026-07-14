from typing import Literal

from pydantic import BaseModel, Field


class VerdictLabel(BaseModel):
    label: Literal["likely_match", "likely_not_match", "pep", "unclear"]
    tags: list[str] = Field(default_factory=list)


class CaseRecord(BaseModel):
    id: str
    document: str
    metadata: dict


class RetrievedCase(BaseModel):
    id: str
    document: str
    metadata: dict
    distance: float


class UpsertSummary(BaseModel):
    upserted: int
    skipped: int = 0
