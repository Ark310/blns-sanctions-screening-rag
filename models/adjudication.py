from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Disposition = Literal["FLAG", "REVIEW", "CLEAR"]
Level = Literal["High", "Medium", "Low"]


class CaseInput(BaseModel):
    id: str | None = None
    search_fields: str | None = None
    search_fields_value: str | None = None
    xml_entity_name: str | None = None
    xml_best_name: str | None = None
    xml_full_name: str | None = None
    xml_entity_score: float | None = None
    xml_score: float | None = None
    xml_listing: str | None = None


class ParsedCase(BaseModel):
    search: dict
    matched_names: list[str]
    listing: dict
    query_text: str
    xml_entity_score: float | None = None
    xml_score: float | None = None


class MatchQuality(BaseModel):
    level: Level
    is_match: bool
    agreeing_fields: list[str] = Field(default_factory=list)
    differing_fields: list[str] = Field(default_factory=list)
    rationale: str


class SimilarityJudgment(BaseModel):
    # The LLM often emits numeric-looking case ids as JSON integers; coerce to str.
    model_config = ConfigDict(coerce_numbers_to_str=True)
    similar_case_ids: list[str] = Field(default_factory=list)
    are_any_similar: bool
    rationale: str


class RiskClassification(BaseModel):
    category: str
    level: Level


class FinalDisposition(BaseModel):
    # The LLM often emits numeric-looking case ids as JSON integers; coerce to str.
    model_config = ConfigDict(coerce_numbers_to_str=True)
    disposition: Disposition
    confidence: float = Field(ge=0.0, le=1.0)
    risk_category: str
    risk_level: Level
    cited_case_ids: list[str] = Field(default_factory=list)
    rationale: str


class PrecedentRef(BaseModel):
    id: str
    verdict: str
    distance: float
    snippet: str


class AdjudicationResult(BaseModel):
    id: str | None = None
    disposition: Disposition
    confidence: float
    match_quality: MatchQuality
    risk: RiskClassification | None = None
    similarity: SimilarityJudgment | None = None
    precedents: list[PrecedentRef] = Field(default_factory=list)
    cited_case_ids: list[str] = Field(default_factory=list)
    rationale: str
    trace: list[str] = Field(default_factory=list)
