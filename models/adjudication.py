from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Disposition = Literal["FLAG", "REVIEW", "CLEAR"]
Level = Literal["High", "Medium", "Low"]
RiskCategory = Literal[
    "Sanctions/BIS/Terrorism",
    "PEP",
    "Unauthorized Bank",
    "Regulatory/SOE/FATF",
    "Adverse Media",
    "Other",
]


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


class PromptOverrides(BaseModel):
    match_quality: str | None = None
    risk_classification: str | None = None
    similarity_judge: str | None = None
    no_precedent_disposition: str | None = None
    final_disposition: str | None = None


class HybridAdjudicateRequest(BaseModel):
    case: CaseInput
    prompts: PromptOverrides = Field(default_factory=PromptOverrides)


class HybridBatchRequest(BaseModel):
    prompts: PromptOverrides = Field(default_factory=PromptOverrides)
    cases: list[CaseInput]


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
    category: RiskCategory
    level: Level
    rationale: str


class FinalDisposition(BaseModel):
    # The LLM often emits numeric-looking case ids as JSON integers; coerce to str.
    model_config = ConfigDict(coerce_numbers_to_str=True)
    disposition: Disposition
    confidence: float = Field(ge=0.0, le=1.0)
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

    @model_validator(mode="after")
    def _risk_required_when_matched(self):
        if self.match_quality.is_match and self.risk is None:
            raise ValueError("risk must be populated when match_quality.is_match is true")
        return self


class BlockingCheck(BaseModel):
    name: str
    result: Literal["pass", "fail", "unknown"]
    detail: str


class BlockingResult(BaseModel):
    checks: list["BlockingCheck"] = Field(default_factory=list)
    summary: str = ""
