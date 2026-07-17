from app.pipeline import parse_case, _precedents, CLEAR_CONFIDENCE
from app.blocking import run_blocking_checks
from app.prompt_config import load_hybrid_prompt_config
from app.prompts_hybrid import (
    match_quality_h, risk_classification_h, similarity_judge_h,
    no_precedent_disposition_h, final_disposition_h,
)
from models.adjudication import (
    AdjudicationResult, FinalDisposition, MatchQuality, RiskClassification, SimilarityJudgment,
)


def adjudicate_hybrid(case, overrides, *, llm, store, settings) -> AdjudicationResult:
    trace: list[str] = []
    parsed = parse_case(case)
    cfg = load_hybrid_prompt_config(getattr(settings, "hybrid_prompts_file", None))

    def instr(step: str):
        # precedence: request override > config-file default > code default (None)
        return getattr(overrides, step) or cfg.get(step)

    blocking = run_blocking_checks(parsed)
    trace.append(f"blocking: {blocking.summary}")

    mq: MatchQuality = llm.chat_json(*match_quality_h(parsed, blocking, instr("match_quality")), MatchQuality)
    trace.append(f"match_quality: level={mq.level} is_match={mq.is_match}")

    if not mq.is_match:
        trace.append("gate: not a genuine match -> CLEAR")
        return AdjudicationResult(id=case.id, disposition="CLEAR", confidence=CLEAR_CONFIDENCE,
                                  match_quality=mq, risk=None,
                                  rationale="No genuine match to the listed entity — cleared. " + mq.rationale,
                                  trace=trace)

    risk: RiskClassification = llm.chat_json(
        *risk_classification_h(parsed, blocking, instr("risk_classification")), RiskClassification)
    trace.append(f"risk: category={risk.category} level={risk.level}")

    if mq.level == "Low":
        fd: FinalDisposition = llm.chat_json(
            *no_precedent_disposition_h(parsed, mq, risk, blocking, instr("no_precedent_disposition")),
            FinalDisposition)
        trace.append(f"gate: weak (Low) match -> REVIEW confidence={fd.confidence}")
        return AdjudicationResult(id=case.id, disposition="REVIEW", confidence=fd.confidence,
                                  match_quality=mq, risk=risk, precedents=[], cited_case_ids=[],
                                  rationale=fd.rationale, trace=trace)

    retrieved = store.query(parsed.query_text, settings.top_k)
    retrieved_ids = {r.id for r in retrieved}
    precedents = _precedents(retrieved)
    trace.append(f"rag: retrieved {len(precedents)} candidate precedent(s)")

    sj: SimilarityJudgment = llm.chat_json(
        *similarity_judge_h(parsed, retrieved, instr("similarity_judge")), SimilarityJudgment)
    sj.similar_case_ids = [c for c in sj.similar_case_ids if c in retrieved_ids]
    trace.append(f"similarity: are_any_similar={sj.are_any_similar}")

    if not sj.are_any_similar:
        fd = llm.chat_json(
            *no_precedent_disposition_h(parsed, mq, risk, blocking, instr("no_precedent_disposition")),
            FinalDisposition)
        trace.append(f"gate: no comparable precedent -> REVIEW confidence={fd.confidence}")
        return AdjudicationResult(id=case.id, disposition="REVIEW", confidence=fd.confidence,
                                  match_quality=mq, risk=risk, similarity=sj, precedents=precedents,
                                  cited_case_ids=[], rationale=fd.rationale, trace=trace)

    fd = llm.chat_json(
        *final_disposition_h(parsed, mq, risk, retrieved, sj, instr("final_disposition")), FinalDisposition)
    cited = [c for c in fd.cited_case_ids if c in retrieved_ids]
    trace.append(f"final: disposition={fd.disposition} confidence={fd.confidence}")
    return AdjudicationResult(id=case.id, disposition=fd.disposition, confidence=fd.confidence,
                              match_quality=mq, risk=risk, similarity=sj, precedents=precedents,
                              cited_case_ids=cited, rationale=fd.rationale, trace=trace)
