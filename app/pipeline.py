from ingest.parse import (
    normalize_text, parse_search_fields, parse_listing, build_case_text,
)
from models.adjudication import (
    AdjudicationResult, CaseInput, FinalDisposition, MatchQuality, ParsedCase,
    PrecedentRef, RiskClassification, SimilarityJudgment,
)
from app.prompts import (
    match_quality_prompt, similarity_judge_prompt, final_disposition_prompt,
)

CLEAR_CONFIDENCE = 0.9
NO_PRECEDENT_CONFIDENCE = 0.5
WEAK_MATCH_CONFIDENCE = 0.4


def parse_case(case: CaseInput) -> ParsedCase:
    search = parse_search_fields(case.search_fields, case.search_fields_value)
    matched = [
        n for n in (
            normalize_text(case.xml_entity_name),
            normalize_text(case.xml_best_name),
            normalize_text(case.xml_full_name),
        ) if n
    ]
    listing = parse_listing(case.xml_listing)
    query_text = build_case_text(search, matched, listing)
    return ParsedCase(
        search=search,
        matched_names=list(dict.fromkeys(matched)),
        listing=listing,
        query_text=query_text,
        xml_entity_score=case.xml_entity_score,
        xml_score=case.xml_score,
    )


def _precedents(retrieved) -> list[PrecedentRef]:
    out = []
    for r in retrieved:
        snippet = r.document[:200]
        out.append(PrecedentRef(
            id=r.id, verdict=r.metadata.get("verdict", "unknown"),
            distance=r.distance, snippet=snippet,
        ))
    return out


def adjudicate(case, *, llm, store, settings) -> AdjudicationResult:
    trace: list[str] = []
    parsed = parse_case(case)

    mq: MatchQuality = llm.chat_json(*match_quality_prompt(parsed), MatchQuality)
    trace.append(f"match_quality: level={mq.level} is_match={mq.is_match}")

    if not mq.is_match:
        trace.append("gate: not a genuine match -> CLEAR (RAG skipped)")
        return AdjudicationResult(
            id=case.id, disposition="CLEAR", confidence=CLEAR_CONFIDENCE,
            match_quality=mq, rationale="No genuine match to the listed entity — cleared. "
            + mq.rationale, trace=trace,
        )

    if mq.level == "Low":
        trace.append("gate: weak (Low) match -> REVIEW")
        return AdjudicationResult(
            id=case.id, disposition="REVIEW", confidence=WEAK_MATCH_CONFIDENCE,
            match_quality=mq,
            rationale="Low-confidence match to the listed entity — routed to human review. "
            + mq.rationale, trace=trace,
        )

    retrieved = store.query(parsed.query_text, settings.top_k)
    retrieved_ids = {r.id for r in retrieved}
    precedents = _precedents(retrieved)
    trace.append(f"rag: retrieved {len(precedents)} candidate precedent(s)")

    sj: SimilarityJudgment = llm.chat_json(
        *similarity_judge_prompt(parsed, retrieved), SimilarityJudgment
    )
    sj.similar_case_ids = [c for c in sj.similar_case_ids if c in retrieved_ids]
    trace.append(f"similarity: are_any_similar={sj.are_any_similar}")

    if not sj.are_any_similar:
        trace.append("gate: genuine match but no comparable precedent -> REVIEW")
        return AdjudicationResult(
            id=case.id, disposition="REVIEW", confidence=NO_PRECEDENT_CONFIDENCE,
            match_quality=mq, similarity=sj, precedents=precedents,
            rationale="Genuine match but no comparable historical precedent — "
            "routed to human review.", trace=trace,
        )

    fd: FinalDisposition = llm.chat_json(
        *final_disposition_prompt(parsed, mq, retrieved, sj), FinalDisposition
    )
    cited = [cid for cid in fd.cited_case_ids if cid in retrieved_ids]
    trace.append(f"final: disposition={fd.disposition} confidence={fd.confidence}")
    return AdjudicationResult(
        id=case.id, disposition=fd.disposition, confidence=fd.confidence,
        match_quality=mq, similarity=sj, precedents=precedents,
        risk=RiskClassification(category=fd.risk_category, level=fd.risk_level),
        cited_case_ids=cited, rationale=fd.rationale, trace=trace,
    )
