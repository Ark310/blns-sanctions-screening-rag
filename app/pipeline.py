from ingest.parse import (
    normalize_text, parse_search_fields, parse_listing, build_case_text,
)
from models.adjudication import (
    AdjudicationResult, CaseInput, FinalDisposition, MatchQuality, NonMatchConfidence,
    ParsedCase, PrecedentRef, RiskClassification, SimilarityJudgment,
)
from app.prompts import (
    match_quality_prompt, risk_classification_prompt, non_match_confidence_prompt,
    similarity_judge_prompt, disposition_no_precedent_prompt, final_disposition_prompt,
)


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
        # One extra call, deliberately. This path used to report a hardcoded 0.9 for
        # every non-match, so a clear resting on a decisive city conflict and a clear
        # resting on nothing but a partial name were indistinguishable. The model now
        # states its certainty in the non-match itself.
        nm: NonMatchConfidence = llm.chat_json(
            *non_match_confidence_prompt(parsed, mq), NonMatchConfidence
        )
        trace.append(f"gate: not a genuine match -> CLEAR (no risk call) confidence={nm.confidence}")
        return AdjudicationResult(
            id=case.id, disposition="CLEAR", confidence=nm.confidence,
            match_quality=mq, risk=None,
            rationale=("No genuine match to the listed entity — cleared. "
                       + mq.rationale + " " + nm.rationale),
            trace=trace,
        )

    # Genuine match -> risk classification runs UNCONDITIONALLY (independent of precedent).
    risk: RiskClassification = llm.chat_json(
        *risk_classification_prompt(parsed), RiskClassification
    )
    trace.append(f"risk: category={risk.category} level={risk.level}")

    # Weak (Low) genuine match -> risk-informed REVIEW, no RAG.
    if mq.level == "Low":
        fd: FinalDisposition = llm.chat_json(
            *disposition_no_precedent_prompt(parsed, mq, risk), FinalDisposition
        )
        trace.append(f"gate: weak (Low) match -> REVIEW (risk-informed) confidence={fd.confidence}")
        return AdjudicationResult(
            id=case.id, disposition="REVIEW", confidence=fd.confidence,
            match_quality=mq, risk=risk, similarity=None, precedents=[],
            cited_case_ids=[], rationale=fd.rationale, trace=trace,
        )

    # High/Medium -> retrieve + judge precedent.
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
        fd = llm.chat_json(*disposition_no_precedent_prompt(parsed, mq, risk), FinalDisposition)
        trace.append(f"gate: no comparable precedent -> REVIEW (risk-informed) confidence={fd.confidence}")
        return AdjudicationResult(
            id=case.id, disposition="REVIEW", confidence=fd.confidence,
            match_quality=mq, risk=risk, similarity=sj, precedents=precedents,
            cited_case_ids=[], rationale=fd.rationale, trace=trace,
        )

    fd = llm.chat_json(*final_disposition_prompt(parsed, mq, risk, retrieved, sj), FinalDisposition)
    cited = [c for c in fd.cited_case_ids if c in retrieved_ids]
    trace.append(f"final: disposition={fd.disposition} confidence={fd.confidence}")
    return AdjudicationResult(
        id=case.id, disposition=fd.disposition, confidence=fd.confidence,
        match_quality=mq, risk=risk, similarity=sj, precedents=precedents,
        cited_case_ids=cited, rationale=fd.rationale, trace=trace,
    )
