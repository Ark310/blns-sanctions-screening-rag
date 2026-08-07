"""Guards the scope boundary: comparison_trace is a /adjudicate/fast feature only.

/adjudicate and /adjudicate/batch must keep their exact response shape. If someone
later moves comparison_trace onto AdjudicationResult, or wires app/comparison.py
into the shared 4-call pipeline, these fail.
"""
import inspect

from models.adjudication import AdjudicationResult, CaseInput
from app.pipeline import adjudicate
from app.config import Settings

from tests.test_pipeline_merged import FakeLLM, FakeStore


def _s():
    return Settings(_env_file=None)


def _case():
    return CaseInput(id="X1", search_fields_value="ACME CORP,COSTA RICA",
                     xml_entity_name="Acme S.A.", xml_score=98.0,
                     xml_listing="Name: Acme S.A.   Notes:tax evasion.   Country: Costa Rica   ")


_NON_MATCH = {"level": "Low", "is_match": False, "rationale": "no"}


def test_adjudication_result_has_no_comparison_trace_field():
    assert "comparison_trace" not in AdjudicationResult.model_fields


def test_four_call_pipeline_response_has_no_comparison_trace():
    # Non-match path is two calls now: match quality, then non-match confidence.
    llm = FakeLLM([_NON_MATCH, {"confidence": 0.7, "rationale": "different entities"}])
    res = adjudicate(_case(), llm=llm, store=FakeStore([]), settings=_s())
    assert type(res) is AdjudicationResult
    assert "comparison_trace" not in res.model_dump()


def test_shared_modules_do_not_import_the_fast_only_comparison_module():
    """app/comparison.py must stay out of the 4-call pipeline's code path."""
    import app.pipeline, ingest.parse
    for module in (app.pipeline, ingest.parse):
        source = inspect.getsource(module)
        assert "app.comparison" not in source and "import comparison" not in source, (
            f"{module.__name__} imports the /fast-only comparison module"
        )
