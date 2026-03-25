from eval_runner.consensus import ConsensusEngine
from eval_runner.models import CandidateResponse


def test_quality_strategy_prefers_structured_response() -> None:
    engine = ConsensusEngine("quality")
    responses = [
        CandidateResponse(name="short", text="Looks fine.", latency_ms=20, tokens_per_second=80),
        CandidateResponse(
            name="detailed",
            text="1. Reproduce the bug.\n2. Patch the failing branch.\n\n```go\nfmt.Println(\"ok\")\n```",
            latency_ms=40,
            tokens_per_second=30,
        ),
    ]
    result = engine.select_best(responses)
    assert result.selected_response.name == "detailed"


def test_majority_strategy_prefers_repeated_answer() -> None:
    engine = ConsensusEngine("majority")
    responses = [
        CandidateResponse(name="a", text="Run the tests first."),
        CandidateResponse(name="b", text="run the tests first."),
        CandidateResponse(name="c", text="Rewrite the whole module."),
    ]
    result = engine.select_best(responses)
    assert result.selected_response.name == "a"
    assert result.confidence == 2 / 3


def test_similarity_strategy_groups_related_answers() -> None:
    engine = ConsensusEngine("similarity")
    responses = [
        CandidateResponse(name="a", text="Run the tests first and apply a minimal patch."),
        CandidateResponse(name="b", text="Run the tests first, then apply a minimal patch."),
        CandidateResponse(name="c", text="Ship a complete rewrite with extra cleanup."),
    ]
    result = engine.select_best(responses)
    assert result.selected_response.name in {"a", "b"}
