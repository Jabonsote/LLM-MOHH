from mohh.search.llamea.strategy import (
    build_proposal_context,
    choose_proposal_strategy,
)


def test_strategy_selection_is_seeded_and_balanced():
    first = tuple(choose_proposal_strategy(31, iteration) for iteration in range(512))
    repeated = tuple(
        choose_proposal_strategy(31, iteration) for iteration in range(512)
    )

    assert first == repeated
    assert set(first) == {"create", "refine"}
    assert 220 < first.count("create") < 292


def test_create_and_refine_context_keep_prompt_and_comparison_identity_separate():
    contexts = {}
    for iteration in range(512):
        context = build_proposal_context(
            seed=17,
            iteration=iteration,
            incumbent_id=f"llamea:proposal:{iteration}",
            incumbent=f"source-{iteration}",
            fingerprint=lambda value: f"sha:{value}",
        )
        contexts.setdefault(context.strategy, context)

    create = contexts["create"]
    refine = contexts["refine"]

    assert create.prompt_source_candidate_id is None
    assert create.prompt_source_fingerprint is None
    assert create.compared_incumbent_id.startswith("llamea:proposal:")
    assert create.compared_incumbent_fingerprint == f"sha:source-{create.iteration}"
    assert refine.prompt_source_candidate_id == refine.compared_incumbent_id
    assert refine.prompt_source_fingerprint == f"sha:source-{refine.iteration}"
    assert refine.compared_incumbent_fingerprint == f"sha:source-{refine.iteration}"
