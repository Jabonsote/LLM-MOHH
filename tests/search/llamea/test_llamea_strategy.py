from mohh.search.llamea.diversity import least_used_family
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
            family_targeting=True,
        )
        contexts.setdefault(context.strategy, context)

    create = contexts["create"]
    refine = contexts["refine"]

    assert create.prompt_source_candidate_id is None
    assert create.prompt_source_fingerprint is None
    assert create.targeting_family == "order"
    assert create.compared_incumbent_id.startswith("llamea:proposal:")
    assert create.compared_incumbent_fingerprint == f"sha:source-{create.iteration}"
    assert refine.prompt_source_candidate_id == refine.compared_incumbent_id
    assert refine.prompt_source_fingerprint == f"sha:source-{refine.iteration}"
    assert refine.compared_incumbent_fingerprint == f"sha:source-{refine.iteration}"


def test_create_is_not_family_targeted_by_default():
    context = build_proposal_context(
        seed=17,
        iteration=0,
        incumbent_id="incumbent",
        incumbent="source",
        fingerprint=lambda _: "sha:source",
        family_history=("cycle", "order"),
    )
    assert context.strategy == "create"
    assert context.targeting_family is None


def test_family_history_does_not_steer_strategy_when_targeting_is_disabled():
    context = build_proposal_context(
        seed=31,
        iteration=1,
        incumbent_id="incumbent",
        incumbent="source",
        fingerprint=lambda _: "sha:source",
        family_history=("cycle", "cycle"),
    )
    assert context.strategy == choose_proposal_strategy(31, 1)
    assert context.targeting_family is None


def test_unknown_families_do_not_create_an_unreachable_exploratory_target():
    history = ("cycle", "order", "position", "adjacency") + ("unknown",) * 100
    assert least_used_family(history) in {"cycle", "order", "position", "adjacency"}


def test_underexplored_family_selection_rotates_when_classification_is_unknown():
    history = ("unknown",) * 20
    choices = tuple(least_used_family(history[:index]) for index in range(4))
    assert set(choices) == {"cycle", "order", "position", "adjacency"}


def test_refine_does_not_receive_exploration_family_target():
    contexts = tuple(
        build_proposal_context(
            seed=31,
            iteration=iteration,
            incumbent_id="incumbent",
            incumbent="source",
            fingerprint=lambda _: "sha:source",
            family_history=("cycle", "order", "position", "adjacency"),
        )
        for iteration in range(10)
    )
    assert all(
        context.targeting_family is None
        for context in contexts
        if context.strategy != "create"
    )
