"""Compare LLM-MOHH final results with the extracted reference procedure."""

import numpy as np
import pytest


def assert_morales_frame(result, observations, reference):
    normalize = reference["normalize_values"]
    non_dominated = reference["non_dominated_sorting_vectorized"]
    hypervolume = reference["compute_hypervolume"]
    peel_small_fronts = reference["comprobate"]

    for instance_id in result.instance_bounds:
        points = _consolidated_points(observations, instance_id)
        reference_front = np.asarray(non_dominated(points)[0], dtype=np.float64)
        reference_front = np.asarray(
            peel_small_fronts(reference_front, points), dtype=np.float64
        )
        low, high = reference_front.min(axis=0), reference_front.max(axis=0)
        _assert_same_points(result.consolidated_fronts[instance_id], reference_front)
        np.testing.assert_allclose(result.instance_bounds[instance_id], (low, high))
        _assert_same_points(
            result.normalized_consolidated_fronts[instance_id],
            normalize(reference_front, low, high),
        )
        reference_point = _expand_reference_point(reference, low.size)
        _assert_scores(
            result,
            observations,
            instance_id,
            low,
            high,
            normalize,
            hypervolume,
            reference_point,
        )
        _assert_medians(
            result,
            observations,
            instance_id,
            low,
            high,
            normalize,
            hypervolume,
            reference_point,
        )


def _consolidated_points(observations, instance_id):
    return {
        tuple(float(value) for value in row)
        for item in observations
        if item.instance_id == instance_id
        for row in item.front
    }


def _assert_scores(result, observations, instance_id, low, high, normalize, hv, ref):
    expected_keys = {_score_key(item) for item in observations}
    scores = {_score_key(item): item for item in result.scores}
    assert len(scores) == len(result.scores)
    assert set(scores) == expected_keys
    for observation in observations:
        if observation.instance_id == instance_id:
            expected = hv(ref, normalize(observation.front, low, high))
            assert scores[_score_key(observation)].hypervolume == pytest.approx(
                expected
            )


def _assert_medians(result, observations, instance_id, low, high, normalize, hv, ref):
    groups = {}
    for item in observations:
        if item.instance_id != instance_id:
            continue
        key = (
            item.candidate_id,
            item.evaluator_moea_id,
            item.evaluation_configuration_id,
        )
        groups.setdefault(key, []).append(item)
    medians = {
        _median_key(item): item
        for item in result.median_fronts
        if item.instance_id == instance_id
    }
    assert len(medians) == sum(
        item.instance_id == instance_id for item in result.median_fronts
    )
    assert set(medians) == {key + (instance_id,) for key in groups}

    for key, runs in groups.items():
        # Morales appends Experiment 001..N and applies argsort to that list.
        assert [item.repetition for item in runs] == list(range(len(runs)))
        scores = [hv(ref, normalize(item.front, low, high)) for item in runs]
        median_index = int(np.argsort(scores)[len(scores) // 2])
        expected = runs[median_index]
        median = medians[key + (instance_id,)]
        assert median.repetition == expected.repetition
        assert median.hypervolume == pytest.approx(scores[median_index])
        np.testing.assert_allclose(median.raw_front, expected.front)
        np.testing.assert_allclose(
            median.normalized_front, normalize(expected.front, low, high)
        )


def _score_key(item):
    return (
        item.candidate_id,
        item.evaluator_moea_id,
        item.evaluation_configuration_id,
        item.instance_id,
        item.repetition,
    )


def _median_key(item):
    return (
        item.candidate_id,
        item.evaluator_moea_id,
        item.evaluation_configuration_id,
        item.instance_id,
    )


def _expand_reference_point(reference, objective_count):
    original = reference["reference_point"]
    if original.size == objective_count:
        return original
    if not np.all(original == original[0]):
        raise AssertionError("cannot generalize a non-uniform reference point")
    return np.full(objective_count, original[0])


def _assert_same_points(actual, expected):
    left = sorted(tuple(row) for row in actual.tolist())
    right = sorted(tuple(row) for row in expected.tolist())
    np.testing.assert_array_equal(left, right)
