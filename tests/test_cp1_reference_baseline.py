"""Tests for the seeded CP1 reference harness and independent oracle."""

import pytest

from cp1_reference.reproducible_baseline import run_baseline


@pytest.fixture(scope="module")
def baseline():
    return run_baseline()


def test_matrix_covers_declared_conditions(baseline):
    assert baseline["metadata"]["planned_conditions"] == 96
    assert len(baseline["condition_results"]) == 96
    assert baseline["summary_metrics"]["condition_coverage_pct"]["value"] == 100.0
    assert len(baseline["failure_log"]["expected_unknown_transform_rejections"]) == 24


def test_issue_collision_is_reproduced_against_input_oracle(baseline):
    result = next(
        row for row in baseline["condition_results"]
        if row["condition"] == "binary|drop=if_binary|unknown=ignore|sparse=False"
    )
    assert result["known_inputs"][0] == ["cat"]
    assert result["known_encoded"][0] == result["unknown_encoded"][0]
    assert result["known_decoded"][0] == ["cat"]
    assert result["unknown_decoded"] == ["cat"]
    assert baseline["metrics"]["unknown_category_misdecode_rate_pct"]["value"] == 100.0


def test_known_round_trip_and_detector_baseline(baseline):
    assert baseline["metrics"]["known_category_round_trip_accuracy_pct"]["value"] == 100.0
    assert baseline["metrics"]["ambiguity_detection_recall_pct"]["value"] == 100.0
    assert baseline["metrics"]["false_ambiguity_rate_pct"]["value"] == 0.0


def test_sparse_and_dense_decoding_agree(baseline):
    groups = {}
    for row in baseline["condition_results"]:
        key = row["condition"].rsplit("|sparse=", 1)[0]
        groups.setdefault(key, []).append(row)
    assert all(len(pair) == 2 for pair in groups.values())
    for dense, sparse_result in groups.values():
        assert dense["known_decoded"] == sparse_result["known_decoded"]
        assert dense["unknown_decoded"] == sparse_result["unknown_decoded"]
        assert dense["unknown_transform"] == sparse_result["unknown_transform"]


def test_warning_policy_inverse_failures_are_reported(baseline):
    failures = baseline["failure_log"]["observed_documented_contract_failures"]
    inverse_errors = [
        row for row in baseline["condition_results"]
        if row["unknown_inverse_status"] == "error"
    ]
    assert len(inverse_errors) == 8
    assert len(failures) == 42
    assert all("|unknown=warn|" in row["condition"] for row in inverse_errors)
    assert all(
        row["condition_status"] == "documented_contract_failure"
        and "ValueError:" in row["actual_unknown_decoded"]
        and row["expected_unknown_decoded"] == ["infrequent_sklearn"] * len(row["unknown_input"][0])
        for row in inverse_errors
    )
    assert all(
        failure["cause"].startswith("scikit-learn 1.6.1")
        for failure in failures
        if failure["condition"] in {row["condition"] for row in inverse_errors}
    )
    assert baseline["summary_metrics"]["documented_unknown_policy_conformance_pct"]["value"] < 100.0


def test_six_requested_kpis_include_samples_and_failed_conditions(baseline):
    expected = {
        "unknown_category_misdecode_rate_pct",
        "known_category_round_trip_accuracy_pct",
        "ambiguity_detection_recall_pct",
        "false_ambiguity_rate_pct",
        "memory_consumption_bytes",
        "execution_time_seconds",
    }
    assert set(baseline["metrics"]) == expected
    for metric in baseline["metrics"].values():
        assert metric["sample_count"] > 0
        assert isinstance(metric["failed_conditions"], list)
    assert baseline["metrics"]["memory_consumption_bytes"]["value"] > 0
    assert baseline["metrics"]["execution_time_seconds"]["value"] > 0


def test_warn_documented_behavior_is_reproduced_directly():
    import numpy as np
    import sklearn
    from sklearn.preprocessing import OneHotEncoder

    assert sklearn.__version__ == "1.6.1"
    train = np.array(
        [["alpha"], ["alpha"], ["alpha"], ["beta"], ["beta"], ["beta"], ["gamma"]],
        dtype=object,
    )
    encoder = OneHotEncoder(
        drop=None,
        handle_unknown="warn",
        min_frequency=2,
        sparse_output=False,
    ).fit(train)
    with pytest.warns(UserWarning, match="unknown categories"):
        encoded = encoder.transform(np.array([["epsilon"]], dtype=object))
    with pytest.raises(ValueError, match="can not be inverted"):
        encoder.inverse_transform(encoded)


def test_seed_reproduces_condition_outcomes():
    first = run_baseline(seed=73)
    second = run_baseline(seed=73)
    fields = (
        "condition",
        "known_decoded",
        "unknown_transform",
        "unknown_decoded",
        "known_round_trip_correct",
        "known_round_trip_scored",
        "documented_unknown_cells_correct",
        "documented_unknown_cells_scored",
    )
    assert [
        tuple(row[field] for field in fields)
        for row in first["condition_results"]
    ] == [
        tuple(row[field] for field in fields)
        for row in second["condition_results"]
    ]
