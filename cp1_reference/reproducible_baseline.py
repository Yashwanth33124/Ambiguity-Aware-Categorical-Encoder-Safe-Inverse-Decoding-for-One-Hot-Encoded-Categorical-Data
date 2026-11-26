"""Seeded CP1 reference matrix and independent ground-truth evaluation."""

from __future__ import annotations

import time
import tracemalloc
import warnings
from typing import Any

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.preprocessing import OneHotEncoder

SEED = 20261102
BASELINE_VERSION = "CP1-baseline-1.0.1"
UNKNOWN_POLICIES = ("error", "ignore", "infrequent_if_exist", "warn")
DROP_MODES = ("None", "first", "if_binary", "explicit")
SPARSE_MODES = (False, True)


def _fixtures() -> list[dict[str, Any]]:
    return [
        {
            "name": "binary",
            "train": [["cat"], ["cat"], ["cat"], ["dog"], ["dog"], ["dog"]],
            "known": [["cat"], ["dog"]],
            "unknown": [["fish"]],
            "first": ["cat"],
            "if_binary": ["cat"],
            "explicit": ["cat"],
            "rare": [set()],
        },
        {
            "name": "multi_category",
            "train": [
                ["alpha"], ["alpha"], ["alpha"],
                ["beta"], ["beta"], ["beta"], ["gamma"],
            ],
            "known": [["alpha"], ["beta"], ["gamma"]],
            "unknown": [["epsilon"]],
            "first": ["alpha"],
            "if_binary": [None],
            "explicit": ["alpha"],
            "rare": [{"gamma"}],
        },
        {
            "name": "multi_column",
            "train": [
                ["blue", "M"], ["blue", "M"], ["blue", "M"],
                ["red", "S"], ["red", "S"], ["red", "S"],
                ["green", "L"],
            ],
            "known": [["blue", "M"], ["green", "L"], ["red", "S"]],
            "unknown": [["purple", "XL"]],
            "first": ["blue", "L"],
            "if_binary": [None, None],
            "explicit": ["blue", "M"],
            "rare": [{"green"}, {"L"}],
        },
    ]


def _drop_for(fixture: dict[str, Any], drop_mode: str) -> tuple[Any, list[Any]]:
    if drop_mode == "None":
        return None, [None] * len(fixture["first"])
    if drop_mode == "first":
        return "first", list(fixture["first"])
    if drop_mode == "if_binary":
        expected = list(fixture["if_binary"])
        return "if_binary", expected
    expected = list(fixture["explicit"])
    return expected, expected


def _same_value(actual: Any, expected: Any) -> bool:
    if actual is None or expected is None:
        return actual is expected
    return bool(actual == expected)


def _rate(numerator: int, denominator: int) -> float:
    if denominator <= 0:
        raise RuntimeError("A CP1 metric has no applicable observations.")
    return round(100.0 * numerator / denominator, 4)


def run_baseline(seed: int = SEED) -> dict[str, Any]:
    """Run the CP1 behavior matrix and score it against fixture input labels.

    The oracle is the original test input and predeclared fixture categories;
    it never calls ``OneHotEncoder.inverse_transform`` to determine truth.
    """
    rng = np.random.default_rng(seed)
    planned = len(_fixtures()) * len(DROP_MODES) * len(UNKNOWN_POLICIES) * len(SPARSE_MODES)
    results: list[dict[str, Any]] = []
    unexpected_failures: list[dict[str, str]] = []
    observed_contract_failures: list[dict[str, str]] = []
    expected_rejections: list[dict[str, str]] = []
    known_correct = 0
    known_scored = 0
    unknown_misdecoded = 0
    unknown_scored = 0
    detector_tp = detector_fn = detector_fp = detector_tn = 0
    documented_unknown_correct = 0
    documented_unknown_scored = 0

    tracemalloc.start()
    started = time.perf_counter()
    try:
        for fixture in _fixtures():
            for drop_mode in DROP_MODES:
                drop_value, dropped_values = _drop_for(fixture, drop_mode)
                for policy in UNKNOWN_POLICIES:
                    for sparse_output in SPARSE_MODES:
                        condition = (
                            f"{fixture['name']}|drop={drop_mode}|"
                            f"unknown={policy}|sparse={sparse_output}"
                        )
                        train = np.asarray(fixture["train"], dtype=object).copy()
                        rng.shuffle(train, axis=0)
                        known = np.asarray(fixture["known"], dtype=object)
                        unknown = np.asarray(fixture["unknown"], dtype=object)
                        row: dict[str, Any] = {
                            "condition": condition,
                            "dataset": fixture["name"],
                            "drop": drop_mode,
                            "handle_unknown": policy,
                            "sparse_output": sparse_output,
                            "fit_ok": False,
                            "known_round_trip_correct": 0,
                            "known_round_trip_scored": 0,
                            "known_inputs": known.tolist(),
                            "known_encoded": None,
                            "known_decoded": None,
                            "unknown_input": unknown.tolist(),
                            "unknown_transform": "not_run",
                            "unknown_encoded": None,
                            "expected_unknown_decoded": None,
                            "actual_unknown_decoded": None,
                            "unknown_inverse_status": "not_run",
                            "unknown_decoded": None,
                            "misdecoded_unknown_cells": 0,
                            "documented_unknown_cells_correct": 0,
                            "documented_unknown_cells_scored": 0,
                            "expected_unknown_warning": False,
                            "error": None,
                        }

                        min_frequency = 2 if policy in ("infrequent_if_exist", "warn") else None
                        expected_unknown_decoded = []
                        for feature_idx in range(unknown.shape[1]):
                            if policy == "error":
                                expected = "ValueError during transform"
                            elif policy in ("infrequent_if_exist", "warn") and fixture["rare"][feature_idx]:
                                expected = "infrequent_sklearn"
                            else:
                                expected = None
                            expected_unknown_decoded.append(expected)
                        row["expected_unknown_decoded"] = expected_unknown_decoded
                        try:
                            encoder = OneHotEncoder(
                                drop=drop_value,
                                handle_unknown=policy,
                                sparse_output=sparse_output,
                                min_frequency=min_frequency,
                            ).fit(train)
                            row["fit_ok"] = True

                            with warnings.catch_warnings(record=True) as caught:
                                warnings.simplefilter("always")
                                known_encoded = encoder.transform(known)
                                known_decoded = encoder.inverse_transform(known_encoded)
                                row["known_encoded"] = (
                                    known_encoded.toarray().tolist()
                                    if hasattr(known_encoded, "toarray")
                                    else np.asarray(known_encoded).tolist()
                                )
                                row["known_decoded"] = known_decoded.tolist()
                                try:
                                    unknown_encoded = encoder.transform(unknown)
                                    row["unknown_transform"] = "encoded"
                                    row["unknown_encoded"] = (
                                        unknown_encoded.toarray().tolist()
                                        if hasattr(unknown_encoded, "toarray")
                                        else np.asarray(unknown_encoded).tolist()
                                    )
                                except ValueError as exc:
                                    if policy != "error":
                                        raise
                                    row["unknown_transform"] = "expected_error"
                                    row["error"] = f"{type(exc).__name__}: {exc}"
                                    expected_rejections.append({
                                        "condition": condition,
                                        "reason": str(exc),
                                    })
                                else:
                                    try:
                                        unknown_decoded = encoder.inverse_transform(unknown_encoded)
                                        row["unknown_inverse_status"] = "decoded"
                                        row["unknown_decoded"] = unknown_decoded[0].tolist()
                                        row["actual_unknown_decoded"] = unknown_decoded[0].tolist()
                                    except ValueError as exc:
                                        if policy == "error":
                                            raise RuntimeError(
                                                "handle_unknown='error' unexpectedly encoded an unknown."
                                            ) from exc
                                        row["unknown_inverse_status"] = "error"
                                        row["actual_unknown_decoded"] = (
                                            f"{type(exc).__name__}: {exc}"
                                        )
                                        row["error"] = f"{type(exc).__name__}: {exc}"
                                        observed_contract_failures.append({
                                            "condition": condition,
                                            "error": row["error"],
                                            "expected": repr(expected_unknown_decoded),
                                            "actual": row["actual_unknown_decoded"],
                                            "cause": (
                                                "scikit-learn 1.6.1 handle_unknown='warn' "
                                                "behavior contradicts its documented "
                                                "infrequent_if_exist behavior"
                                                if policy == "warn"
                                                else "Reference inverse_transform failed"
                                            ),
                                        })
                            row["expected_unknown_warning"] = policy == "warn"
                            row["actual_unknown_warning"] = any(
                                "unknown categories" in str(item.message).lower()
                                for item in caught
                            )

                            known_correct_here = 0
                            known_scored_here = 0
                            for sample_idx, source_row in enumerate(known):
                                for feature_idx, original in enumerate(source_row):
                                    if (
                                        policy in ("infrequent_if_exist", "warn")
                                        and original in fixture["rare"][feature_idx]
                                    ):
                                        continue
                                    known_scored_here += 1
                                    if _same_value(
                                        known_decoded[sample_idx, feature_idx], original
                                    ):
                                        known_correct_here += 1
                            known_correct += known_correct_here
                            known_scored += known_scored_here
                            row["known_round_trip_correct"] = known_correct_here
                            row["known_round_trip_scored"] = known_scored_here

                            if row["unknown_transform"] == "encoded":
                                for feature_idx, original in enumerate(unknown[0]):
                                    expected = expected_unknown_decoded[feature_idx]
                                    dropped = dropped_values[feature_idx]
                                    if policy == "ignore" and dropped is not None:
                                        unknown_scored += 1
                                        if _same_value(
                                            row["actual_unknown_decoded"][feature_idx],
                                            dropped,
                                        ):
                                            unknown_misdecoded += 1
                                            row["misdecoded_unknown_cells"] += 1

                                    documented_unknown_scored += 1
                                    row["documented_unknown_cells_scored"] += 1
                                    actual = (
                                        row["actual_unknown_decoded"][feature_idx]
                                        if row["unknown_inverse_status"] == "decoded"
                                        else None
                                    )
                                    if (
                                        row["unknown_inverse_status"] == "decoded"
                                        and _same_value(actual, expected)
                                    ):
                                        documented_unknown_correct += 1
                                        row["documented_unknown_cells_correct"] += 1

                                if policy == "ignore":
                                    from cp2_contribution.ambiguity_detector import AmbiguityDetector

                                    detector = AmbiguityDetector(encoder)
                                    predicted = np.vstack((detector.detect(known_encoded), detector.detect(unknown_encoded)))
                                    truth = np.zeros_like(predicted, dtype=bool)
                                    original_training_values = np.asarray(
                                        fixture["train"], dtype=object
                                    )
                                    row_confusion = {
                                        "true_positive": 0,
                                        "false_negative": 0,
                                        "false_positive": 0,
                                        "true_negative": 0,
                                    }
                                    combined = np.concatenate((known, unknown), axis=0)
                                    for sample_idx, source_row in enumerate(combined):
                                        for feature_idx, original in enumerate(source_row):
                                            is_unknown = original not in set(
                                                original_training_values[:, feature_idx]
                                            )
                                            truth[sample_idx, feature_idx] = (
                                                bool(dropped_values[feature_idx] is not None)
                                                and (
                                                    is_unknown
                                                    or _same_value(
                                                        original, dropped_values[feature_idx]
                                                    )
                                                )
                                            )
                                    row_confusion["true_positive"] = int(np.sum(predicted & truth))
                                    row_confusion["false_negative"] = int(np.sum(~predicted & truth))
                                    row_confusion["false_positive"] = int(np.sum(predicted & ~truth))
                                    row_confusion["true_negative"] = int(np.sum(~predicted & ~truth))
                                    row["ambiguity_confusion"] = row_confusion
                                    detector_tp += row_confusion["true_positive"]
                                    detector_fn += row_confusion["false_negative"]
                                    detector_fp += row_confusion["false_positive"]
                                    detector_tn += row_confusion["true_negative"]
                            elif policy == "error" and row["unknown_transform"] == "expected_error":
                                documented_unknown_correct += len(unknown[0])
                                documented_unknown_scored += len(unknown[0])
                                row["documented_unknown_cells_correct"] = len(unknown[0])
                                row["documented_unknown_cells_scored"] = len(unknown[0])
                        except Exception as exc:
                            row["error"] = f"{type(exc).__name__}: {exc}"
                            unexpected_failures.append({
                                "condition": condition,
                                "error": row["error"],
                            })
                        if (
                            row["documented_unknown_cells_scored"]
                            > row["documented_unknown_cells_correct"]
                            and not any(
                                failure["condition"] == condition
                                for failure in observed_contract_failures
                            )
                        ):
                            observed_contract_failures.append({
                                "condition": condition,
                                "expected": repr(expected_unknown_decoded),
                                "actual": repr(row["actual_unknown_decoded"]),
                                "error": row["error"],
                                "cause": (
                                    "Observed scikit-learn output differs from "
                                    "the documented unknown-category result."
                                ),
                            })
                        if row["unknown_inverse_status"] == "error":
                            row["condition_status"] = "documented_contract_failure"
                        elif (
                            row["documented_unknown_cells_scored"]
                            > row["documented_unknown_cells_correct"]
                        ):
                            row["condition_status"] = "documented_contract_mismatch"
                        elif row["unknown_transform"] == "expected_error":
                            row["condition_status"] = "expected_transform_rejection"
                        else:
                            row["condition_status"] = "contract_conformant"
                        results.append(row)
    finally:
        elapsed_seconds = time.perf_counter() - started
        _, peak_python_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

    if len(results) != planned:
        raise RuntimeError(f"Expected {planned} conditions; executed {len(results)}.")

    contract_total = documented_unknown_scored
    misdecode_failed_conditions = [
        row["condition"] for row in results
        if row["misdecoded_unknown_cells"] > 0
    ]
    known_round_trip_failed_conditions = [
        row["condition"] for row in results
        if row["known_round_trip_correct"] < row["known_round_trip_scored"]
    ]
    recall_failed_conditions = [
        row["condition"] for row in results
        if row.get("ambiguity_confusion", {}).get("false_negative", 0) > 0
    ]
    false_ambiguity_failed_conditions = [
        row["condition"] for row in results
        if row.get("ambiguity_confusion", {}).get("false_positive", 0) > 0
    ]
    observed_failure_conditions = [
        failure["condition"] for failure in observed_contract_failures
    ]
    memory_bytes = peak_python_bytes

    metrics = {
        "unknown_category_misdecode_rate_pct": {
            "value": _rate(unknown_misdecoded, unknown_scored),
            "unit": "%",
            "numerator": unknown_misdecoded,
            "denominator": unknown_scored,
            "sample_count": unknown_scored,
            "failed_conditions": misdecode_failed_conditions,
            "definition": "Unknown cells decoded exactly as the expected dropped known label under handle_unknown='ignore', among transformable unknown cells with a dropped category.",
        },
        "known_category_round_trip_accuracy_pct": {
            "value": _rate(known_correct, known_scored),
            "unit": "%",
            "numerator": known_correct,
            "denominator": known_scored,
            "sample_count": known_scored,
            "failed_conditions": known_round_trip_failed_conditions,
            "definition": "Known, non-grouped category cells decoded to their original input labels.",
        },
        "ambiguity_detection_recall_pct": {
            "value": _rate(detector_tp, detector_tp + detector_fn),
            "unit": "%",
            "numerator": detector_tp,
            "denominator": detector_tp + detector_fn,
            "sample_count": detector_tp + detector_fn,
            "failed_conditions": recall_failed_conditions,
            "definition": "Oracle-ambiguous cells flagged by the existing detector, evaluated for handle_unknown='ignore'.",
        },
        "false_ambiguity_rate_pct": {
            "value": _rate(detector_fp, detector_fp + detector_tn),
            "unit": "%",
            "numerator": detector_fp,
            "denominator": detector_fp + detector_tn,
            "sample_count": detector_fp + detector_tn,
            "failed_conditions": false_ambiguity_failed_conditions,
            "definition": "Oracle-unambiguous cells incorrectly flagged by the existing detector, evaluated for handle_unknown='ignore'.",
        },
        "memory_consumption_bytes": {
            "value": memory_bytes,
            "unit": "bytes",
            "numerator": memory_bytes,
            "denominator": None,
            "sample_count": len(results),
            "failed_conditions": observed_failure_conditions,
            "definition": "Peak traced Python allocation while running the complete matrix; excludes native allocations and process RSS.",
        },
        "execution_time_seconds": {
            "value": round(elapsed_seconds, 6),
            "unit": "seconds",
            "numerator": round(elapsed_seconds, 6),
            "denominator": None,
            "sample_count": len(results),
            "failed_conditions": observed_failure_conditions,
            "definition": "Wall-clock time for all planned matrix conditions.",
        },
    }

    return {
        "metadata": {
            "baseline_version": BASELINE_VERSION,
            "seed": seed,
            "python": __import__("sys").version.split()[0],
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "planned_conditions": planned,
        },
        "metrics": metrics,
        "summary_metrics": {
            "condition_coverage_pct": {
                "value": _rate(len(results), planned),
                "numerator": len(results),
                "denominator": planned,
            },
            "documented_unknown_policy_conformance_pct": {
                "value": _rate(documented_unknown_correct, contract_total),
                "numerator": documented_unknown_correct,
                "denominator": contract_total,
            },
        },
        "resource_profile": {
            "wall_clock_seconds": round(elapsed_seconds, 6),
            "peak_traced_python_bytes": peak_python_bytes,
            "memory_scope": "tracemalloc Python allocations; excludes native NumPy/SciPy/scikit-learn allocations and process RSS",
        },
        "condition_results": results,
        "failure_log": {
            "expected_unknown_transform_rejections": expected_rejections,
            "observed_documented_contract_failures": observed_contract_failures,
            "unexpected_failures": unexpected_failures,
        },
        "confusion_counts": {
            "ambiguity_true_positive": detector_tp,
            "ambiguity_false_negative": detector_fn,
            "ambiguity_false_positive": detector_fp,
            "ambiguity_true_negative": detector_tn,
        },
    }
