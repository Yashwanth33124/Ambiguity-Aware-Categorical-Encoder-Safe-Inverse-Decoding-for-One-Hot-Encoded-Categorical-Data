"""
Behavior Harness — Systematic exploration of OneHotEncoder behavior
====================================================================
Explores every combination of drop mode × handle_unknown policy to
build a complete reference matrix of fit → transform → inverse_transform
behaviour.

Run:
    python -m cp1_reference.behavior_harness
"""

import itertools
import sys
import warnings
import numpy as np
import pandas as pd
import sklearn
from sklearn.preprocessing import OneHotEncoder
from tabulate import tabulate


# ---------------------------------------------------------------------------
# Test data
# ---------------------------------------------------------------------------

# Multi-category feature
TRAIN_MULTI = np.array([["alpha"], ["beta"], ["gamma"], ["delta"]])
TEST_KNOWN_MULTI = np.array([["alpha"], ["beta"], ["gamma"], ["delta"]])
TEST_UNKNOWN_MULTI = np.array([["epsilon"]])

# Binary feature
TRAIN_BINARY = np.array([["yes"], ["no"]])
TEST_KNOWN_BINARY = np.array([["yes"], ["no"]])
TEST_UNKNOWN_BINARY = np.array([["maybe"]])

# Multi-column feature
TRAIN_MIXED = np.array([
    ["red", "S"],
    ["blue", "M"],
    ["green", "L"],
])
TEST_KNOWN_MIXED = np.array([["red", "S"], ["blue", "M"], ["green", "L"]])
TEST_UNKNOWN_MIXED = np.array([["purple", "XL"]])

# ---------------------------------------------------------------------------
# Configuration matrix
# ---------------------------------------------------------------------------

DROP_MODES = [
    ("None", None),
    ("'first'", "first"),
    ("'if_binary'", "if_binary"),
    ("explicit ['beta']", ["beta"]),
]

HANDLE_UNKNOWN_MODES = [
    ("'error'", "error"),
    ("'ignore'", "ignore"),
]

SPARSE_MODES = [
    ("dense", False),
    ("sparse", True),
]


# ---------------------------------------------------------------------------
# Harness runner
# ---------------------------------------------------------------------------

def run_single_scenario(train_data, test_known, test_unknown, drop_value,
                        handle_unknown, sparse_output, scenario_name):
    """
    Run one scenario and return a result dict.
    """
    result = {
        "scenario": scenario_name,
        "drop": str(drop_value),
        "handle_unknown": handle_unknown,
        "sparse": sparse_output,
        "fit_ok": False,
        "transform_known_ok": False,
        "inverse_known_ok": False,
        "transform_unknown_ok": False,
        "inverse_unknown_result": None,
        "ambiguity_detected": False,
        "error": None,
    }

    try:
        enc = OneHotEncoder(
            drop=drop_value,
            handle_unknown=handle_unknown,
            sparse_output=sparse_output,
        )
        enc.fit(train_data)
        result["fit_ok"] = True

        # Transform known
        encoded_known = enc.transform(test_known)
        result["transform_known_ok"] = True

        # Inverse known
        decoded_known = enc.inverse_transform(encoded_known)
        known_roundtrip = np.array_equal(decoded_known, test_known)
        result["inverse_known_ok"] = known_roundtrip

        # Transform unknown
        try:
            encoded_unknown = enc.transform(test_unknown)
            result["transform_unknown_ok"] = True

            # Inverse unknown
            decoded_unknown = enc.inverse_transform(encoded_unknown)
            result["inverse_unknown_result"] = str(decoded_unknown.ravel().tolist())

            # Check ambiguity: does the unknown decode as a known (dropped) value?
            if drop_value is not None:
                # Compare unknown's decoded output with known inputs
                for row in decoded_known:
                    if np.array_equal(decoded_unknown[0], row):
                        result["ambiguity_detected"] = True
                        break

        except ValueError as e:
            result["transform_unknown_ok"] = False
            result["error"] = f"transform: {str(e)[:60]}"

    except Exception as e:
        result["error"] = f"{type(e).__name__}: {str(e)[:60]}"

    return result


def run_harness():
    """Run the complete behavior harness across all configurations."""
    print(f"scikit-learn version: {sklearn.__version__}")
    print(f"NumPy version:        {np.__version__}")
    print(f"Pandas version:       {pd.__version__}")
    print()

    datasets = [
        ("Multi-category", TRAIN_MULTI, TEST_KNOWN_MULTI, TEST_UNKNOWN_MULTI),
        ("Binary", TRAIN_BINARY, TEST_KNOWN_BINARY, TEST_UNKNOWN_BINARY),
        ("Multi-column", TRAIN_MIXED, TEST_KNOWN_MIXED, TEST_UNKNOWN_MIXED),
    ]

    all_results = []

    for ds_name, train, known, unknown in datasets:
        for drop_label, drop_val in DROP_MODES:
            # Skip explicit drop for datasets where it doesn't apply
            if isinstance(drop_val, list):
                if ds_name == "Binary":
                    drop_val = ["yes"]
                    drop_label = "explicit ['yes']"
                elif ds_name == "Multi-column":
                    drop_val = ["red", "S"]
                    drop_label = "explicit ['red','S']"

            for hu_label, hu_val in HANDLE_UNKNOWN_MODES:
                for sp_label, sp_val in SPARSE_MODES:
                    scenario = f"{ds_name} | drop={drop_label} | hu={hu_label} | {sp_label}"
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        r = run_single_scenario(
                            train, known, unknown,
                            drop_val, hu_val, sp_val,
                            scenario,
                        )
                    all_results.append(r)

    return all_results


def print_results(results):
    """Print results as formatted tables."""
    # Summary table
    table_data = []
    for r in results:
        table_data.append([
            r["scenario"],
            "✓" if r["fit_ok"] else "✗",
            "✓" if r["transform_known_ok"] else "✗",
            "✓" if r["inverse_known_ok"] else "✗",
            "✓" if r["transform_unknown_ok"] else "✗",
            r["inverse_unknown_result"] or "-",
            "⚠ YES" if r["ambiguity_detected"] else "No",
            r["error"] or "-",
        ])

    headers = [
        "Scenario", "Fit", "Tr.Known", "Inv.Known",
        "Tr.Unknown", "Inv.Unknown Result", "Ambiguity?", "Error",
    ]

    print("\n" + "=" * 120)
    print("COMPLETE BEHAVIOR HARNESS RESULTS")
    print("=" * 120)
    print(tabulate(table_data, headers=headers, tablefmt="grid", maxcolwidths=30))

    # Statistics
    total = len(results)
    ambiguous = sum(1 for r in results if r["ambiguity_detected"])
    errors = sum(1 for r in results if r["error"])
    roundtrip_ok = sum(1 for r in results if r["inverse_known_ok"])

    print(f"\n--- Statistics ---")
    print(f"  Total scenarios tested:       {total}")
    print(f"  Known round-trip preserved:   {roundtrip_ok}/{total}")
    print(f"  Ambiguity detected:           {ambiguous}/{total}")
    print(f"  Errors (expected for error):  {errors}/{total}")

    return results


def save_results_csv(results, path="reports/behavior_harness_results.csv"):
    """Save results to CSV for further analysis."""
    import csv
    import os
    os.makedirs(os.path.dirname(path), exist_ok=True)

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    print(f"\nResults saved to: {path}")


if __name__ == "__main__":
    results = run_harness()
    print_results(results)
    save_results_csv(results)
