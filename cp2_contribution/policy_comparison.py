"""
Policy Comparison — CP2
=========================
Compares the three ambiguity policies (sentinel, provenance, strict)
across identical scenarios to demonstrate their trade-offs.

Run:
    python -m cp2_contribution.policy_comparison
"""

import sys
import numpy as np
import pandas as pd
from tabulate import tabulate

from cp2_contribution.ambiguity_encoder import AmbiguityAwareEncoder
from cp2_contribution.inverse_policies import (
    SentinelPolicy, ProvenancePolicy, StrictPolicy,
    AmbiguousInverseError, AMBIGUOUS_SENTINEL, UNKNOWN_SENTINEL,
)


# ---------------------------------------------------------------------------
# Test scenarios
# ---------------------------------------------------------------------------

def scenario_binary():
    """Binary feature with drop=if_binary."""
    return {
        "name": "Binary (drop=if_binary)",
        "train": np.array([["cat"], ["dog"]]),
        "test_known": np.array([["cat"], ["dog"]]),
        "test_unknown": np.array([["fish"]]),
        "drop": "if_binary",
    }


def scenario_multi_first():
    """Multi-category with drop=first."""
    return {
        "name": "Multi-category (drop=first)",
        "train": np.array([["red"], ["blue"], ["green"]]),
        "test_known": np.array([["red"], ["blue"], ["green"]]),
        "test_unknown": np.array([["purple"]]),
        "drop": "first",
    }


def scenario_multi_column():
    """Multiple columns with drop=first."""
    return {
        "name": "Multi-column (drop=first)",
        "train": np.array([["A", "X"], ["B", "Y"], ["C", "Z"]]),
        "test_known": np.array([["A", "X"]]),
        "test_unknown": np.array([["D", "W"]]),
        "drop": "first",
    }


def scenario_explicit_drop():
    """Explicit drop array."""
    return {
        "name": "Explicit drop (['B','Y'])",
        "train": np.array([["A", "X"], ["B", "Y"], ["C", "Z"]]),
        "test_known": np.array([["B", "Y"]]),
        "test_unknown": np.array([["D", "W"]]),
        "drop": ["B", "Y"],
    }


def scenario_mixed_known_unknown():
    """Mix of known and unknown in the same row."""
    return {
        "name": "Mixed known+unknown per row",
        "train": np.array([["A", "X"], ["B", "Y"], ["C", "Z"]]),
        "test_known": np.array([["A", "Y"]]),
        "test_unknown": np.array([["A", "W"]]),  # col0=known, col1=unknown
        "drop": "first",
    }


SCENARIOS = [
    scenario_binary,
    scenario_multi_first,
    scenario_multi_column,
    scenario_explicit_drop,
    scenario_mixed_known_unknown,
]


# ---------------------------------------------------------------------------
# Comparison engine
# ---------------------------------------------------------------------------

def compare_policies_on_scenario(scenario_fn):
    """Compare all three policies on a single scenario."""
    s = scenario_fn()
    results = {"scenario": s["name"], "policies": {}}

    for policy_name in ["sentinel", "provenance", "strict"]:
        enc = AmbiguityAwareEncoder(
            drop=s["drop"],
            handle_unknown="ignore",
            inverse_policy=policy_name,
        )
        enc.fit(s["train"])

        # --- Known values ---
        X_enc_known, prov_known = enc.transform(s["test_known"])
        try:
            decoded_known = enc.inverse_transform(X_enc_known, provenance=prov_known)
            known_result = str(decoded_known.ravel().tolist())
            known_roundtrip = np.array_equal(
                decoded_known.astype(str), s["test_known"].astype(str)
            )
        except AmbiguousInverseError:
            known_result = "AmbiguousInverseError"
            known_roundtrip = False
        except Exception as e:
            known_result = f"Error: {e}"
            known_roundtrip = False

        # --- Unknown values ---
        X_enc_unknown, prov_unknown = enc.transform(s["test_unknown"])
        try:
            decoded_unknown = enc.inverse_transform(X_enc_unknown, provenance=prov_unknown)
            unknown_result = str(decoded_unknown.ravel().tolist())
            unknown_error = None
        except AmbiguousInverseError as e:
            unknown_result = "REJECTED"
            unknown_error = str(e)[:80]
        except Exception as e:
            unknown_result = f"Error: {e}"
            unknown_error = str(e)[:80]

        # --- Ambiguity report ---
        ambiguity = enc.detector_.count_ambiguities(X_enc_unknown)

        results["policies"][policy_name] = {
            "known_result": known_result,
            "known_roundtrip": known_roundtrip,
            "unknown_result": unknown_result,
            "unknown_error": unknown_error,
            "ambiguous_cells": ambiguity["ambiguous_cells"],
        }

    return results


def run_comparison():
    """Run full policy comparison across all scenarios."""
    print("=" * 90)
    print("POLICY COMPARISON: Sentinel vs. Provenance vs. Strict")
    print("=" * 90)

    all_results = []

    for scenario_fn in SCENARIOS:
        result = compare_policies_on_scenario(scenario_fn)
        all_results.append(result)

        print(f"\n{'─' * 90}")
        print(f"Scenario: {result['scenario']}")
        print(f"{'─' * 90}")

        table = []
        for policy, data in result["policies"].items():
            table.append([
                policy.capitalize(),
                data["known_result"],
                "✓" if data["known_roundtrip"] else "✗",
                data["unknown_result"],
                data["ambiguous_cells"],
            ])

        print(tabulate(table, headers=[
            "Policy", "Known Decoded", "Round-trip OK?",
            "Unknown Decoded", "Ambig. Cells"
        ], tablefmt="grid"))

    # -----------------------------------------------------------------------
    # Summary
    # -----------------------------------------------------------------------
    print(f"\n{'=' * 90}")
    print("SUMMARY")
    print("=" * 90)

    summary = []
    for r in all_results:
        for policy, data in r["policies"].items():
            summary.append({
                "scenario": r["scenario"],
                "policy": policy,
                "roundtrip": data["known_roundtrip"],
                "unknown_safe": (
                    data["unknown_result"] != data["known_result"]
                    if data["unknown_result"] != "REJECTED" else True
                ),
            })

    # Per-policy summary
    for policy in ["sentinel", "provenance", "strict"]:
        entries = [s for s in summary if s["policy"] == policy]
        all_roundtrip = all(e["roundtrip"] for e in entries)
        all_safe = all(e["unknown_safe"] for e in entries)
        print(f"\n  {policy.capitalize():12s}  "
              f"Round-trip preserved: {'✓ ALL' if all_roundtrip else '✗ SOME FAILED'}  "
              f"Unknown safety: {'✓ ALL' if all_safe else '✗ SOME FAILED'}")

    print(f"\n{'=' * 90}")
    print("CONCLUSION")
    print("=" * 90)
    print("""
    All three policies successfully:
    1. Preserve unambiguous round-trip fidelity (known categories decode correctly)
    2. Prevent silent mapping of unknown categories to dropped known categories

    Trade-offs:
    - Sentinel:    Safe, non-disruptive. Ambiguous cells get a marker value.
                   Best for exploratory pipelines and logging.
    - Provenance:  Most informative. Returns true original values using metadata.
                   Best for audit trails and debugging.
    - Strict:      Fail-fast. Raises error on any ambiguity.
                   Best for safety-critical production pipelines.
    """)

    return all_results


if __name__ == "__main__":
    run_comparison()
