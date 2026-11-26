"""
Bug Reproduction — scikit-learn issue #34549
=============================================
Demonstrates that OneHotEncoder.inverse_transform silently decodes unknown
categories as the dropped category when drop is set and handle_unknown='ignore'.

Run:
    python -m cp1_reference.bug_reproduction
"""

import sys
import numpy as np
import pandas as pd
import sklearn
from sklearn.preprocessing import OneHotEncoder
from tabulate import tabulate


# ---------------------------------------------------------------------------
# Version pin check
# ---------------------------------------------------------------------------
EXPECTED_SKLEARN_VERSION = "1.6.1"


def check_version():
    """Verify scikit-learn version matches the pinned version."""
    actual = sklearn.__version__
    match = actual == EXPECTED_SKLEARN_VERSION
    print(f"scikit-learn version: {actual}  (expected {EXPECTED_SKLEARN_VERSION})  "
          f"{'✓ MATCH' if match else '✗ MISMATCH'}")
    return match


# ---------------------------------------------------------------------------
# Core reproduction
# ---------------------------------------------------------------------------

def reproduce_binary_collision():
    """
    Reproduce the primary bug: a binary feature with drop='if_binary' and
    handle_unknown='ignore' causes an unknown value to decode as the dropped
    category instead of raising an error or returning a sentinel.
    """
    print("\n" + "=" * 72)
    print("REPRODUCTION 1: Binary feature collision")
    print("=" * 72)

    # Fit on known categories
    X_train = np.array([["cat"], ["dog"]])
    enc = OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False)
    enc.fit(X_train)

    print(f"\nTraining data:     {X_train.ravel().tolist()}")
    print(f"Categories:        {enc.categories_}")
    print(f"Drop indices:      {enc.drop_idx_}")

    # Transform known values
    X_known = np.array([["cat"], ["dog"]])
    encoded_known = enc.transform(X_known)
    decoded_known = enc.inverse_transform(encoded_known)

    print(f"\n--- Known values ---")
    print(f"  'cat' encodes to: {encoded_known[0]}  → decodes to: {decoded_known[0][0]}")
    print(f"  'dog' encodes to: {encoded_known[1]}  → decodes to: {decoded_known[1][0]}")

    # Transform unknown value — this is where the bug manifests
    X_unknown = np.array([["fish"]])
    encoded_unknown = enc.transform(X_unknown)
    decoded_unknown = enc.inverse_transform(encoded_unknown)

    print(f"\n--- Unknown value ---")
    print(f"  'fish' encodes to: {encoded_unknown[0]}  → decodes to: {decoded_unknown[0][0]}")

    # Verify the bug
    bug_present = decoded_unknown[0][0] == "cat"
    print(f"\n  BUG PRESENT: {bug_present}")
    if bug_present:
        print("  ⚠  Unknown 'fish' was silently decoded as dropped category 'cat'")
        print("  ⚠  There is NO way to distinguish 'cat' from 'fish' after encoding")
    else:
        print("  ✓  Bug may have been fixed in this version")

    return bug_present


def reproduce_multicolumn_collision():
    """
    Reproduce the bug across multiple columns with different drop settings.
    """
    print("\n" + "=" * 72)
    print("REPRODUCTION 2: Multi-column with drop='first'")
    print("=" * 72)

    X_train = np.array([
        ["red",    "small",  "circle"],
        ["blue",   "medium", "square"],
        ["green",  "large",  "triangle"],
    ])

    enc = OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)
    enc.fit(X_train)

    print(f"\nTraining categories: {[list(c) for c in enc.categories_]}")
    print(f"Drop indices:        {enc.drop_idx_}")
    print(f"Dropped values:      {[enc.categories_[i][enc.drop_idx_[i]] for i in range(3)]}")

    # Known value round-trip
    X_known = np.array([["red", "small", "circle"]])
    encoded_known = enc.transform(X_known)
    decoded_known = enc.inverse_transform(encoded_known)

    print(f"\n--- Known dropped values ---")
    print(f"  Input:   {X_known[0].tolist()}")
    print(f"  Encoded: {encoded_known[0].tolist()}")
    print(f"  Decoded: {decoded_known[0].tolist()}")

    # All-unknown row
    X_unknown = np.array([["purple", "tiny", "hexagon"]])
    encoded_unknown = enc.transform(X_unknown)
    decoded_unknown = enc.inverse_transform(encoded_unknown)

    print(f"\n--- All unknown values ---")
    print(f"  Input:   {X_unknown[0].tolist()}")
    print(f"  Encoded: {encoded_unknown[0].tolist()}")
    print(f"  Decoded: {decoded_unknown[0].tolist()}")

    collisions = sum(
        1 for i in range(3)
        if decoded_unknown[0][i] == decoded_known[0][i]
    )
    print(f"\n  Collisions with dropped categories: {collisions}/3")
    if collisions > 0:
        print("  ⚠  Unknown values silently decoded as dropped known categories")

    return collisions


def reproduce_drop_explicit():
    """
    Reproduce with explicit drop array.
    """
    print("\n" + "=" * 72)
    print("REPRODUCTION 3: Explicit drop array")
    print("=" * 72)

    X_train = np.array([
        ["A", "X"],
        ["B", "Y"],
        ["C", "Z"],
    ])

    enc = OneHotEncoder(
        drop=["B", "Y"],
        handle_unknown="ignore",
        sparse_output=False,
    )
    enc.fit(X_train)

    print(f"\nCategories:     {[list(c) for c in enc.categories_]}")
    print(f"Explicit drop:  ['B', 'Y']")
    print(f"Drop indices:   {enc.drop_idx_}")

    # Known dropped values
    X_dropped = np.array([["B", "Y"]])
    encoded_dropped = enc.transform(X_dropped)
    decoded_dropped = enc.inverse_transform(encoded_dropped)

    print(f"\n--- Dropped known values ---")
    print(f"  Input:   {X_dropped[0].tolist()}")
    print(f"  Encoded: {encoded_dropped[0].tolist()}")
    print(f"  Decoded: {decoded_dropped[0].tolist()}")

    # Unknown values
    X_unknown = np.array([["D", "W"]])
    encoded_unknown = enc.transform(X_unknown)
    decoded_unknown = enc.inverse_transform(encoded_unknown)

    print(f"\n--- Unknown values ---")
    print(f"  Input:   {X_unknown[0].tolist()}")
    print(f"  Encoded: {encoded_unknown[0].tolist()}")
    print(f"  Decoded: {decoded_unknown[0].tolist()}")

    match = all(
        decoded_unknown[0][i] == decoded_dropped[0][i]
        for i in range(2)
    )
    print(f"\n  Unknown decoded same as dropped: {match}")
    if match:
        print("  ⚠  Ambiguity confirmed — inverse_transform cannot distinguish them")

    return match


def reproduce_with_handle_unknown_error():
    """
    Show that handle_unknown='error' does NOT have the bug (baseline control).
    """
    print("\n" + "=" * 72)
    print("REPRODUCTION 4: Control — handle_unknown='error' (no bug expected)")
    print("=" * 72)

    X_train = np.array([["cat"], ["dog"]])
    enc = OneHotEncoder(drop="if_binary", handle_unknown="error", sparse_output=False)
    enc.fit(X_train)

    print(f"\nCategories:      {enc.categories_}")
    print(f"handle_unknown:  'error'")

    try:
        X_unknown = np.array([["fish"]])
        enc.transform(X_unknown)
        print("  ✗  No error raised — unexpected!")
        return False
    except ValueError as e:
        print(f"  ✓  ValueError raised as expected: {str(e)[:80]}...")
        return True


def reproduce_no_drop_ignore():
    """
    Show that handle_unknown='ignore' WITHOUT drop does not have the same
    collision problem (unknown → None in inverse_transform).
    """
    print("\n" + "=" * 72)
    print("REPRODUCTION 5: Control — handle_unknown='ignore' without drop")
    print("=" * 72)

    X_train = np.array([["cat"], ["dog"]])
    enc = OneHotEncoder(drop=None, handle_unknown="ignore", sparse_output=False)
    enc.fit(X_train)

    print(f"\nCategories:      {enc.categories_}")
    print(f"drop:            None")
    print(f"handle_unknown:  'ignore'")

    X_unknown = np.array([["fish"]])
    encoded = enc.transform(X_unknown)
    decoded = enc.inverse_transform(encoded)

    print(f"\n  'fish' encodes to: {encoded[0]}  → decodes to: {decoded[0][0]}")

    is_none = decoded[0][0] is None
    print(f"  Decoded as None: {is_none}")
    if is_none:
        print("  ✓  Without drop, unknowns correctly decode as None")
    else:
        print("  ✗  Unexpected behavior")

    return is_none


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def run_all_reproductions():
    """Execute all reproduction scenarios and print a summary table."""
    check_version()

    results = []

    r1 = reproduce_binary_collision()
    results.append(["Binary collision (drop=if_binary)", "YES" if r1 else "NO",
                     "Bug" if r1 else "OK"])

    r2 = reproduce_multicolumn_collision()
    results.append(["Multi-column collision (drop=first)", f"{r2}/3 collisions",
                     "Bug" if r2 > 0 else "OK"])

    r3 = reproduce_drop_explicit()
    results.append(["Explicit drop collision", "YES" if r3 else "NO",
                     "Bug" if r3 else "OK"])

    r4 = reproduce_with_handle_unknown_error()
    results.append(["Control: handle_unknown='error'", "Error raised" if r4 else "No error",
                     "OK" if r4 else "Unexpected"])

    r5 = reproduce_no_drop_ignore()
    results.append(["Control: ignore without drop", "None" if r5 else "Not None",
                     "OK" if r5 else "Unexpected"])

    print("\n" + "=" * 72)
    print("SUMMARY OF REPRODUCTIONS")
    print("=" * 72)
    print(tabulate(results, headers=["Scenario", "Observation", "Status"],
                   tablefmt="grid"))

    # Determine overall
    bug_confirmed = r1 and r2 > 0 and r3
    print(f"\n{'⚠  BUG CONFIRMED' if bug_confirmed else '✓  Bug not observed'} "
          f"in scikit-learn {sklearn.__version__}")

    return bug_confirmed


if __name__ == "__main__":
    confirmed = run_all_reproductions()
    sys.exit(0 if confirmed else 1)
