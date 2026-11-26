"""
Test: Unambiguous round-trip preservation
============================================
O5 acceptance criterion: Verify that all ambiguity policies preserve
correct round-trip encoding→decoding for unambiguous values.
"""

import numpy as np
import pytest

from cp2_contribution.ambiguity_encoder import AmbiguityAwareEncoder


class TestRoundTripNoDropNoAmbiguity:
    """When drop=None, there is no ambiguity — all values should round-trip."""

    @pytest.mark.parametrize("policy", ["sentinel", "provenance", "strict"])
    def test_all_categories_roundtrip(self, policy):
        """Every known category should decode to itself."""
        X_train = np.array([["A"], ["B"], ["C"], ["D"]])
        enc = AmbiguityAwareEncoder(
            drop=None, handle_unknown="ignore", inverse_policy=policy
        )
        enc.fit(X_train)

        for val in ["A", "B", "C", "D"]:
            X = np.array([[val]])
            X_enc, prov = enc.transform(X)
            decoded = enc.inverse_transform(X_enc, provenance=prov)
            assert decoded[0][0] == val, \
                f"Policy {policy}: '{val}' did not round-trip"


class TestRoundTripWithDropActiveValues:
    """Active (non-dropped) values must always round-trip, regardless of policy."""

    @pytest.mark.parametrize("policy", ["sentinel", "provenance", "strict"])
    @pytest.mark.parametrize("drop", ["first", "if_binary"])
    def test_active_values_roundtrip(self, policy, drop):
        """Non-dropped known values should always decode correctly."""
        X_train = np.array([["cat"], ["dog"]])
        enc = AmbiguityAwareEncoder(
            drop=drop, handle_unknown="ignore", inverse_policy=policy
        )
        enc.fit(X_train)

        # 'dog' is the active (non-dropped) category for both drop modes
        X = np.array([["dog"]])
        X_enc, prov = enc.transform(X)
        decoded = enc.inverse_transform(X_enc, provenance=prov)
        assert decoded[0][0] == "dog"

    @pytest.mark.parametrize("policy", ["sentinel", "provenance", "strict"])
    def test_multicategory_active_roundtrip(self, policy):
        """All active categories in a multi-category feature should round-trip."""
        X_train = np.array([["A"], ["B"], ["C"], ["D"]])
        enc = AmbiguityAwareEncoder(
            drop="first", handle_unknown="ignore", inverse_policy=policy
        )
        enc.fit(X_train)

        # B, C, D are active (A is dropped)
        for val in ["B", "C", "D"]:
            X = np.array([[val]])
            X_enc, prov = enc.transform(X)
            decoded = enc.inverse_transform(X_enc, provenance=prov)
            assert decoded[0][0] == val, \
                f"Policy {policy}: '{val}' did not round-trip"

    @pytest.mark.parametrize("policy", ["sentinel", "provenance", "strict"])
    def test_multicolumn_active_roundtrip(self, policy):
        """Active values across multiple columns should all round-trip."""
        X_train = np.array([
            ["A", "X", "1"],
            ["B", "Y", "2"],
            ["C", "Z", "3"],
        ])
        enc = AmbiguityAwareEncoder(
            drop="first", handle_unknown="ignore", inverse_policy=policy
        )
        enc.fit(X_train)

        X = np.array([["B", "Y", "2"]])
        X_enc, prov = enc.transform(X)
        decoded = enc.inverse_transform(X_enc, provenance=prov)
        assert decoded[0][0] == "B"
        assert decoded[0][1] == "Y"
        assert decoded[0][2] == "2"


class TestRoundTripProvenanceDroppedValues:
    """Provenance policy should recover dropped known values (true round-trip)."""

    def test_dropped_value_recovered(self):
        """Dropped known category should be recovered via provenance."""
        X_train = np.array([["A"], ["B"], ["C"]])
        enc = AmbiguityAwareEncoder(
            drop="first", handle_unknown="ignore", inverse_policy="provenance"
        )
        enc.fit(X_train)

        X = np.array([["A"]])
        X_enc, prov = enc.transform(X)
        decoded = enc.inverse_transform(X_enc, provenance=prov)
        assert decoded[0][0] == "A"

    def test_full_dataset_roundtrip_provenance(self):
        """Every value in training data should round-trip with provenance."""
        X_train = np.array([["A", "X"], ["B", "Y"], ["C", "Z"]])
        enc = AmbiguityAwareEncoder(
            drop="first", handle_unknown="ignore", inverse_policy="provenance"
        )
        enc.fit(X_train)

        X_enc, prov = enc.transform(X_train)
        decoded = enc.inverse_transform(X_enc, provenance=prov)

        for i in range(3):
            for j in range(2):
                assert decoded[i][j] == X_train[i][j], \
                    f"Row {i}, Col {j}: expected {X_train[i][j]!r}, got {decoded[i][j]!r}"


class TestRoundTripBatchPreservation:
    """Batch operations should preserve round-trips for all rows."""

    @pytest.mark.parametrize("policy", ["sentinel", "provenance"])
    def test_batch_active_only(self, policy):
        """Batch of all-active values should all round-trip."""
        X_train = np.array([["A"], ["B"], ["C"], ["D"]])
        enc = AmbiguityAwareEncoder(
            drop="first", handle_unknown="ignore", inverse_policy=policy
        )
        enc.fit(X_train)

        X_active = np.array([["B"], ["C"], ["D"]])
        X_enc, prov = enc.transform(X_active)
        decoded = enc.inverse_transform(X_enc, provenance=prov)

        for i, val in enumerate(["B", "C", "D"]):
            assert decoded[i][0] == val
