"""
Test: Multiple dropped categories across columns
===================================================
O5 acceptance criterion: Verify correct ambiguity handling when
multiple features each have a dropped category.
"""

import numpy as np
import pytest

from cp2_contribution.ambiguity_encoder import AmbiguityAwareEncoder
from cp2_contribution.inverse_policies import (
    AmbiguousInverseError, AMBIGUOUS_SENTINEL, UNKNOWN_SENTINEL,
)
from cp2_contribution.provenance import EncodingOrigin


class TestMultiDropFirstSentinel:
    """Multiple columns with drop=first and sentinel policy."""

    def test_all_unknown_all_sentinel(self, enc_multi_column_first, multi_column_train):
        """All-unknown row should produce all sentinels."""
        X_unknown = np.array([["D", "W", "9"]])
        X_enc, prov = enc_multi_column_first.transform(X_unknown)
        decoded = enc_multi_column_first.inverse_transform(X_enc, provenance=prov)
        for j in range(3):
            assert decoded[0][j] == AMBIGUOUS_SENTINEL, \
                f"Column {j}: expected sentinel, got {decoded[0][j]!r}"

    def test_all_dropped_all_sentinel(self, enc_multi_column_first, multi_column_train):
        """All-dropped row should also produce all sentinels (ambiguous)."""
        X_dropped = np.array([["A", "X", "1"]])  # All 'first' = dropped
        X_enc, prov = enc_multi_column_first.transform(X_dropped)
        decoded = enc_multi_column_first.inverse_transform(X_enc, provenance=prov)
        for j in range(3):
            assert decoded[0][j] == AMBIGUOUS_SENTINEL

    def test_known_active_decodes_correctly(self, enc_multi_column_first):
        """Non-dropped known values should decode correctly."""
        X_known = np.array([["B", "Y", "2"]])
        X_enc, prov = enc_multi_column_first.transform(X_known)
        decoded = enc_multi_column_first.inverse_transform(X_enc, provenance=prov)
        assert decoded[0][0] == "B"
        assert decoded[0][1] == "Y"
        assert decoded[0][2] == "2"

    def test_partial_unknown(self, enc_multi_column_first):
        """Mix of known-active and unknown in same row."""
        X_mixed = np.array([["B", "W", "2"]])  # col1 unknown
        X_enc, prov = enc_multi_column_first.transform(X_mixed)
        decoded = enc_multi_column_first.inverse_transform(X_enc, provenance=prov)
        assert decoded[0][0] == "B"             # known active
        assert decoded[0][1] == AMBIGUOUS_SENTINEL  # unknown → sentinel
        assert decoded[0][2] == "2"             # known active


class TestMultiDropProvenance:
    """Multiple columns with provenance policy."""

    def test_all_unknown_gets_unknown_sentinel(self, multi_column_train):
        enc = AmbiguityAwareEncoder(
            drop="first", handle_unknown="ignore", inverse_policy="provenance"
        )
        enc.fit(multi_column_train)

        X_unknown = np.array([["D", "W", "9"]])
        X_enc, prov = enc.transform(X_unknown)
        decoded = enc.inverse_transform(X_enc, provenance=prov)
        for j in range(3):
            assert decoded[0][j] == UNKNOWN_SENTINEL

    def test_all_dropped_recovers_originals(self, multi_column_train):
        enc = AmbiguityAwareEncoder(
            drop="first", handle_unknown="ignore", inverse_policy="provenance"
        )
        enc.fit(multi_column_train)

        X_dropped = np.array([["A", "X", "1"]])
        X_enc, prov = enc.transform(X_dropped)
        decoded = enc.inverse_transform(X_enc, provenance=prov)
        assert decoded[0][0] == "A"
        assert decoded[0][1] == "X"
        assert decoded[0][2] == "1"

    def test_mixed_row_provenance(self, multi_column_train):
        """Provenance distinguishes per-column within a row."""
        enc = AmbiguityAwareEncoder(
            drop="first", handle_unknown="ignore", inverse_policy="provenance"
        )
        enc.fit(multi_column_train)

        X_mixed = np.array([["A", "W", "2"]])  # dropped, unknown, active
        X_enc, prov = enc.transform(X_mixed)
        decoded = enc.inverse_transform(X_enc, provenance=prov)
        assert decoded[0][0] == "A"             # dropped → recovered
        assert decoded[0][1] == UNKNOWN_SENTINEL  # unknown
        assert decoded[0][2] == "2"             # active


class TestMultiDropStrict:
    """Multiple columns with strict policy."""

    def test_any_ambiguity_raises(self, multi_column_train):
        enc = AmbiguityAwareEncoder(
            drop="first", handle_unknown="ignore", inverse_policy="strict"
        )
        enc.fit(multi_column_train)

        X_unknown = np.array([["D", "W", "9"]])
        X_enc, prov = enc.transform(X_unknown)
        with pytest.raises(AmbiguousInverseError) as exc_info:
            enc.inverse_transform(X_enc, provenance=prov)
        assert exc_info.value.n_ambiguous == 3  # All 3 columns ambiguous


class TestExplicitDropArray:
    """Explicit drop array with multiple columns."""

    def test_explicit_drop_sentinel(self, multi_column_train):
        enc = AmbiguityAwareEncoder(
            drop=["B", "Y", "2"],
            handle_unknown="ignore",
            inverse_policy="sentinel",
        )
        enc.fit(multi_column_train)

        # Known dropped
        X_dropped = np.array([["B", "Y", "2"]])
        X_enc, prov = enc.transform(X_dropped)
        decoded = enc.inverse_transform(X_enc, provenance=prov)
        for j in range(3):
            assert decoded[0][j] == AMBIGUOUS_SENTINEL

        # Unknown
        X_unknown = np.array([["D", "W", "9"]])
        X_enc, prov = enc.transform(X_unknown)
        decoded = enc.inverse_transform(X_enc, provenance=prov)
        for j in range(3):
            assert decoded[0][j] == AMBIGUOUS_SENTINEL

    def test_explicit_drop_provenance(self, multi_column_train):
        enc = AmbiguityAwareEncoder(
            drop=["B", "Y", "2"],
            handle_unknown="ignore",
            inverse_policy="provenance",
        )
        enc.fit(multi_column_train)

        # Known dropped → recovered
        X_dropped = np.array([["B", "Y", "2"]])
        X_enc, prov = enc.transform(X_dropped)
        decoded = enc.inverse_transform(X_enc, provenance=prov)
        assert list(decoded[0]) == ["B", "Y", "2"]

        # Unknown → sentinel
        X_unknown = np.array([["D", "W", "9"]])
        X_enc, prov = enc.transform(X_unknown)
        decoded = enc.inverse_transform(X_enc, provenance=prov)
        for j in range(3):
            assert decoded[0][j] == UNKNOWN_SENTINEL


class TestMultiDropAmbiguityDetection:
    """Verify ambiguity detection counts across columns."""

    def test_per_feature_ambiguity_count(self, multi_column_train):
        enc = AmbiguityAwareEncoder(
            drop="first", handle_unknown="ignore", inverse_policy="sentinel"
        )
        enc.fit(multi_column_train)

        # 3 rows: 1 all-unknown, 1 all-active, 1 partial
        X = np.array([
            ["D", "W", "9"],   # all unknown
            ["B", "Y", "2"],   # all active
            ["A", "Y", "9"],   # col0=dropped, col1=active, col2=unknown
        ])
        X_enc, _ = enc.transform(X)
        counts = enc.detector_.count_ambiguities(X_enc)

        assert counts["ambiguous_cells"] == 5  # 3 + 0 + 2
        assert counts["ambiguous_rows"] == 2   # rows 0 and 2
        assert counts["per_feature"][0] == 2   # rows 0 and 2
        assert counts["per_feature"][1] == 1   # row 0 only
        assert counts["per_feature"][2] == 2   # rows 0 and 2
