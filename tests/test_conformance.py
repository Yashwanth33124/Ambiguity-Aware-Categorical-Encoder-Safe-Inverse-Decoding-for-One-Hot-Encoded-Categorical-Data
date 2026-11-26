"""
Test: Full conformance suite
===============================
Comprehensive conformance tests that integrate all acceptance criteria
into a single suite, covering the complete system behavior.
"""

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from cp2_contribution.ambiguity_encoder import AmbiguityAwareEncoder
from cp2_contribution.ambiguity_detector import AmbiguityDetector
from cp2_contribution.provenance import ProvenanceRecord, EncodingOrigin
from cp2_contribution.inverse_policies import (
    SentinelPolicy, ProvenancePolicy, StrictPolicy,
    AmbiguousInverseError, AMBIGUOUS_SENTINEL, UNKNOWN_SENTINEL,
    get_policy, AVAILABLE_POLICIES,
)


# ============================================================================
# Section 1: Encoder initialization and fitting
# ============================================================================

class TestEncoderInitialization:
    """Test encoder initialization and configuration."""

    def test_default_initialization(self):
        enc = AmbiguityAwareEncoder()
        assert enc.drop is None
        assert enc.handle_unknown == "error"
        assert enc.sparse_output is False

    def test_custom_initialization(self):
        enc = AmbiguityAwareEncoder(
            drop="first",
            handle_unknown="ignore",
            sparse_output=True,
            inverse_policy="strict",
            sentinel="<CUSTOM>",
        )
        assert enc.drop == "first"
        assert enc.handle_unknown == "ignore"
        assert enc.sparse_output is True
        assert enc.sentinel == "<CUSTOM>"

    def test_policy_object_initialization(self):
        policy = SentinelPolicy(sentinel="<TEST>")
        enc = AmbiguityAwareEncoder(inverse_policy=policy)
        assert enc.policy.name == "Sentinel('<TEST>')"

    def test_invalid_policy_raises(self):
        with pytest.raises(ValueError):
            AmbiguityAwareEncoder(inverse_policy="invalid_policy")

    def test_unfitted_raises(self):
        enc = AmbiguityAwareEncoder()
        with pytest.raises(ValueError, match="not fitted"):
            enc.transform(np.array([["A"]]))


class TestEncoderFitting:
    """Test fit behavior."""

    def test_fit_stores_categories(self):
        enc = AmbiguityAwareEncoder(drop="first", handle_unknown="ignore")
        enc.fit(np.array([["A"], ["B"], ["C"]]))
        assert len(enc.categories_) == 1
        assert list(enc.categories_[0]) == ["A", "B", "C"]

    def test_fit_returns_self(self):
        enc = AmbiguityAwareEncoder()
        result = enc.fit(np.array([["A"], ["B"]]))
        assert result is enc

    def test_fit_transform_returns_tuple(self):
        enc = AmbiguityAwareEncoder(drop="first", handle_unknown="ignore")
        result = enc.fit_transform(np.array([["A"], ["B"], ["C"]]))
        assert isinstance(result, tuple)
        assert len(result) == 2


# ============================================================================
# Section 2: Schema validation
# ============================================================================

class TestSchema:
    """Test schema metadata."""

    def test_schema_structure(self):
        enc = AmbiguityAwareEncoder(drop="first", handle_unknown="ignore")
        enc.fit(np.array([["A", "X"], ["B", "Y"]]))
        schema = enc.get_schema()

        assert "n_features" in schema
        assert "column_names" in schema
        assert "features" in schema
        assert "ambiguity_possible" in schema
        assert schema["n_features"] == 2
        assert schema["ambiguity_possible"] is True

    def test_schema_no_ambiguity(self):
        enc = AmbiguityAwareEncoder(drop=None, handle_unknown="ignore")
        enc.fit(np.array([["A"], ["B"]]))
        schema = enc.get_schema()
        assert schema["ambiguity_possible"] is False

    def test_schema_feature_details(self):
        enc = AmbiguityAwareEncoder(drop="first", handle_unknown="ignore")
        enc.fit(np.array([["A"], ["B"], ["C"]]))
        feat = enc.get_schema()["features"][0]
        assert feat["categories"] == ["A", "B", "C"]
        assert feat["dropped_value"] == "A"
        assert feat["dropped_index"] == 0


# ============================================================================
# Section 3: Ambiguity detector
# ============================================================================

class TestDetector:
    """Test the standalone ambiguity detector."""

    def test_no_ambiguity_without_drop(self):
        from sklearn.preprocessing import OneHotEncoder
        enc = OneHotEncoder(drop=None, handle_unknown="ignore", sparse_output=False)
        enc.fit(np.array([["A"], ["B"]]))
        detector = AmbiguityDetector(enc)
        assert detector.is_ambiguity_possible() is False

    def test_no_ambiguity_with_error(self):
        from sklearn.preprocessing import OneHotEncoder
        enc = OneHotEncoder(drop="first", handle_unknown="error", sparse_output=False)
        enc.fit(np.array([["A"], ["B"]]))
        detector = AmbiguityDetector(enc)
        assert detector.is_ambiguity_possible() is False

    def test_ambiguity_with_drop_ignore(self):
        from sklearn.preprocessing import OneHotEncoder
        enc = OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)
        enc.fit(np.array([["A"], ["B"]]))
        detector = AmbiguityDetector(enc)
        assert detector.is_ambiguity_possible() is True

    def test_detect_returns_correct_shape(self):
        from sklearn.preprocessing import OneHotEncoder
        enc = OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)
        enc.fit(np.array([["A", "X"], ["B", "Y"], ["C", "Z"]]))
        detector = AmbiguityDetector(enc)

        X_enc = enc.transform(np.array([["D", "W"], ["B", "Y"]]))
        mask = detector.detect(X_enc)
        assert mask.shape == (2, 2)
        assert mask[0, 0] == True   # unknown
        assert mask[0, 1] == True   # unknown
        assert mask[1, 0] == False  # active
        assert mask[1, 1] == False  # active

    def test_report_generation(self):
        from sklearn.preprocessing import OneHotEncoder
        enc = OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)
        enc.fit(np.array([["A"], ["B"]]))
        detector = AmbiguityDetector(enc)
        X_enc = enc.transform(np.array([["C"]]))
        report = detector.report(X_enc)
        assert "Ambiguity" in report


# ============================================================================
# Section 4: Provenance record
# ============================================================================

class TestProvenance:
    """Test provenance record functionality."""

    def test_provenance_creation(self):
        prov = ProvenanceRecord.create(3, 2)
        assert prov.n_samples == 3
        assert prov.n_features == 2
        assert len(prov.cells) == 3
        assert len(prov.cells[0]) == 2

    def test_provenance_set_get(self):
        prov = ProvenanceRecord.create(1, 1)
        prov.set_cell(0, 0, EncodingOrigin.UNKNOWN_IGNORED,
                      original_value="test", is_ambiguous=True)
        cell = prov.get_cell(0, 0)
        assert cell.origin == EncodingOrigin.UNKNOWN_IGNORED
        assert cell.original_value == "test"
        assert cell.is_ambiguous is True

    def test_ambiguous_mask(self):
        prov = ProvenanceRecord.create(2, 2)
        prov.set_cell(0, 1, EncodingOrigin.UNKNOWN_IGNORED, is_ambiguous=True)
        prov.set_cell(1, 0, EncodingOrigin.KNOWN_DROPPED, is_ambiguous=True)
        mask = prov.get_ambiguous_mask()
        assert mask[0, 0] == False
        assert mask[0, 1] == True
        assert mask[1, 0] == True
        assert mask[1, 1] == False

    def test_summary(self):
        prov = ProvenanceRecord.create(2, 2)
        prov.set_cell(0, 0, EncodingOrigin.UNKNOWN_IGNORED, is_ambiguous=True)
        summary = prov.summary()
        assert summary["total_cells"] == 4
        assert summary["ambiguous_cells"] == 1


# ============================================================================
# Section 5: Policy registry
# ============================================================================

class TestPolicyRegistry:
    """Test the policy factory."""

    def test_available_policies(self):
        assert "sentinel" in AVAILABLE_POLICIES
        assert "provenance" in AVAILABLE_POLICIES
        assert "strict" in AVAILABLE_POLICIES

    def test_get_policy(self):
        p = get_policy("sentinel", sentinel="<TEST>")
        assert isinstance(p, SentinelPolicy)
        assert p.sentinel == "<TEST>"

    def test_invalid_policy(self):
        with pytest.raises(ValueError):
            get_policy("nonexistent")


# ============================================================================
# Section 6: Integration — end-to-end
# ============================================================================

class TestEndToEnd:
    """End-to-end integration tests."""

    def test_complete_workflow(self):
        """Test the full fit → transform → inverse_transform workflow."""
        X_train = np.array([["A", "X"], ["B", "Y"], ["C", "Z"]])
        X_test = np.array([
            ["A", "Y"],   # dropped + active
            ["B", "X"],   # active + dropped
            ["D", "W"],   # unknown + unknown
            ["C", "Z"],   # active + active
        ])

        enc = AmbiguityAwareEncoder(
            drop="first", handle_unknown="ignore", inverse_policy="provenance"
        )
        enc.fit(X_train)

        # Verify schema
        schema = enc.get_schema()
        assert schema["ambiguity_possible"] is True

        # Transform
        X_enc, prov = enc.transform(X_test)
        assert prov.n_samples == 4
        assert prov.n_features == 2

        # Verify provenance origins
        assert prov.get_cell(0, 0).origin == EncodingOrigin.KNOWN_DROPPED
        assert prov.get_cell(0, 1).origin == EncodingOrigin.KNOWN_ACTIVE
        assert prov.get_cell(2, 0).origin == EncodingOrigin.UNKNOWN_IGNORED
        assert prov.get_cell(2, 1).origin == EncodingOrigin.UNKNOWN_IGNORED
        assert prov.get_cell(3, 0).origin == EncodingOrigin.KNOWN_ACTIVE

        # Inverse transform
        decoded = enc.inverse_transform(X_enc, provenance=prov)
        assert decoded[0][0] == "A"             # recovered dropped
        assert decoded[0][1] == "Y"             # active
        assert decoded[1][0] == "B"             # active
        assert decoded[1][1] == "X"             # recovered dropped
        assert decoded[2][0] == UNKNOWN_SENTINEL  # unknown
        assert decoded[2][1] == UNKNOWN_SENTINEL  # unknown
        assert decoded[3][0] == "C"             # active
        assert decoded[3][1] == "Z"             # active

    def test_policy_switching(self):
        """Test changing policies on a fitted encoder."""
        enc = AmbiguityAwareEncoder(
            drop="if_binary", handle_unknown="ignore", inverse_policy="sentinel"
        )
        enc.fit(np.array([["A"], ["B"]]))

        X = np.array([["C"]])
        X_enc, prov = enc.transform(X)

        # Sentinel
        dec = enc.inverse_transform(X_enc, provenance=prov)
        assert dec[0][0] == AMBIGUOUS_SENTINEL

        # Switch to provenance
        enc.set_policy("provenance")
        dec = enc.inverse_transform(X_enc, provenance=prov)
        assert dec[0][0] == UNKNOWN_SENTINEL

        # Switch to strict
        enc.set_policy("strict")
        with pytest.raises(AmbiguousInverseError):
            enc.inverse_transform(X_enc, provenance=prov)

    def test_ambiguity_report_generation(self):
        """Test the integrated ambiguity report."""
        enc = AmbiguityAwareEncoder(
            drop="first", handle_unknown="ignore", inverse_policy="sentinel"
        )
        enc.fit(np.array([["A"], ["B"], ["C"]]))

        X_enc, _ = enc.transform(np.array([["D"], ["B"]]))
        report = enc.get_ambiguity_report(X_enc)
        assert "Ambiguity" in report
        assert "1" in report  # 1 ambiguous row

    def test_repr(self):
        enc = AmbiguityAwareEncoder(
            drop="first", handle_unknown="ignore", inverse_policy="sentinel"
        )
        r = repr(enc)
        assert "AmbiguityAwareEncoder" in r
        assert "Sentinel" in r
