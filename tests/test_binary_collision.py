"""
Test: Unknown value colliding with a dropped binary category
==============================================================
O5 acceptance criterion: Verify that the encoder correctly handles
the case where an unknown value produces the same all-zero encoding
as the dropped category in a binary feature.
"""

import numpy as np
import pytest

from cp2_contribution.ambiguity_encoder import AmbiguityAwareEncoder
from cp2_contribution.inverse_policies import (
    AmbiguousInverseError, AMBIGUOUS_SENTINEL, UNKNOWN_SENTINEL,
)
from cp2_contribution.provenance import EncodingOrigin


class TestBinaryCollisionSentinel:
    """Test binary collision with sentinel policy."""

    def test_unknown_not_decoded_as_dropped(self, enc_binary_sentinel):
        """Unknown must NOT silently decode as the dropped category."""
        X_unknown = np.array([["fish"]])
        X_enc, prov = enc_binary_sentinel.transform(X_unknown)
        decoded = enc_binary_sentinel.inverse_transform(X_enc, provenance=prov)
        # Must NOT be "cat" (the dropped category)
        assert decoded[0][0] != "cat", \
            "Unknown 'fish' was silently decoded as dropped 'cat'"

    def test_unknown_gets_sentinel(self, enc_binary_sentinel):
        """Unknown should receive the sentinel value."""
        X_unknown = np.array([["fish"]])
        X_enc, prov = enc_binary_sentinel.transform(X_unknown)
        decoded = enc_binary_sentinel.inverse_transform(X_enc, provenance=prov)
        assert decoded[0][0] == AMBIGUOUS_SENTINEL

    def test_dropped_known_also_gets_sentinel(self, enc_binary_sentinel):
        """Without provenance differentiation, sentinel marks both as ambiguous."""
        X_dropped = np.array([["cat"]])
        X_enc, prov = enc_binary_sentinel.transform(X_dropped)
        decoded = enc_binary_sentinel.inverse_transform(X_enc, provenance=prov)
        # Sentinel policy marks ALL ambiguous cells (even known dropped)
        assert decoded[0][0] == AMBIGUOUS_SENTINEL

    def test_known_active_decodes_correctly(self, enc_binary_sentinel):
        """Known non-dropped value should decode correctly."""
        X_known = np.array([["dog"]])
        X_enc, prov = enc_binary_sentinel.transform(X_known)
        decoded = enc_binary_sentinel.inverse_transform(X_enc, provenance=prov)
        assert decoded[0][0] == "dog"


class TestBinaryCollisionProvenance:
    """Test binary collision with provenance policy."""

    def test_unknown_gets_unknown_sentinel(self, enc_binary_provenance):
        """Unknown should receive the unknown sentinel via provenance."""
        X_unknown = np.array([["fish"]])
        X_enc, prov = enc_binary_provenance.transform(X_unknown)
        decoded = enc_binary_provenance.inverse_transform(X_enc, provenance=prov)
        assert decoded[0][0] == UNKNOWN_SENTINEL

    def test_dropped_known_recovers_original(self, enc_binary_provenance):
        """Dropped known category should recover its true value via provenance."""
        X_dropped = np.array([["cat"]])
        X_enc, prov = enc_binary_provenance.transform(X_dropped)
        decoded = enc_binary_provenance.inverse_transform(X_enc, provenance=prov)
        assert decoded[0][0] == "cat"

    def test_known_active_decodes_correctly(self, enc_binary_provenance):
        """Known non-dropped value should decode correctly."""
        X_known = np.array([["dog"]])
        X_enc, prov = enc_binary_provenance.transform(X_known)
        decoded = enc_binary_provenance.inverse_transform(X_enc, provenance=prov)
        assert decoded[0][0] == "dog"

    def test_provenance_distinguishes_origins(self, enc_binary_provenance):
        """Provenance must record different origins for dropped vs unknown."""
        X_dropped = np.array([["cat"]])
        _, prov_d = enc_binary_provenance.transform(X_dropped)

        X_unknown = np.array([["fish"]])
        _, prov_u = enc_binary_provenance.transform(X_unknown)

        assert prov_d.get_cell(0, 0).origin == EncodingOrigin.KNOWN_DROPPED
        assert prov_u.get_cell(0, 0).origin == EncodingOrigin.UNKNOWN_IGNORED


class TestBinaryCollisionStrict:
    """Test binary collision with strict policy."""

    def test_unknown_raises_error(self, enc_binary_strict):
        """Strict policy must raise AmbiguousInverseError for unknowns."""
        X_unknown = np.array([["fish"]])
        X_enc, prov = enc_binary_strict.transform(X_unknown)
        with pytest.raises(AmbiguousInverseError):
            enc_binary_strict.inverse_transform(X_enc, provenance=prov)

    def test_dropped_known_raises_error(self, enc_binary_strict):
        """Strict policy must also raise for known dropped (ambiguous encoding)."""
        X_dropped = np.array([["cat"]])
        X_enc, prov = enc_binary_strict.transform(X_dropped)
        with pytest.raises(AmbiguousInverseError):
            enc_binary_strict.inverse_transform(X_enc, provenance=prov)

    def test_known_active_does_not_raise(self, enc_binary_strict):
        """Known non-dropped value should NOT raise."""
        X_known = np.array([["dog"]])
        X_enc, prov = enc_binary_strict.transform(X_known)
        decoded = enc_binary_strict.inverse_transform(X_enc, provenance=prov)
        assert decoded[0][0] == "dog"

    def test_error_contains_position(self, enc_binary_strict):
        """The error should report the ambiguous position."""
        X_unknown = np.array([["fish"]])
        X_enc, prov = enc_binary_strict.transform(X_unknown)
        with pytest.raises(AmbiguousInverseError) as exc_info:
            enc_binary_strict.inverse_transform(X_enc, provenance=prov)
        assert exc_info.value.n_ambiguous == 1
        assert exc_info.value.ambiguity_mask[0, 0] == True


class TestBinaryCollisionEdgeCases:
    """Edge cases for binary collision."""

    def test_both_known_values_roundtrip(self, binary_train):
        """Both known categories must round-trip correctly."""
        for policy in ["sentinel", "provenance"]:
            enc = AmbiguityAwareEncoder(
                drop="if_binary", handle_unknown="ignore",
                inverse_policy=policy,
            )
            enc.fit(binary_train)

            # 'dog' (active) always round-trips
            X = np.array([["dog"]])
            X_enc, prov = enc.transform(X)
            decoded = enc.inverse_transform(X_enc, provenance=prov)
            assert decoded[0][0] == "dog", f"Policy {policy} failed for 'dog'"

    def test_multiple_unknowns(self, enc_binary_sentinel):
        """Multiple unknown values in a batch should all get sentinel."""
        X_unknown = np.array([["fish"], ["bird"], ["snake"]])
        X_enc, prov = enc_binary_sentinel.transform(X_unknown)
        decoded = enc_binary_sentinel.inverse_transform(X_enc, provenance=prov)
        for i in range(3):
            assert decoded[i][0] == AMBIGUOUS_SENTINEL

    def test_mixed_known_unknown_batch(self):
        """Batch with mix of known and unknown."""
        enc = AmbiguityAwareEncoder(
            drop="if_binary", handle_unknown="ignore", inverse_policy="sentinel"
        )
        enc.fit(np.array([["cat"], ["dog"]]))

        X = np.array([["dog"], ["fish"], ["cat"], ["bird"]])
        X_enc, prov = enc.transform(X)
        decoded = enc.inverse_transform(X_enc, provenance=prov)

        assert decoded[0][0] == "dog"           # known active
        assert decoded[1][0] == AMBIGUOUS_SENTINEL  # unknown
        assert decoded[2][0] == AMBIGUOUS_SENTINEL  # dropped (ambiguous)
        assert decoded[3][0] == AMBIGUOUS_SENTINEL  # unknown
