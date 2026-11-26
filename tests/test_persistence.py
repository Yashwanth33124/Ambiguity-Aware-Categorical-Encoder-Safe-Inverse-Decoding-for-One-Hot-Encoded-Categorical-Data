"""
Test: Model persistence followed by inverse decoding
=======================================================
O5 acceptance criterion: Verify that a fitted AmbiguityAwareEncoder
can be pickled/joblib-saved, reloaded, and produce correct inverse
decoding with ambiguity resolution.
"""

import os
import pickle
import tempfile
import numpy as np
import pytest

from cp2_contribution.ambiguity_encoder import AmbiguityAwareEncoder
from cp2_contribution.inverse_policies import AMBIGUOUS_SENTINEL, UNKNOWN_SENTINEL


class TestPicklePersistence:
    """Test pickle-based model persistence."""

    def test_pickle_roundtrip(self, tmp_path):
        """Encoder should survive pickle save/load."""
        enc = AmbiguityAwareEncoder(
            drop="if_binary", handle_unknown="ignore", inverse_policy="sentinel"
        )
        enc.fit(np.array([["cat"], ["dog"]]))

        # Save
        path = tmp_path / "encoder.pkl"
        with open(path, "wb") as f:
            pickle.dump(enc, f)

        # Load
        with open(path, "rb") as f:
            enc_loaded = pickle.load(f)

        # Verify functionality
        X_unknown = np.array([["fish"]])
        X_enc, prov = enc_loaded.transform(X_unknown)
        decoded = enc_loaded.inverse_transform(X_enc, provenance=prov)
        assert decoded[0][0] == AMBIGUOUS_SENTINEL

    def test_pickle_preserves_policy(self, tmp_path):
        """Loaded encoder should use the same policy."""
        for policy in ["sentinel", "provenance", "strict"]:
            enc = AmbiguityAwareEncoder(
                drop="if_binary", handle_unknown="ignore",
                inverse_policy=policy,
            )
            enc.fit(np.array([["cat"], ["dog"]]))

            path = tmp_path / f"encoder_{policy}.pkl"
            with open(path, "wb") as f:
                pickle.dump(enc, f)
            with open(path, "rb") as f:
                enc_loaded = pickle.load(f)

            assert enc_loaded.policy.name == enc.policy.name

    def test_pickle_preserves_schema(self, tmp_path):
        """Loaded encoder should have the same schema."""
        enc = AmbiguityAwareEncoder(
            drop="first", handle_unknown="ignore", inverse_policy="sentinel"
        )
        enc.fit(np.array([["A", "X"], ["B", "Y"], ["C", "Z"]]))

        path = tmp_path / "encoder_schema.pkl"
        with open(path, "wb") as f:
            pickle.dump(enc, f)
        with open(path, "rb") as f:
            enc_loaded = pickle.load(f)

        assert enc_loaded.get_schema() == enc.get_schema()

    def test_pickle_known_roundtrip_after_load(self, tmp_path):
        """Known values should round-trip after loading from pickle."""
        enc = AmbiguityAwareEncoder(
            drop="first", handle_unknown="ignore", inverse_policy="provenance"
        )
        X_train = np.array([["A"], ["B"], ["C"]])
        enc.fit(X_train)

        path = tmp_path / "encoder.pkl"
        with open(path, "wb") as f:
            pickle.dump(enc, f)
        with open(path, "rb") as f:
            enc_loaded = pickle.load(f)

        # Active value round-trip
        X = np.array([["B"]])
        X_enc, prov = enc_loaded.transform(X)
        decoded = enc_loaded.inverse_transform(X_enc, provenance=prov)
        assert decoded[0][0] == "B"

        # Dropped value recovered by provenance
        X_d = np.array([["A"]])
        X_enc, prov = enc_loaded.transform(X_d)
        decoded = enc_loaded.inverse_transform(X_enc, provenance=prov)
        assert decoded[0][0] == "A"


class TestJoblibPersistence:
    """Test joblib-based model persistence."""

    def test_joblib_roundtrip(self, tmp_path):
        """Encoder should survive joblib save/load."""
        try:
            import joblib
        except ImportError:
            pytest.skip("joblib not installed")

        enc = AmbiguityAwareEncoder(
            drop="if_binary", handle_unknown="ignore", inverse_policy="sentinel"
        )
        enc.fit(np.array([["cat"], ["dog"]]))

        path = tmp_path / "encoder.joblib"
        joblib.dump(enc, path)
        enc_loaded = joblib.load(path)

        # Test known
        X_known = np.array([["dog"]])
        X_enc, prov = enc_loaded.transform(X_known)
        decoded = enc_loaded.inverse_transform(X_enc, provenance=prov)
        assert decoded[0][0] == "dog"

        # Test unknown
        X_unknown = np.array([["fish"]])
        X_enc, prov = enc_loaded.transform(X_unknown)
        decoded = enc_loaded.inverse_transform(X_enc, provenance=prov)
        assert decoded[0][0] == AMBIGUOUS_SENTINEL

    def test_joblib_provenance_after_load(self, tmp_path):
        """Provenance policy should work after joblib load."""
        try:
            import joblib
        except ImportError:
            pytest.skip("joblib not installed")

        enc = AmbiguityAwareEncoder(
            drop="first", handle_unknown="ignore", inverse_policy="provenance"
        )
        enc.fit(np.array([["A"], ["B"], ["C"]]))

        path = tmp_path / "encoder_prov.joblib"
        joblib.dump(enc, path)
        enc_loaded = joblib.load(path)

        # Dropped → recovered
        X_d = np.array([["A"]])
        X_enc, prov = enc_loaded.transform(X_d)
        decoded = enc_loaded.inverse_transform(X_enc, provenance=prov)
        assert decoded[0][0] == "A"

        # Unknown → sentinel
        X_u = np.array([["D"]])
        X_enc, prov = enc_loaded.transform(X_u)
        decoded = enc_loaded.inverse_transform(X_enc, provenance=prov)
        assert decoded[0][0] == UNKNOWN_SENTINEL


class TestPersistenceEdgeCases:
    """Edge cases for persistence."""

    def test_change_policy_after_load(self, tmp_path):
        """Should be able to change policy after loading."""
        enc = AmbiguityAwareEncoder(
            drop="if_binary", handle_unknown="ignore", inverse_policy="sentinel"
        )
        enc.fit(np.array([["cat"], ["dog"]]))

        path = tmp_path / "encoder.pkl"
        with open(path, "wb") as f:
            pickle.dump(enc, f)
        with open(path, "rb") as f:
            enc_loaded = pickle.load(f)

        # Change to strict
        enc_loaded.set_policy("strict")
        assert enc_loaded.policy.name == "Strict"

        X_unknown = np.array([["fish"]])
        X_enc, prov = enc_loaded.transform(X_unknown)
        from cp2_contribution.inverse_policies import AmbiguousInverseError
        with pytest.raises(AmbiguousInverseError):
            enc_loaded.inverse_transform(X_enc, provenance=prov)

    def test_multiple_save_load_cycles(self, tmp_path):
        """Encoder should survive multiple save/load cycles."""
        enc = AmbiguityAwareEncoder(
            drop="first", handle_unknown="ignore", inverse_policy="sentinel"
        )
        enc.fit(np.array([["A"], ["B"], ["C"]]))

        for i in range(3):
            path = tmp_path / f"encoder_cycle_{i}.pkl"
            with open(path, "wb") as f:
                pickle.dump(enc, f)
            with open(path, "rb") as f:
                enc = pickle.load(f)

        # Should still work
        X_enc, prov = enc.transform(np.array([["D"]]))
        decoded = enc.inverse_transform(X_enc, provenance=prov)
        assert decoded[0][0] == AMBIGUOUS_SENTINEL
