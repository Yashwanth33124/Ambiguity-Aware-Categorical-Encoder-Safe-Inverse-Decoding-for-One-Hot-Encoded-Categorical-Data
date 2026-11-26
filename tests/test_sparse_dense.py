"""
Test: Sparse and dense encoded matrices
==========================================
O5 acceptance criterion: Verify that ambiguity detection and inverse
policies work correctly for both sparse and dense encoder output.
"""

import numpy as np
import pytest
from scipy import sparse

from cp2_contribution.ambiguity_encoder import AmbiguityAwareEncoder
from cp2_contribution.inverse_policies import AMBIGUOUS_SENTINEL, UNKNOWN_SENTINEL


class TestSparseOutput:
    """Test with sparse_output=True."""

    @pytest.fixture
    def enc_sparse(self):
        enc = AmbiguityAwareEncoder(
            drop="first",
            handle_unknown="ignore",
            sparse_output=True,
            inverse_policy="sentinel",
        )
        enc.fit(np.array([["A"], ["B"], ["C"]]))
        return enc

    def test_transform_returns_sparse(self, enc_sparse):
        """Transform output should be a sparse matrix."""
        X = np.array([["A"]])
        X_enc, prov = enc_sparse.transform(X)
        assert sparse.issparse(X_enc), "Expected sparse output"

    def test_sparse_ambiguity_detection(self, enc_sparse):
        """Ambiguity detection should work with sparse matrices."""
        X_unknown = np.array([["D"]])
        X_enc, prov = enc_sparse.transform(X_unknown)
        assert sparse.issparse(X_enc)
        mask = enc_sparse.detector_.detect(X_enc)
        assert mask[0, 0] == True

    def test_sparse_sentinel_policy(self, enc_sparse):
        """Sentinel policy should work with sparse input to inverse_transform."""
        X_unknown = np.array([["D"]])
        X_enc, prov = enc_sparse.transform(X_unknown)
        decoded = enc_sparse.inverse_transform(X_enc, provenance=prov)
        assert decoded[0][0] == AMBIGUOUS_SENTINEL

    def test_sparse_known_roundtrip(self, enc_sparse):
        """Known active values should roundtrip through sparse encoding."""
        X = np.array([["B"]])
        X_enc, prov = enc_sparse.transform(X)
        decoded = enc_sparse.inverse_transform(X_enc, provenance=prov)
        assert decoded[0][0] == "B"

    def test_sparse_provenance_policy(self):
        """Provenance policy should work with sparse matrices."""
        enc = AmbiguityAwareEncoder(
            drop="first", handle_unknown="ignore",
            sparse_output=True, inverse_policy="provenance",
        )
        enc.fit(np.array([["A"], ["B"], ["C"]]))

        X_unknown = np.array([["D"]])
        X_enc, prov = enc.transform(X_unknown)
        decoded = enc.inverse_transform(X_enc, provenance=prov)
        assert decoded[0][0] == UNKNOWN_SENTINEL

        X_dropped = np.array([["A"]])
        X_enc, prov = enc.transform(X_dropped)
        decoded = enc.inverse_transform(X_enc, provenance=prov)
        assert decoded[0][0] == "A"


class TestDenseOutput:
    """Test with sparse_output=False."""

    @pytest.fixture
    def enc_dense(self):
        enc = AmbiguityAwareEncoder(
            drop="first",
            handle_unknown="ignore",
            sparse_output=False,
            inverse_policy="sentinel",
        )
        enc.fit(np.array([["A"], ["B"], ["C"]]))
        return enc

    def test_transform_returns_dense(self, enc_dense):
        """Transform output should be a dense array."""
        X = np.array([["A"]])
        X_enc, prov = enc_dense.transform(X)
        assert isinstance(X_enc, np.ndarray), "Expected dense output"

    def test_dense_ambiguity_detection(self, enc_dense):
        """Ambiguity detection should work with dense matrices."""
        X_unknown = np.array([["D"]])
        X_enc, prov = enc_dense.transform(X_unknown)
        mask = enc_dense.detector_.detect(X_enc)
        assert mask[0, 0] == True

    def test_dense_sentinel_policy(self, enc_dense):
        """Sentinel policy should work with dense input."""
        X_unknown = np.array([["D"]])
        X_enc, prov = enc_dense.transform(X_unknown)
        decoded = enc_dense.inverse_transform(X_enc, provenance=prov)
        assert decoded[0][0] == AMBIGUOUS_SENTINEL


class TestSparseVsDenseConsistency:
    """Verify sparse and dense produce identical ambiguity results."""

    @pytest.fixture
    def train_data(self):
        return np.array([["A", "X"], ["B", "Y"], ["C", "Z"]])

    @pytest.fixture
    def test_data(self):
        return np.array([
            ["A", "Y"],   # dropped, active
            ["D", "W"],   # unknown, unknown
            ["B", "Y"],   # active, active
        ])

    def test_same_ambiguity_mask(self, train_data, test_data):
        """Sparse and dense should detect the same ambiguities."""
        enc_sparse = AmbiguityAwareEncoder(
            drop="first", handle_unknown="ignore",
            sparse_output=True, inverse_policy="sentinel",
        )
        enc_dense = AmbiguityAwareEncoder(
            drop="first", handle_unknown="ignore",
            sparse_output=False, inverse_policy="sentinel",
        )
        enc_sparse.fit(train_data)
        enc_dense.fit(train_data)

        X_enc_sp, _ = enc_sparse.transform(test_data)
        X_enc_dn, _ = enc_dense.transform(test_data)

        mask_sp = enc_sparse.detector_.detect(X_enc_sp)
        mask_dn = enc_dense.detector_.detect(X_enc_dn)

        np.testing.assert_array_equal(mask_sp, mask_dn)

    def test_same_decoded_output(self, train_data, test_data):
        """Sparse and dense should produce identical decoded output."""
        enc_sparse = AmbiguityAwareEncoder(
            drop="first", handle_unknown="ignore",
            sparse_output=True, inverse_policy="sentinel",
        )
        enc_dense = AmbiguityAwareEncoder(
            drop="first", handle_unknown="ignore",
            sparse_output=False, inverse_policy="sentinel",
        )
        enc_sparse.fit(train_data)
        enc_dense.fit(train_data)

        X_enc_sp, prov_sp = enc_sparse.transform(test_data)
        X_enc_dn, prov_dn = enc_dense.transform(test_data)

        dec_sp = enc_sparse.inverse_transform(X_enc_sp, provenance=prov_sp)
        dec_dn = enc_dense.inverse_transform(X_enc_dn, provenance=prov_dn)

        np.testing.assert_array_equal(dec_sp, dec_dn)
