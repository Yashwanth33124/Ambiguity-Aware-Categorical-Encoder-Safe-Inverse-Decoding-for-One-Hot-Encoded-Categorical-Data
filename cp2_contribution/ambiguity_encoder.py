"""
Ambiguity-Aware Encoder — Schema-Aware Wrapper
==================================================
Wraps scikit-learn's OneHotEncoder with full ambiguity detection,
transformation provenance recording, and configurable inverse-decoding
policies.

This is the central integration point of the CP2 contribution.

Usage
-----
    from cp2_contribution.ambiguity_encoder import AmbiguityAwareEncoder

    enc = AmbiguityAwareEncoder(drop="if_binary", handle_unknown="ignore",
                                 inverse_policy="sentinel")
    enc.fit(X_train)
    X_encoded, provenance = enc.transform(X_test)
    X_decoded = enc.inverse_transform(X_encoded, provenance=provenance)
"""

import pickle
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import OneHotEncoder
from typing import Optional, Union

from cp2_contribution.provenance import (
    ProvenanceRecord, EncodingOrigin, CellProvenance,
)
from cp2_contribution.ambiguity_detector import AmbiguityDetector
from cp2_contribution.inverse_policies import (
    InversePolicy, SentinelPolicy, ProvenancePolicy, StrictPolicy,
    get_policy, AMBIGUOUS_SENTINEL, UNKNOWN_SENTINEL,
)


class AmbiguityAwareEncoder:
    """
    Schema-aware one-hot encoder wrapper that resolves the ambiguity
    between dropped known categories and unknown categories.

    Parameters
    ----------
    drop : str, list, or None, default=None
        Drop strategy passed to OneHotEncoder.
    handle_unknown : str, default='error'
        How to handle unknown categories. One of 'error', 'ignore',
        'infrequent_if_exist'.
    sparse_output : bool, default=False
        Whether transform output should be sparse.
    inverse_policy : str or InversePolicy, default='sentinel'
        The ambiguity resolution policy for inverse_transform.
        One of 'sentinel', 'provenance', 'strict', or an InversePolicy instance.
    sentinel : str, default='<AMBIGUOUS>'
        Sentinel value used by the sentinel policy.
    dtype : type, default=np.float64
        Output dtype for encoded matrix.
    min_frequency : int or float, default=None
        Passed to OneHotEncoder.
    max_categories : int, default=None
        Passed to OneHotEncoder.

    Attributes
    ----------
    encoder_ : OneHotEncoder
        The fitted scikit-learn encoder.
    detector_ : AmbiguityDetector
        The ambiguity detector for the fitted encoder.
    schema_ : dict
        Schema information about the fitted encoder.
    """

    def __init__(
        self,
        drop=None,
        handle_unknown="error",
        sparse_output=False,
        inverse_policy="sentinel",
        sentinel=AMBIGUOUS_SENTINEL,
        dtype=np.float64,
        min_frequency=None,
        max_categories=None,
    ):
        self.drop = drop
        self.handle_unknown = handle_unknown
        self.sparse_output = sparse_output
        self.dtype = dtype
        self.min_frequency = min_frequency
        self.max_categories = max_categories
        self.sentinel = sentinel

        # Set inverse policy
        if isinstance(inverse_policy, str):
            if inverse_policy == "sentinel":
                self._policy = SentinelPolicy(sentinel=sentinel)
            elif inverse_policy == "provenance":
                self._policy = ProvenancePolicy()
            elif inverse_policy == "strict":
                self._policy = StrictPolicy()
            else:
                self._policy = get_policy(inverse_policy)
        elif isinstance(inverse_policy, InversePolicy):
            self._policy = inverse_policy
        else:
            raise TypeError(f"inverse_policy must be str or InversePolicy, "
                            f"got {type(inverse_policy)}")

        self.encoder_ = None
        self.detector_ = None
        self.schema_ = None

    def fit(self, X, y=None):
        """
        Fit the encoder on training data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data.
        y : ignored

        Returns
        -------
        self
        """
        X_array = self._validate_input(X)

        self.encoder_ = OneHotEncoder(
            drop=self.drop,
            handle_unknown=self.handle_unknown,
            sparse_output=self.sparse_output,
            dtype=self.dtype,
            min_frequency=self.min_frequency,
            max_categories=self.max_categories,
        )
        self.encoder_.fit(X_array)

        # Initialize detector first (needed by _build_schema for is_ambiguity_possible)
        self.detector_ = AmbiguityDetector(self.encoder_)

        # Build schema
        self._build_schema(X)

        return self

    def _build_schema(self, X):
        """Build schema metadata from the fitted encoder and original data."""
        categories = self.encoder_.categories_
        drop_idx = self.encoder_.drop_idx_

        feature_schemas = []
        for i, cats in enumerate(categories):
            dropped_val = None
            if drop_idx is not None and drop_idx[i] is not None:
                dropped_val = cats[drop_idx[i]]

            feature_schemas.append({
                "index": i,
                "categories": list(cats),
                "n_categories": len(cats),
                "dropped_value": dropped_val,
                "dropped_index": (int(drop_idx[i])
                                  if drop_idx is not None and drop_idx[i] is not None
                                  else None),
            })

        # Determine input column names
        if isinstance(X, pd.DataFrame):
            column_names = list(X.columns)
        else:
            column_names = [f"feature_{i}" for i in range(len(categories))]

        self.schema_ = {
            "n_features": len(categories),
            "column_names": column_names,
            "drop": self.drop,
            "handle_unknown": self.handle_unknown,
            "features": feature_schemas,
            "ambiguity_possible": (
                self.detector_.is_ambiguity_possible()
                if self.detector_ else False
            ),
        }

    def _validate_input(self, X):
        """Convert input to appropriate array format."""
        if isinstance(X, pd.DataFrame):
            return X.values
        return np.asarray(X)

    def transform(self, X):
        """
        Transform input data and generate provenance record.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Data to encode.

        Returns
        -------
        X_encoded : ndarray or sparse matrix
            The one-hot encoded data.
        provenance : ProvenanceRecord
            Provenance metadata for each cell.
        """
        self._check_fitted()
        X_array = self._validate_input(X)
        n_samples, n_features = X_array.shape

        # Perform the encoding
        X_encoded = self.encoder_.transform(X_array)

        # Build provenance record
        provenance = self._build_provenance(X_array, X_encoded)

        return X_encoded, provenance

    def _build_provenance(self, X_original, X_encoded):
        """
        Build a provenance record by comparing original input with encoded output.
        """
        n_samples, n_features = X_original.shape
        provenance = ProvenanceRecord.create(n_samples, n_features)

        categories = self.encoder_.categories_
        drop_idx = self.encoder_.drop_idx_

        for i in range(n_samples):
            for j in range(n_features):
                original_val = X_original[i, j]

                # Check for missing values
                if self._is_missing(original_val):
                    provenance.set_cell(
                        i, j,
                        origin=EncodingOrigin.MISSING_VALUE,
                        original_value=original_val,
                        is_ambiguous=False,
                    )
                    continue

                # Check if value is in known categories
                cats = categories[j]
                is_known = original_val in cats

                if is_known:
                    # Check if it's the dropped category
                    if (drop_idx is not None
                            and drop_idx[j] is not None
                            and cats[drop_idx[j]] == original_val):
                        provenance.set_cell(
                            i, j,
                            origin=EncodingOrigin.KNOWN_DROPPED,
                            original_value=original_val,
                            is_ambiguous=(self.handle_unknown == "ignore"),
                        )
                    else:
                        provenance.set_cell(
                            i, j,
                            origin=EncodingOrigin.KNOWN_ACTIVE,
                            original_value=original_val,
                            is_ambiguous=False,
                        )
                else:
                    # Unknown category
                    if self.handle_unknown == "ignore":
                        provenance.set_cell(
                            i, j,
                            origin=EncodingOrigin.UNKNOWN_IGNORED,
                            original_value=original_val,
                            is_ambiguous=(drop_idx is not None
                                          and drop_idx[j] is not None),
                        )
                    else:
                        # handle_unknown='error' would have raised in transform()
                        provenance.set_cell(
                            i, j,
                            origin=EncodingOrigin.UNKNOWN_IGNORED,
                            original_value=original_val,
                            is_ambiguous=False,
                        )

        return provenance

    def _is_missing(self, value):
        """Check if a value is missing (NaN, None, etc.)."""
        if value is None:
            return True
        try:
            return np.isnan(value)
        except (TypeError, ValueError):
            return False

    def inverse_transform(self, X_encoded, provenance=None):
        """
        Inverse-transform encoded data with ambiguity resolution.

        Parameters
        ----------
        X_encoded : array-like or sparse matrix
            Encoded data to decode.
        provenance : ProvenanceRecord, optional
            Provenance record from the encoding step. Required for
            ProvenancePolicy.

        Returns
        -------
        X_decoded : np.ndarray
            Decoded values with ambiguities resolved per the active policy.
        """
        self._check_fitted()

        # Get the naive scikit-learn decode
        decoded_naive = self.encoder_.inverse_transform(X_encoded)

        # Detect ambiguities
        ambiguity_mask = self.detector_.detect(X_encoded)

        # Apply policy
        resolved = self._policy.resolve(decoded_naive, ambiguity_mask, provenance)

        return resolved

    def fit_transform(self, X, y=None):
        """
        Fit and transform in one step.

        Returns
        -------
        X_encoded, provenance : tuple
        """
        self.fit(X, y)
        return self.transform(X)

    def get_ambiguity_report(self, X_encoded) -> str:
        """Generate a human-readable ambiguity report for encoded data."""
        self._check_fitted()
        return self.detector_.report(X_encoded)

    def get_schema(self) -> dict:
        """Return the schema information."""
        self._check_fitted()
        return self.schema_

    def set_policy(self, policy):
        """
        Change the inverse decoding policy.

        Parameters
        ----------
        policy : str or InversePolicy
        """
        if isinstance(policy, str):
            if policy == "sentinel":
                self._policy = SentinelPolicy(sentinel=self.sentinel)
            else:
                self._policy = get_policy(policy)
        elif isinstance(policy, InversePolicy):
            self._policy = policy
        else:
            raise TypeError(f"Expected str or InversePolicy, got {type(policy)}")

    @property
    def policy(self):
        """The active inverse decoding policy."""
        return self._policy

    @property
    def categories_(self):
        """Fitted categories (delegates to inner encoder)."""
        self._check_fitted()
        return self.encoder_.categories_

    @property
    def drop_idx_(self):
        """Drop indices (delegates to inner encoder)."""
        self._check_fitted()
        return self.encoder_.drop_idx_

    def _check_fitted(self):
        """Raise if the encoder hasn't been fitted."""
        if self.encoder_ is None:
            raise ValueError("This AmbiguityAwareEncoder instance is not fitted yet. "
                             "Call 'fit' first.")

    def __getstate__(self):
        """Support pickling for model persistence."""
        state = self.__dict__.copy()
        return state

    def __setstate__(self, state):
        """Support unpickling for model persistence."""
        self.__dict__.update(state)

    def __repr__(self):
        policy_name = self._policy.name if self._policy else "None"
        return (f"AmbiguityAwareEncoder(drop={self.drop!r}, "
                f"handle_unknown={self.handle_unknown!r}, "
                f"policy={policy_name})")
