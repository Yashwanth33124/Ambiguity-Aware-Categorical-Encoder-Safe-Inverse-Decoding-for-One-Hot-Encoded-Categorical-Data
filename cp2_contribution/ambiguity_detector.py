"""
Ambiguity Detector
====================
Analyzes encoded matrices to detect rows where an all-zero pattern
could represent either a dropped known category or an unknown category.

This module works independently of the provenance record and can be used
to analyze raw encoded output from scikit-learn's OneHotEncoder.
"""

import numpy as np
from scipy import sparse
from typing import Optional


class AmbiguityDetector:
    """
    Detects ambiguous rows in one-hot encoded matrices.

    An encoded row is ambiguous when:
    1. The encoder was configured with a drop strategy (drop is not None)
    2. The encoder was configured with handle_unknown='ignore'
    3. The encoded row for a feature has all zeros (among the kept columns)

    In this situation, the all-zero pattern is identical whether the original
    value was the dropped category or an unknown category.
    """

    def __init__(self, encoder):
        """
        Initialize with a fitted OneHotEncoder.

        Parameters
        ----------
        encoder : sklearn.preprocessing.OneHotEncoder
            A fitted encoder to analyze.
        """
        self.encoder = encoder
        self._validate_encoder()

    def _validate_encoder(self):
        """Verify the encoder is fitted and extract metadata."""
        if not hasattr(self.encoder, 'categories_'):
            raise ValueError("Encoder must be fitted before ambiguity detection")

        self.n_features = len(self.encoder.categories_)
        self.drop_idx = self.encoder.drop_idx_
        self.has_drop = self.drop_idx is not None
        self.handle_unknown = self.encoder.handle_unknown

        # Compute column ranges for each feature in the encoded output
        self._compute_feature_ranges()

    def _compute_feature_ranges(self):
        """Compute the column index ranges for each original feature."""
        self.feature_ranges = []
        col = 0
        for i, cats in enumerate(self.encoder.categories_):
            n_cats = len(cats)
            if self.has_drop and self.drop_idx[i] is not None:
                n_cols = n_cats - 1  # One column dropped
            else:
                n_cols = n_cats
            self.feature_ranges.append((col, col + n_cols))
            col += n_cols
        self.n_encoded_cols = col

    def is_ambiguity_possible(self) -> bool:
        """
        Check if the encoder configuration can produce ambiguous rows.

        Returns True only when both drop and handle_unknown='ignore' are set.
        """
        if not self.has_drop:
            return False
        if self.handle_unknown != "ignore":
            return False
        # Check that at least one feature actually drops a category
        for i in range(self.n_features):
            if self.drop_idx[i] is not None:
                return True
        return False

    def detect(self, X_encoded) -> np.ndarray:
        """
        Detect ambiguous cells in an encoded matrix.

        Parameters
        ----------
        X_encoded : array-like or sparse matrix
            The encoded output from transform(). Shape (n_samples, n_encoded_cols).

        Returns
        -------
        ambiguity_mask : np.ndarray of shape (n_samples, n_features)
            Boolean mask where True indicates an ambiguous cell (the all-zero
            pattern for a feature that has a drop column).
        """
        if sparse.issparse(X_encoded):
            X_dense = X_encoded.toarray()
        else:
            X_dense = np.asarray(X_encoded)

        n_samples = X_dense.shape[0]
        ambiguity_mask = np.zeros((n_samples, self.n_features), dtype=bool)

        if not self.is_ambiguity_possible():
            return ambiguity_mask

        for feat_idx in range(self.n_features):
            if self.drop_idx[feat_idx] is None:
                continue  # No drop for this feature

            start, end = self.feature_ranges[feat_idx]
            feature_cols = X_dense[:, start:end]

            # All-zero rows for this feature are ambiguous
            all_zero = np.all(feature_cols == 0, axis=1)
            ambiguity_mask[:, feat_idx] = all_zero

        return ambiguity_mask

    def detect_rows(self, X_encoded) -> np.ndarray:
        """
        Return a 1D boolean mask indicating which rows have any ambiguity.

        Parameters
        ----------
        X_encoded : array-like or sparse matrix

        Returns
        -------
        row_mask : np.ndarray of shape (n_samples,)
        """
        cell_mask = self.detect(X_encoded)
        return np.any(cell_mask, axis=1)

    def count_ambiguities(self, X_encoded) -> dict:
        """
        Count ambiguities in the encoded matrix.

        Returns
        -------
        dict with keys:
            - total_cells: total cells analyzed
            - ambiguous_cells: number of ambiguous cells
            - ambiguous_rows: number of rows with at least one ambiguity
            - per_feature: list of ambiguous counts per feature
        """
        cell_mask = self.detect(X_encoded)
        n_samples = cell_mask.shape[0]

        return {
            "total_cells": n_samples * self.n_features,
            "ambiguous_cells": int(np.sum(cell_mask)),
            "ambiguous_rows": int(np.sum(np.any(cell_mask, axis=1))),
            "per_feature": [int(np.sum(cell_mask[:, i]))
                            for i in range(self.n_features)],
        }

    def report(self, X_encoded) -> str:
        """Generate a human-readable ambiguity report."""
        counts = self.count_ambiguities(X_encoded)
        lines = [
            "Ambiguity Detection Report",
            "=" * 40,
            f"Configuration: drop={self.encoder.drop}, "
            f"handle_unknown={self.handle_unknown}",
            f"Ambiguity possible: {self.is_ambiguity_possible()}",
            f"",
            f"Total cells:     {counts['total_cells']}",
            f"Ambiguous cells: {counts['ambiguous_cells']}",
            f"Ambiguous rows:  {counts['ambiguous_rows']}",
            f"",
            "Per-feature breakdown:",
        ]
        for i, cnt in enumerate(counts["per_feature"]):
            cats = list(self.encoder.categories_[i])
            drop_val = (cats[self.drop_idx[i]]
                        if self.drop_idx[i] is not None else "N/A")
            lines.append(f"  Feature {i}: {cnt} ambiguous "
                         f"(dropped: {drop_val!r})")
        return "\n".join(lines)
