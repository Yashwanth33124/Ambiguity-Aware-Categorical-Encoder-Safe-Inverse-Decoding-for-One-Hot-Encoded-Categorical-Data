"""
Transformation Provenance Record
==================================
Records metadata about each transformation step so that inverse_transform
can distinguish between dropped known categories and unknown categories.

This module provides the ProvenanceRecord class which stores per-row,
per-feature information about the encoding origin.
"""

from enum import Enum
from dataclasses import dataclass, field
from typing import Optional
import numpy as np


class EncodingOrigin(Enum):
    """Classification of how a value was encoded."""
    KNOWN_ACTIVE = "known_active"       # Matched a non-dropped category
    KNOWN_DROPPED = "known_dropped"     # Matched the dropped category
    UNKNOWN_IGNORED = "unknown_ignored" # Was unknown and handle_unknown='ignore'
    MISSING_VALUE = "missing_value"     # Was NaN/None


@dataclass
class CellProvenance:
    """Provenance information for a single cell (one feature, one sample)."""
    origin: EncodingOrigin
    original_value: Optional[object] = None
    decoded_value: Optional[object] = None
    feature_index: int = 0
    is_ambiguous: bool = False

    def __repr__(self):
        return (f"CellProvenance(origin={self.origin.value}, "
                f"original={self.original_value!r}, "
                f"ambiguous={self.is_ambiguous})")


@dataclass
class ProvenanceRecord:
    """
    Complete provenance record for a transform operation.

    Stores per-sample, per-feature provenance metadata that enables
    the inverse decoder to resolve ambiguities.
    """
    n_samples: int = 0
    n_features: int = 0
    cells: list = field(default_factory=list)  # 2D list of CellProvenance

    @classmethod
    def create(cls, n_samples: int, n_features: int):
        """Create an empty provenance record with the given dimensions."""
        record = cls(n_samples=n_samples, n_features=n_features)
        record.cells = [
            [CellProvenance(origin=EncodingOrigin.KNOWN_ACTIVE, feature_index=j)
             for j in range(n_features)]
            for _ in range(n_samples)
        ]
        return record

    def set_cell(self, sample_idx: int, feature_idx: int, origin: EncodingOrigin,
                 original_value=None, is_ambiguous=False):
        """Set the provenance for a specific cell."""
        cell = self.cells[sample_idx][feature_idx]
        cell.origin = origin
        cell.original_value = original_value
        cell.is_ambiguous = is_ambiguous

    def get_cell(self, sample_idx: int, feature_idx: int) -> CellProvenance:
        """Get the provenance for a specific cell."""
        return self.cells[sample_idx][feature_idx]

    def get_ambiguous_mask(self) -> np.ndarray:
        """Return a boolean mask of ambiguous cells (n_samples × n_features)."""
        mask = np.zeros((self.n_samples, self.n_features), dtype=bool)
        for i in range(self.n_samples):
            for j in range(self.n_features):
                mask[i, j] = self.cells[i][j].is_ambiguous
        return mask

    def get_origin_matrix(self) -> np.ndarray:
        """Return a matrix of EncodingOrigin values."""
        matrix = np.empty((self.n_samples, self.n_features), dtype=object)
        for i in range(self.n_samples):
            for j in range(self.n_features):
                matrix[i, j] = self.cells[i][j].origin
        return matrix

    def summary(self) -> dict:
        """Return a summary of the provenance record."""
        origins = {}
        ambiguous_count = 0
        for i in range(self.n_samples):
            for j in range(self.n_features):
                cell = self.cells[i][j]
                key = cell.origin.value
                origins[key] = origins.get(key, 0) + 1
                if cell.is_ambiguous:
                    ambiguous_count += 1

        return {
            "n_samples": self.n_samples,
            "n_features": self.n_features,
            "total_cells": self.n_samples * self.n_features,
            "origins": origins,
            "ambiguous_cells": ambiguous_count,
        }

    def __repr__(self):
        s = self.summary()
        return (f"ProvenanceRecord({s['n_samples']}×{s['n_features']}, "
                f"ambiguous={s['ambiguous_cells']})")
