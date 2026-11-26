"""
Inverse Decoding Policies
===========================
Three explicit ambiguity policies for inverse_transform:

1. **SentinelPolicy**: Returns a configurable sentinel value for ambiguous cells.
2. **ProvenancePolicy**: Uses the provenance record to return the true original value.
3. **StrictPolicy**: Raises an error when ambiguity is detected.

All policies preserve unambiguous round-trip fidelity.
"""

from abc import ABC, abstractmethod
from typing import Optional
import numpy as np

from cp2_contribution.provenance import ProvenanceRecord, EncodingOrigin


# ---------------------------------------------------------------------------
# Sentinel constants
# ---------------------------------------------------------------------------

AMBIGUOUS_SENTINEL = "<AMBIGUOUS>"
UNKNOWN_SENTINEL = "<UNKNOWN>"


# ---------------------------------------------------------------------------
# Base policy
# ---------------------------------------------------------------------------

class InversePolicy(ABC):
    """
    Abstract base class for inverse decoding ambiguity policies.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable policy name."""
        ...

    @abstractmethod
    def resolve(self, decoded: np.ndarray, ambiguity_mask: np.ndarray,
                provenance: Optional[ProvenanceRecord] = None) -> np.ndarray:
        """
        Resolve ambiguous cells in a decoded matrix.

        Parameters
        ----------
        decoded : np.ndarray of shape (n_samples, n_features)
            The naively decoded values from scikit-learn's inverse_transform.
        ambiguity_mask : np.ndarray of shape (n_samples, n_features)
            Boolean mask where True = ambiguous cell.
        provenance : ProvenanceRecord, optional
            The provenance record from the encoding step.

        Returns
        -------
        resolved : np.ndarray of shape (n_samples, n_features)
            The decoded values with ambiguities resolved per policy.
        """
        ...


# ---------------------------------------------------------------------------
# Policy 1: Sentinel
# ---------------------------------------------------------------------------

class SentinelPolicy(InversePolicy):
    """
    Replaces ambiguous decoded values with a configurable sentinel string.

    This policy is safe for pipelines: it never raises an error and makes
    ambiguity visible in the output data.

    Parameters
    ----------
    sentinel : str, default="<AMBIGUOUS>"
        The value to insert for ambiguous cells.
    """

    def __init__(self, sentinel: str = AMBIGUOUS_SENTINEL):
        self.sentinel = sentinel

    @property
    def name(self) -> str:
        return f"Sentinel('{self.sentinel}')"

    def resolve(self, decoded: np.ndarray, ambiguity_mask: np.ndarray,
                provenance: Optional[ProvenanceRecord] = None) -> np.ndarray:
        resolved = decoded.copy().astype(object)
        resolved[ambiguity_mask] = self.sentinel
        return resolved


# ---------------------------------------------------------------------------
# Policy 2: Provenance
# ---------------------------------------------------------------------------

class ProvenancePolicy(InversePolicy):
    """
    Uses the provenance record to return the true original value for
    ambiguous cells. If the original was unknown, returns a sentinel.

    Requires a valid ProvenanceRecord from the encoding step.

    Parameters
    ----------
    unknown_sentinel : str, default="<UNKNOWN>"
        Value to return when provenance shows the original was unknown.
    """

    def __init__(self, unknown_sentinel: str = UNKNOWN_SENTINEL):
        self.unknown_sentinel = unknown_sentinel

    @property
    def name(self) -> str:
        return "Provenance"

    def resolve(self, decoded: np.ndarray, ambiguity_mask: np.ndarray,
                provenance: Optional[ProvenanceRecord] = None) -> np.ndarray:
        if provenance is None:
            raise ValueError(
                "ProvenancePolicy requires a ProvenanceRecord. "
                "Use AmbiguityAwareEncoder.transform() to generate one."
            )

        resolved = decoded.copy().astype(object)
        n_samples, n_features = decoded.shape

        for i in range(n_samples):
            for j in range(n_features):
                if ambiguity_mask[i, j]:
                    cell = provenance.get_cell(i, j)
                    if cell.origin == EncodingOrigin.KNOWN_DROPPED:
                        # The original value was truly the dropped category
                        resolved[i, j] = cell.original_value
                    elif cell.origin == EncodingOrigin.UNKNOWN_IGNORED:
                        # The original value was unknown
                        resolved[i, j] = self.unknown_sentinel
                    elif cell.origin == EncodingOrigin.MISSING_VALUE:
                        resolved[i, j] = None
                    else:
                        # Should not happen for ambiguous cells
                        resolved[i, j] = self.unknown_sentinel

        return resolved


# ---------------------------------------------------------------------------
# Policy 3: Strict
# ---------------------------------------------------------------------------

class AmbiguousInverseError(ValueError):
    """Raised when strict policy encounters an ambiguous inverse decode."""

    def __init__(self, n_ambiguous: int, ambiguity_mask: np.ndarray):
        self.n_ambiguous = n_ambiguous
        self.ambiguity_mask = ambiguity_mask
        positions = list(zip(*np.where(ambiguity_mask)))
        pos_str = ", ".join(f"({r},{c})" for r, c in positions[:10])
        if len(positions) > 10:
            pos_str += f" ... and {len(positions) - 10} more"
        super().__init__(
            f"Ambiguous inverse decoding detected in {n_ambiguous} cell(s) "
            f"at positions: {pos_str}. "
            f"Use SentinelPolicy or ProvenancePolicy to handle gracefully."
        )


class StrictPolicy(InversePolicy):
    """
    Raises AmbiguousInverseError when any ambiguous cell is detected.

    This policy is appropriate for safety-critical pipelines where
    silent corruption is unacceptable.
    """

    @property
    def name(self) -> str:
        return "Strict"

    def resolve(self, decoded: np.ndarray, ambiguity_mask: np.ndarray,
                provenance: Optional[ProvenanceRecord] = None) -> np.ndarray:
        n_ambiguous = int(np.sum(ambiguity_mask))
        if n_ambiguous > 0:
            raise AmbiguousInverseError(n_ambiguous, ambiguity_mask)
        return decoded.copy()


# ---------------------------------------------------------------------------
# Policy registry
# ---------------------------------------------------------------------------

AVAILABLE_POLICIES = {
    "sentinel": SentinelPolicy,
    "provenance": ProvenancePolicy,
    "strict": StrictPolicy,
}


def get_policy(name: str, **kwargs) -> InversePolicy:
    """
    Get an inverse policy by name.

    Parameters
    ----------
    name : str
        One of 'sentinel', 'provenance', 'strict'.
    **kwargs
        Passed to the policy constructor.
    """
    if name not in AVAILABLE_POLICIES:
        raise ValueError(
            f"Unknown policy '{name}'. Available: {list(AVAILABLE_POLICIES.keys())}"
        )
    return AVAILABLE_POLICIES[name](**kwargs)
