"""
Shared test fixtures for the conformance suite.
"""

import pytest
import numpy as np
import pandas as pd
from cp2_contribution.ambiguity_encoder import AmbiguityAwareEncoder


# ---------------------------------------------------------------------------
# Training data fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def binary_train():
    """Binary feature training data."""
    return np.array([["cat"], ["dog"]])


@pytest.fixture
def multi_train():
    """Multi-category training data."""
    return np.array([["red"], ["blue"], ["green"], ["yellow"]])


@pytest.fixture
def multi_column_train():
    """Multi-column training data."""
    return np.array([
        ["A", "X", "1"],
        ["B", "Y", "2"],
        ["C", "Z", "3"],
    ])


@pytest.fixture
def binary_train_df():
    """Binary feature as DataFrame."""
    return pd.DataFrame({"animal": ["cat", "dog"]})


@pytest.fixture
def multi_column_train_df():
    """Multi-column as DataFrame."""
    return pd.DataFrame({
        "color": ["red", "blue", "green"],
        "size": ["S", "M", "L"],
    })


# ---------------------------------------------------------------------------
# Encoder fixtures (pre-fitted)
# ---------------------------------------------------------------------------

@pytest.fixture
def enc_binary_sentinel(binary_train):
    """Binary encoder with sentinel policy."""
    enc = AmbiguityAwareEncoder(
        drop="if_binary", handle_unknown="ignore", inverse_policy="sentinel"
    )
    enc.fit(binary_train)
    return enc


@pytest.fixture
def enc_binary_provenance(binary_train):
    """Binary encoder with provenance policy."""
    enc = AmbiguityAwareEncoder(
        drop="if_binary", handle_unknown="ignore", inverse_policy="provenance"
    )
    enc.fit(binary_train)
    return enc


@pytest.fixture
def enc_binary_strict(binary_train):
    """Binary encoder with strict policy."""
    enc = AmbiguityAwareEncoder(
        drop="if_binary", handle_unknown="ignore", inverse_policy="strict"
    )
    enc.fit(binary_train)
    return enc


@pytest.fixture
def enc_multi_first(multi_train):
    """Multi-category encoder with drop=first."""
    enc = AmbiguityAwareEncoder(
        drop="first", handle_unknown="ignore", inverse_policy="sentinel"
    )
    enc.fit(multi_train)
    return enc


@pytest.fixture
def enc_multi_column_first(multi_column_train):
    """Multi-column encoder with drop=first."""
    enc = AmbiguityAwareEncoder(
        drop="first", handle_unknown="ignore", inverse_policy="sentinel"
    )
    enc.fit(multi_column_train)
    return enc


@pytest.fixture(params=["sentinel", "provenance", "strict"])
def all_policies(request, binary_train):
    """Parametrize over all three policies."""
    enc = AmbiguityAwareEncoder(
        drop="if_binary", handle_unknown="ignore",
        inverse_policy=request.param,
    )
    enc.fit(binary_train)
    return enc, request.param
