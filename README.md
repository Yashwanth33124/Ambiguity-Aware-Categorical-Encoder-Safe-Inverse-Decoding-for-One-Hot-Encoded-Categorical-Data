# Ambiguity-Aware Categorical Encoder: Safe Inverse Decoding for One-Hot-Encoded Categorical Data

This capstone project addresses a scikit-learn `OneHotEncoder` ambiguity. With
category dropping and ignored unknown values, a dropped known category and an
unseen category can produce the same all-zero encoded vector. The inverse
decoder therefore cannot distinguish them and may silently return the wrong
category.

The project provides reproducible reference evidence, ambiguity detection, and
three inverse-decoding policies:

- **Sentinel Policy**: replaces an ambiguous decode with an explicit sentinel.
- **Provenance Policy**: preserves the decoded result while recording certainty
  or ambiguity metadata.
- **Strict Policy**: raises an error instead of guessing an ambiguous value.

It also includes a Streamlit dashboard for reviewing the evidence and comparing
the policy outcomes, along with acceptance tests for binary collisions,
multiple dropped categories, sparse/dense matrices, pandas/NumPy inputs,
persistence, and round-trip behavior.

## Two-Semester Capstone Project (CP1 + CP2)

### Problem Statement

When scikit-learn's `OneHotEncoder` combines category dropping (`drop`) with ignored unknowns
(`handle_unknown='ignore'`), an all-zero encoded vector can represent **either** the dropped
known category **or** an unseen/unknown category. During `inverse_transform`, this ambiguity
causes silent misclassification — the decoder always returns the dropped category label, even
when the original value was unknown.

**Evidence:** [scikit-learn issue #34549](https://github.com/scikit-learn/scikit-learn/issues/34549)

---

## Project Structure

```
CAPSTONE/
├── README.md                        # This file
├── requirements.txt                 # Pinned dependencies
├── setup.py                         # Package installation
├── pyproject.toml                   # Build configuration
│
├── cp1_reference/                   # CP1: Reference reproduction
│   ├── __init__.py
│   ├── bug_reproduction.py          # Reproduce issue #34549
│   ├── behavior_harness.py          # Systematic behavior across drop modes
│   ├── reproducible_baseline.py      # Seeded matrix and independent oracle
│   └── reference_report.py          # Generate CP1 Markdown + JSON evidence
│
├── cp2_contribution/                # CP2: Differentiating contribution
│   ├── __init__.py
│   ├── ambiguity_encoder.py         # Schema-aware encoder wrapper
│   ├── provenance.py                # Transformation provenance record
│   ├── ambiguity_detector.py        # Ambiguity detection engine
│   ├── inverse_policies.py          # Sentinel, provenance, strict policies
│   ├── policy_comparison.py         # Compare policy outcomes
│   └── diagnostic_report.py         # Generate CP2 diagnostic report
│
├── tests/                           # O5: Independent acceptance tests
│   ├── __init__.py
│   ├── conftest.py                  # Shared fixtures
│   ├── test_binary_collision.py     # Unknown colliding with dropped binary
│   ├── test_multi_drop.py           # Multiple dropped categories
│   ├── test_sparse_dense.py         # Sparse and dense matrices
│   ├── test_pandas_numpy.py         # Pandas/NumPy with missing values
│   ├── test_persistence.py          # Model persistence + inverse decode
│   ├── test_round_trip.py           # Unambiguous round-trip preservation
│   └── test_conformance.py          # Full conformance suite
│
├── reports/                         # Generated reports directory
│   ├── cp1_gate1_dossier.md          # Versioned CP1 scope and approval baseline
│   └── .gitkeep
│
└── demo/                            # Final demonstration
    ├── __init__.py
    └── full_demonstration.py        # Complete integrated demo
```

---

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Install the project in editable mode
pip install -e .

# Run CP1: Reproduce the reference behavior
python -m cp1_reference.bug_reproduction
python -m cp1_reference.behavior_harness
python -m cp1_reference.reference_report

# Run the local CP1 review dashboard
streamlit run demo/app.py

# Run CP2: Ambiguity-aware encoder
python -m cp2_contribution.policy_comparison
python -m cp2_contribution.diagnostic_report

# Run all tests
pytest tests/ -v --tb=short

# Run the full demonstration
python -m demo.full_demonstration
```

---

## Semester Deliverables

### CP1 — Reference Reproduction
- Version-pinned scikit-learn harness
- Systematic reproduction of fit → transform → inverse_transform
- Coverage of all `drop` modes: `None`, `'first'`, `'if_binary'`, explicit array
- Coverage of `handle_unknown` modes: `'error'`, `'ignore'`, `'infrequent_if_exist'`, and `'warn'`
- Independent oracle, condition-wise error evidence, resource profile, and six KPI baselines
- Gate 1 dossier with source map, requirements, ADR, risk register, data/system cards, and approval record
- Streamlit page for Gate 1 evidence and the executable Gate 2 matrix
- Documented evidence of the ambiguity bug

The CP1 reference baseline is pinned to scikit-learn 1.6.1. Run
`python -m cp1_reference.reference_report` to regenerate
`reports/cp1_reference_report.md` and `reports/cp1_baseline.json`.
The dossier remains a **candidate baseline pending stakeholder and reviewer
sign-off**; generating evidence does not approve Gate 1.

### CP2 — Differentiating Contribution
- **Sentinel Policy**: Returns a distinct sentinel value (e.g., `"<AMBIGUOUS>"`) instead of the dropped category
- **Provenance Side-Channel**: Attaches metadata recording whether each decoded value is certain or ambiguous
- **Strict Rejection**: Raises an error when ambiguous inverse decoding is attempted
- All policies preserve unambiguous round trips
- Comparative analysis of policy trade-offs

---

## Acceptance Criteria (O5)

| Test Scenario | Description |
|---|---|
| Binary collision | Unknown value colliding with a dropped binary category |
| Multi-drop | Multiple dropped categories across columns |
| Sparse/Dense | Both sparse and dense encoded matrices |
| Pandas/NumPy | Both input types including missing values |
| Persistence | Pickle/joblib save → load → inverse decode |
| Round-trip | Unambiguous values always decode correctly |

---

## License

Academic capstone project — not for production redistribution.
