# CP1 Reference Baseline

**Baseline:** CP1-baseline-1.0.1  
**Generated (UTC):** 2026-11-02T15:49:00.916785+00:00  
**Seed:** `20261102`  
**Runtime:** Python 3.11.15; scikit-learn 1.6.1; NumPy 1.26.4; pandas 2.2.3; SciPy 1.14.1

## Six requested KPI baselines

| KPI | Measured value | Sample count | Failed conditions | Definition |
|---|---:|---:|---:|---|
| Unknown Category Misdecode Rate | 100.0000% | 18 | 14 | Unknown cells decoded exactly as the expected dropped known label under handle_unknown='ignore', among transformable unknown cells with a dropped category. |
| Known Category Round Trip Accuracy | 100.0000% | 304 | 0 | Known, non-grouped category cells decoded to their original input labels. |
| Ambiguity Detection Recall | 100.0000% | 36 | 0 | Oracle-ambiguous cells flagged by the existing detector, evaluated for handle_unknown='ignore'. |
| False Ambiguity Rate | 0.0000% | 84 | 0 | Oracle-unambiguous cells incorrectly flagged by the existing detector, evaluated for handle_unknown='ignore'. |
| Memory Consumption | 361538 bytes | 96 | 42 | Peak traced Python allocation while running the complete matrix; excludes native allocations and process RSS. |
| Execution Time | 0.701566 seconds | 96 | 42 | Wall-clock time for all planned matrix conditions. |

Rate KPI numerators and denominators:

- Unknown Category Misdecode Rate: 18 / 18.
- Known Category Round Trip Accuracy: 304 / 304.
- Ambiguity Detection Recall: 36 / 36.
- False Ambiguity Rate: 0 / 84.

Unknown-category misdecode is evaluated only for `handle_unknown='ignore'` with an active dropped category. Known round-trip scoring excludes categories deliberately grouped as infrequent. Failed-condition counts are tied to the input-label oracle or the documented encoder contract.

## Additional run summary

- Condition coverage: 96 / 96.
- Documented unknown-policy conformance: 74 / 128 (57.8125%).

## Resource profile

- Matrix runtime: 0.701566 seconds.
- Peak traced Python allocations: 361538 bytes.
- Scope: tracemalloc Python allocations; excludes native NumPy/SciPy/scikit-learn allocations and process RSS.

## scikit-learn 1.6.1 `warn` investigation

`OneHotEncoder` documents `handle_unknown='warn'` as warning and proceeding as `infrequent_if_exist`. The pinned 1.6.1 source changes the local transform policy at `sklearn/preprocessing/_encoders.py` around line 1035, but its infrequent-mapping helper only marks unknown values valid when `self.handle_unknown == 'infrequent_if_exist'` (around line 437). `inverse_transform` then tests zero blocks and raises for no-drop conditions or returns a dropped category. The eight inverse exceptions are verified scikit-learn behavior that violates the documented policy, not harness expected-result errors. No third-party implementation was modified.

- Observed documented-contract mismatches: 42.
- `warn` inverse-transform exceptions: 8.
- Unexpected harness/runtime exceptions: 0.

## Failure log

- Expected `handle_unknown='error'` transform rejections: 24.
- Documented-contract mismatches: 42.
- Unexpected harness/runtime failures: 0.

| Condition | Expected output | Actual output / error | Cause |
|---|---|---|---|
| binary\|drop=first\|unknown=ignore\|sparse=False | [None] | ['cat'] | Observed scikit-learn output differs from the documented unknown-category result. |
| binary\|drop=first\|unknown=ignore\|sparse=True | [None] | ['cat'] | Observed scikit-learn output differs from the documented unknown-category result. |
| binary\|drop=first\|unknown=infrequent_if_exist\|sparse=False | [None] | ['cat'] | Observed scikit-learn output differs from the documented unknown-category result. |
| binary\|drop=first\|unknown=infrequent_if_exist\|sparse=True | [None] | ['cat'] | Observed scikit-learn output differs from the documented unknown-category result. |
| binary\|drop=first\|unknown=warn\|sparse=False | [None] | ['cat'] | Observed scikit-learn output differs from the documented unknown-category result. |
| binary\|drop=first\|unknown=warn\|sparse=True | [None] | ['cat'] | Observed scikit-learn output differs from the documented unknown-category result. |
| binary\|drop=if_binary\|unknown=ignore\|sparse=False | [None] | ['cat'] | Observed scikit-learn output differs from the documented unknown-category result. |
| binary\|drop=if_binary\|unknown=ignore\|sparse=True | [None] | ['cat'] | Observed scikit-learn output differs from the documented unknown-category result. |
| binary\|drop=if_binary\|unknown=infrequent_if_exist\|sparse=False | [None] | ['cat'] | Observed scikit-learn output differs from the documented unknown-category result. |
| binary\|drop=if_binary\|unknown=infrequent_if_exist\|sparse=True | [None] | ['cat'] | Observed scikit-learn output differs from the documented unknown-category result. |
| binary\|drop=if_binary\|unknown=warn\|sparse=False | [None] | ['cat'] | Observed scikit-learn output differs from the documented unknown-category result. |
| binary\|drop=if_binary\|unknown=warn\|sparse=True | [None] | ['cat'] | Observed scikit-learn output differs from the documented unknown-category result. |
| binary\|drop=explicit\|unknown=ignore\|sparse=False | [None] | ['cat'] | Observed scikit-learn output differs from the documented unknown-category result. |
| binary\|drop=explicit\|unknown=ignore\|sparse=True | [None] | ['cat'] | Observed scikit-learn output differs from the documented unknown-category result. |
| binary\|drop=explicit\|unknown=infrequent_if_exist\|sparse=False | [None] | ['cat'] | Observed scikit-learn output differs from the documented unknown-category result. |
| binary\|drop=explicit\|unknown=infrequent_if_exist\|sparse=True | [None] | ['cat'] | Observed scikit-learn output differs from the documented unknown-category result. |
| binary\|drop=explicit\|unknown=warn\|sparse=False | [None] | ['cat'] | Observed scikit-learn output differs from the documented unknown-category result. |
| binary\|drop=explicit\|unknown=warn\|sparse=True | [None] | ['cat'] | Observed scikit-learn output differs from the documented unknown-category result. |
| multi_category\|drop=None\|unknown=warn\|sparse=False | ['infrequent_sklearn'] | ValueError: Samples [0] can not be inverted when drop=None and handle_unknown='error' because they contain all zeros | scikit-learn 1.6.1 handle_unknown='warn' behavior contradicts its documented infrequent_if_exist behavior |
| multi_category\|drop=None\|unknown=warn\|sparse=True | ['infrequent_sklearn'] | ValueError: Samples [0] can not be inverted when drop=None and handle_unknown='error' because they contain all zeros | scikit-learn 1.6.1 handle_unknown='warn' behavior contradicts its documented infrequent_if_exist behavior |
| multi_category\|drop=first\|unknown=ignore\|sparse=False | [None] | ['alpha'] | Observed scikit-learn output differs from the documented unknown-category result. |
| multi_category\|drop=first\|unknown=ignore\|sparse=True | [None] | ['alpha'] | Observed scikit-learn output differs from the documented unknown-category result. |
| multi_category\|drop=first\|unknown=warn\|sparse=False | ['infrequent_sklearn'] | ['alpha'] | Observed scikit-learn output differs from the documented unknown-category result. |
| multi_category\|drop=first\|unknown=warn\|sparse=True | ['infrequent_sklearn'] | ['alpha'] | Observed scikit-learn output differs from the documented unknown-category result. |
| multi_category\|drop=if_binary\|unknown=warn\|sparse=False | ['infrequent_sklearn'] | ValueError: shape mismatch: value array of shape (1,3) could not be broadcast to indexing result of shape (1,) | scikit-learn 1.6.1 handle_unknown='warn' behavior contradicts its documented infrequent_if_exist behavior |
| multi_category\|drop=if_binary\|unknown=warn\|sparse=True | ['infrequent_sklearn'] | ValueError: shape mismatch: value array of shape (1,3) could not be broadcast to indexing result of shape (1,) | scikit-learn 1.6.1 handle_unknown='warn' behavior contradicts its documented infrequent_if_exist behavior |
| multi_category\|drop=explicit\|unknown=ignore\|sparse=False | [None] | ['alpha'] | Observed scikit-learn output differs from the documented unknown-category result. |
| multi_category\|drop=explicit\|unknown=ignore\|sparse=True | [None] | ['alpha'] | Observed scikit-learn output differs from the documented unknown-category result. |
| multi_category\|drop=explicit\|unknown=warn\|sparse=False | ['infrequent_sklearn'] | ['alpha'] | Observed scikit-learn output differs from the documented unknown-category result. |
| multi_category\|drop=explicit\|unknown=warn\|sparse=True | ['infrequent_sklearn'] | ['alpha'] | Observed scikit-learn output differs from the documented unknown-category result. |
| multi_column\|drop=None\|unknown=warn\|sparse=False | ['infrequent_sklearn', 'infrequent_sklearn'] | ValueError: Samples [0] can not be inverted when drop=None and handle_unknown='error' because they contain all zeros | scikit-learn 1.6.1 handle_unknown='warn' behavior contradicts its documented infrequent_if_exist behavior |
| multi_column\|drop=None\|unknown=warn\|sparse=True | ['infrequent_sklearn', 'infrequent_sklearn'] | ValueError: Samples [0] can not be inverted when drop=None and handle_unknown='error' because they contain all zeros | scikit-learn 1.6.1 handle_unknown='warn' behavior contradicts its documented infrequent_if_exist behavior |
| multi_column\|drop=first\|unknown=ignore\|sparse=False | [None, None] | ['blue', 'L'] | Observed scikit-learn output differs from the documented unknown-category result. |
| multi_column\|drop=first\|unknown=ignore\|sparse=True | [None, None] | ['blue', 'L'] | Observed scikit-learn output differs from the documented unknown-category result. |
| multi_column\|drop=first\|unknown=warn\|sparse=False | ['infrequent_sklearn', 'infrequent_sklearn'] | ['blue', 'M'] | Observed scikit-learn output differs from the documented unknown-category result. |
| multi_column\|drop=first\|unknown=warn\|sparse=True | ['infrequent_sklearn', 'infrequent_sklearn'] | ['blue', 'M'] | Observed scikit-learn output differs from the documented unknown-category result. |
| multi_column\|drop=if_binary\|unknown=warn\|sparse=False | ['infrequent_sklearn', 'infrequent_sklearn'] | ValueError: shape mismatch: value array of shape (1,3) could not be broadcast to indexing result of shape (1,) | scikit-learn 1.6.1 handle_unknown='warn' behavior contradicts its documented infrequent_if_exist behavior |
| multi_column\|drop=if_binary\|unknown=warn\|sparse=True | ['infrequent_sklearn', 'infrequent_sklearn'] | ValueError: shape mismatch: value array of shape (1,3) could not be broadcast to indexing result of shape (1,) | scikit-learn 1.6.1 handle_unknown='warn' behavior contradicts its documented infrequent_if_exist behavior |
| multi_column\|drop=explicit\|unknown=ignore\|sparse=False | [None, None] | ['blue', 'M'] | Observed scikit-learn output differs from the documented unknown-category result. |
| multi_column\|drop=explicit\|unknown=ignore\|sparse=True | [None, None] | ['blue', 'M'] | Observed scikit-learn output differs from the documented unknown-category result. |
| multi_column\|drop=explicit\|unknown=warn\|sparse=False | ['infrequent_sklearn', 'infrequent_sklearn'] | ['blue', 'M'] | Observed scikit-learn output differs from the documented unknown-category result. |
| multi_column\|drop=explicit\|unknown=warn\|sparse=True | ['infrequent_sklearn', 'infrequent_sklearn'] | ['blue', 'M'] | Observed scikit-learn output differs from the documented unknown-category result. |

## Condition-wise evidence

Each row is one independently executed dataset × drop strategy × unknown policy × output-density condition. The JSON file retains original inputs, expected versus actual outputs, encoded matrices, warnings, errors, and status.

| Condition | Fit | Known round trip | Unknown transform | Expected unknown output | Actual inverse output | Status |
|---|---:|---:|---|---|---|---|
| binary\|drop=None\|unknown=error\|sparse=False | True | 2/2 | expected_error | ['ValueError during transform'] | — | expected_transform_rejection |
| binary\|drop=None\|unknown=error\|sparse=True | True | 2/2 | expected_error | ['ValueError during transform'] | — | expected_transform_rejection |
| binary\|drop=None\|unknown=ignore\|sparse=False | True | 2/2 | encoded | [None] | [None] | contract_conformant |
| binary\|drop=None\|unknown=ignore\|sparse=True | True | 2/2 | encoded | [None] | [None] | contract_conformant |
| binary\|drop=None\|unknown=infrequent_if_exist\|sparse=False | True | 2/2 | encoded | [None] | [None] | contract_conformant |
| binary\|drop=None\|unknown=infrequent_if_exist\|sparse=True | True | 2/2 | encoded | [None] | [None] | contract_conformant |
| binary\|drop=None\|unknown=warn\|sparse=False | True | 2/2 | encoded | [None] | [None] | contract_conformant |
| binary\|drop=None\|unknown=warn\|sparse=True | True | 2/2 | encoded | [None] | [None] | contract_conformant |
| binary\|drop=first\|unknown=error\|sparse=False | True | 2/2 | expected_error | ['ValueError during transform'] | — | expected_transform_rejection |
| binary\|drop=first\|unknown=error\|sparse=True | True | 2/2 | expected_error | ['ValueError during transform'] | — | expected_transform_rejection |
| binary\|drop=first\|unknown=ignore\|sparse=False | True | 2/2 | encoded | [None] | ['cat'] | documented_contract_mismatch |
| binary\|drop=first\|unknown=ignore\|sparse=True | True | 2/2 | encoded | [None] | ['cat'] | documented_contract_mismatch |
| binary\|drop=first\|unknown=infrequent_if_exist\|sparse=False | True | 2/2 | encoded | [None] | ['cat'] | documented_contract_mismatch |
| binary\|drop=first\|unknown=infrequent_if_exist\|sparse=True | True | 2/2 | encoded | [None] | ['cat'] | documented_contract_mismatch |
| binary\|drop=first\|unknown=warn\|sparse=False | True | 2/2 | encoded | [None] | ['cat'] | documented_contract_mismatch |
| binary\|drop=first\|unknown=warn\|sparse=True | True | 2/2 | encoded | [None] | ['cat'] | documented_contract_mismatch |
| binary\|drop=if_binary\|unknown=error\|sparse=False | True | 2/2 | expected_error | ['ValueError during transform'] | — | expected_transform_rejection |
| binary\|drop=if_binary\|unknown=error\|sparse=True | True | 2/2 | expected_error | ['ValueError during transform'] | — | expected_transform_rejection |
| binary\|drop=if_binary\|unknown=ignore\|sparse=False | True | 2/2 | encoded | [None] | ['cat'] | documented_contract_mismatch |
| binary\|drop=if_binary\|unknown=ignore\|sparse=True | True | 2/2 | encoded | [None] | ['cat'] | documented_contract_mismatch |
| binary\|drop=if_binary\|unknown=infrequent_if_exist\|sparse=False | True | 2/2 | encoded | [None] | ['cat'] | documented_contract_mismatch |
| binary\|drop=if_binary\|unknown=infrequent_if_exist\|sparse=True | True | 2/2 | encoded | [None] | ['cat'] | documented_contract_mismatch |
| binary\|drop=if_binary\|unknown=warn\|sparse=False | True | 2/2 | encoded | [None] | ['cat'] | documented_contract_mismatch |
| binary\|drop=if_binary\|unknown=warn\|sparse=True | True | 2/2 | encoded | [None] | ['cat'] | documented_contract_mismatch |
| binary\|drop=explicit\|unknown=error\|sparse=False | True | 2/2 | expected_error | ['ValueError during transform'] | — | expected_transform_rejection |
| binary\|drop=explicit\|unknown=error\|sparse=True | True | 2/2 | expected_error | ['ValueError during transform'] | — | expected_transform_rejection |
| binary\|drop=explicit\|unknown=ignore\|sparse=False | True | 2/2 | encoded | [None] | ['cat'] | documented_contract_mismatch |
| binary\|drop=explicit\|unknown=ignore\|sparse=True | True | 2/2 | encoded | [None] | ['cat'] | documented_contract_mismatch |
| binary\|drop=explicit\|unknown=infrequent_if_exist\|sparse=False | True | 2/2 | encoded | [None] | ['cat'] | documented_contract_mismatch |
| binary\|drop=explicit\|unknown=infrequent_if_exist\|sparse=True | True | 2/2 | encoded | [None] | ['cat'] | documented_contract_mismatch |
| binary\|drop=explicit\|unknown=warn\|sparse=False | True | 2/2 | encoded | [None] | ['cat'] | documented_contract_mismatch |
| binary\|drop=explicit\|unknown=warn\|sparse=True | True | 2/2 | encoded | [None] | ['cat'] | documented_contract_mismatch |
| multi_category\|drop=None\|unknown=error\|sparse=False | True | 3/3 | expected_error | ['ValueError during transform'] | — | expected_transform_rejection |
| multi_category\|drop=None\|unknown=error\|sparse=True | True | 3/3 | expected_error | ['ValueError during transform'] | — | expected_transform_rejection |
| multi_category\|drop=None\|unknown=ignore\|sparse=False | True | 3/3 | encoded | [None] | [None] | contract_conformant |
| multi_category\|drop=None\|unknown=ignore\|sparse=True | True | 3/3 | encoded | [None] | [None] | contract_conformant |
| multi_category\|drop=None\|unknown=infrequent_if_exist\|sparse=False | True | 2/2 | encoded | ['infrequent_sklearn'] | ['infrequent_sklearn'] | contract_conformant |
| multi_category\|drop=None\|unknown=infrequent_if_exist\|sparse=True | True | 2/2 | encoded | ['infrequent_sklearn'] | ['infrequent_sklearn'] | contract_conformant |
| multi_category\|drop=None\|unknown=warn\|sparse=False | True | 2/2 | encoded | ['infrequent_sklearn'] | ValueError: Samples [0] can not be inverted when drop=None and handle_unknown='error' because they contain all zeros | documented_contract_failure |
| multi_category\|drop=None\|unknown=warn\|sparse=True | True | 2/2 | encoded | ['infrequent_sklearn'] | ValueError: Samples [0] can not be inverted when drop=None and handle_unknown='error' because they contain all zeros | documented_contract_failure |
| multi_category\|drop=first\|unknown=error\|sparse=False | True | 3/3 | expected_error | ['ValueError during transform'] | — | expected_transform_rejection |
| multi_category\|drop=first\|unknown=error\|sparse=True | True | 3/3 | expected_error | ['ValueError during transform'] | — | expected_transform_rejection |
| multi_category\|drop=first\|unknown=ignore\|sparse=False | True | 3/3 | encoded | [None] | ['alpha'] | documented_contract_mismatch |
| multi_category\|drop=first\|unknown=ignore\|sparse=True | True | 3/3 | encoded | [None] | ['alpha'] | documented_contract_mismatch |
| multi_category\|drop=first\|unknown=infrequent_if_exist\|sparse=False | True | 2/2 | encoded | ['infrequent_sklearn'] | ['infrequent_sklearn'] | contract_conformant |
| multi_category\|drop=first\|unknown=infrequent_if_exist\|sparse=True | True | 2/2 | encoded | ['infrequent_sklearn'] | ['infrequent_sklearn'] | contract_conformant |
| multi_category\|drop=first\|unknown=warn\|sparse=False | True | 2/2 | encoded | ['infrequent_sklearn'] | ['alpha'] | documented_contract_mismatch |
| multi_category\|drop=first\|unknown=warn\|sparse=True | True | 2/2 | encoded | ['infrequent_sklearn'] | ['alpha'] | documented_contract_mismatch |
| multi_category\|drop=if_binary\|unknown=error\|sparse=False | True | 3/3 | expected_error | ['ValueError during transform'] | — | expected_transform_rejection |
| multi_category\|drop=if_binary\|unknown=error\|sparse=True | True | 3/3 | expected_error | ['ValueError during transform'] | — | expected_transform_rejection |
| multi_category\|drop=if_binary\|unknown=ignore\|sparse=False | True | 3/3 | encoded | [None] | [None] | contract_conformant |
| multi_category\|drop=if_binary\|unknown=ignore\|sparse=True | True | 3/3 | encoded | [None] | [None] | contract_conformant |
| multi_category\|drop=if_binary\|unknown=infrequent_if_exist\|sparse=False | True | 2/2 | encoded | ['infrequent_sklearn'] | ['infrequent_sklearn'] | contract_conformant |
| multi_category\|drop=if_binary\|unknown=infrequent_if_exist\|sparse=True | True | 2/2 | encoded | ['infrequent_sklearn'] | ['infrequent_sklearn'] | contract_conformant |
| multi_category\|drop=if_binary\|unknown=warn\|sparse=False | True | 2/2 | encoded | ['infrequent_sklearn'] | ValueError: shape mismatch: value array of shape (1,3) could not be broadcast to indexing result of shape (1,) | documented_contract_failure |
| multi_category\|drop=if_binary\|unknown=warn\|sparse=True | True | 2/2 | encoded | ['infrequent_sklearn'] | ValueError: shape mismatch: value array of shape (1,3) could not be broadcast to indexing result of shape (1,) | documented_contract_failure |
| multi_category\|drop=explicit\|unknown=error\|sparse=False | True | 3/3 | expected_error | ['ValueError during transform'] | — | expected_transform_rejection |
| multi_category\|drop=explicit\|unknown=error\|sparse=True | True | 3/3 | expected_error | ['ValueError during transform'] | — | expected_transform_rejection |
| multi_category\|drop=explicit\|unknown=ignore\|sparse=False | True | 3/3 | encoded | [None] | ['alpha'] | documented_contract_mismatch |
| multi_category\|drop=explicit\|unknown=ignore\|sparse=True | True | 3/3 | encoded | [None] | ['alpha'] | documented_contract_mismatch |
| multi_category\|drop=explicit\|unknown=infrequent_if_exist\|sparse=False | True | 2/2 | encoded | ['infrequent_sklearn'] | ['infrequent_sklearn'] | contract_conformant |
| multi_category\|drop=explicit\|unknown=infrequent_if_exist\|sparse=True | True | 2/2 | encoded | ['infrequent_sklearn'] | ['infrequent_sklearn'] | contract_conformant |
| multi_category\|drop=explicit\|unknown=warn\|sparse=False | True | 2/2 | encoded | ['infrequent_sklearn'] | ['alpha'] | documented_contract_mismatch |
| multi_category\|drop=explicit\|unknown=warn\|sparse=True | True | 2/2 | encoded | ['infrequent_sklearn'] | ['alpha'] | documented_contract_mismatch |
| multi_column\|drop=None\|unknown=error\|sparse=False | True | 6/6 | expected_error | ['ValueError during transform', 'ValueError during transform'] | — | expected_transform_rejection |
| multi_column\|drop=None\|unknown=error\|sparse=True | True | 6/6 | expected_error | ['ValueError during transform', 'ValueError during transform'] | — | expected_transform_rejection |
| multi_column\|drop=None\|unknown=ignore\|sparse=False | True | 6/6 | encoded | [None, None] | [None, None] | contract_conformant |
| multi_column\|drop=None\|unknown=ignore\|sparse=True | True | 6/6 | encoded | [None, None] | [None, None] | contract_conformant |
| multi_column\|drop=None\|unknown=infrequent_if_exist\|sparse=False | True | 4/4 | encoded | ['infrequent_sklearn', 'infrequent_sklearn'] | ['infrequent_sklearn', 'infrequent_sklearn'] | contract_conformant |
| multi_column\|drop=None\|unknown=infrequent_if_exist\|sparse=True | True | 4/4 | encoded | ['infrequent_sklearn', 'infrequent_sklearn'] | ['infrequent_sklearn', 'infrequent_sklearn'] | contract_conformant |
| multi_column\|drop=None\|unknown=warn\|sparse=False | True | 4/4 | encoded | ['infrequent_sklearn', 'infrequent_sklearn'] | ValueError: Samples [0] can not be inverted when drop=None and handle_unknown='error' because they contain all zeros | documented_contract_failure |
| multi_column\|drop=None\|unknown=warn\|sparse=True | True | 4/4 | encoded | ['infrequent_sklearn', 'infrequent_sklearn'] | ValueError: Samples [0] can not be inverted when drop=None and handle_unknown='error' because they contain all zeros | documented_contract_failure |
| multi_column\|drop=first\|unknown=error\|sparse=False | True | 6/6 | expected_error | ['ValueError during transform', 'ValueError during transform'] | — | expected_transform_rejection |
| multi_column\|drop=first\|unknown=error\|sparse=True | True | 6/6 | expected_error | ['ValueError during transform', 'ValueError during transform'] | — | expected_transform_rejection |
| multi_column\|drop=first\|unknown=ignore\|sparse=False | True | 6/6 | encoded | [None, None] | ['blue', 'L'] | documented_contract_mismatch |
| multi_column\|drop=first\|unknown=ignore\|sparse=True | True | 6/6 | encoded | [None, None] | ['blue', 'L'] | documented_contract_mismatch |
| multi_column\|drop=first\|unknown=infrequent_if_exist\|sparse=False | True | 4/4 | encoded | ['infrequent_sklearn', 'infrequent_sklearn'] | ['infrequent_sklearn', 'infrequent_sklearn'] | contract_conformant |
| multi_column\|drop=first\|unknown=infrequent_if_exist\|sparse=True | True | 4/4 | encoded | ['infrequent_sklearn', 'infrequent_sklearn'] | ['infrequent_sklearn', 'infrequent_sklearn'] | contract_conformant |
| multi_column\|drop=first\|unknown=warn\|sparse=False | True | 4/4 | encoded | ['infrequent_sklearn', 'infrequent_sklearn'] | ['blue', 'M'] | documented_contract_mismatch |
| multi_column\|drop=first\|unknown=warn\|sparse=True | True | 4/4 | encoded | ['infrequent_sklearn', 'infrequent_sklearn'] | ['blue', 'M'] | documented_contract_mismatch |
| multi_column\|drop=if_binary\|unknown=error\|sparse=False | True | 6/6 | expected_error | ['ValueError during transform', 'ValueError during transform'] | — | expected_transform_rejection |
| multi_column\|drop=if_binary\|unknown=error\|sparse=True | True | 6/6 | expected_error | ['ValueError during transform', 'ValueError during transform'] | — | expected_transform_rejection |
| multi_column\|drop=if_binary\|unknown=ignore\|sparse=False | True | 6/6 | encoded | [None, None] | [None, None] | contract_conformant |
| multi_column\|drop=if_binary\|unknown=ignore\|sparse=True | True | 6/6 | encoded | [None, None] | [None, None] | contract_conformant |
| multi_column\|drop=if_binary\|unknown=infrequent_if_exist\|sparse=False | True | 4/4 | encoded | ['infrequent_sklearn', 'infrequent_sklearn'] | ['infrequent_sklearn', 'infrequent_sklearn'] | contract_conformant |
| multi_column\|drop=if_binary\|unknown=infrequent_if_exist\|sparse=True | True | 4/4 | encoded | ['infrequent_sklearn', 'infrequent_sklearn'] | ['infrequent_sklearn', 'infrequent_sklearn'] | contract_conformant |
| multi_column\|drop=if_binary\|unknown=warn\|sparse=False | True | 4/4 | encoded | ['infrequent_sklearn', 'infrequent_sklearn'] | ValueError: shape mismatch: value array of shape (1,3) could not be broadcast to indexing result of shape (1,) | documented_contract_failure |
| multi_column\|drop=if_binary\|unknown=warn\|sparse=True | True | 4/4 | encoded | ['infrequent_sklearn', 'infrequent_sklearn'] | ValueError: shape mismatch: value array of shape (1,3) could not be broadcast to indexing result of shape (1,) | documented_contract_failure |
| multi_column\|drop=explicit\|unknown=error\|sparse=False | True | 6/6 | expected_error | ['ValueError during transform', 'ValueError during transform'] | — | expected_transform_rejection |
| multi_column\|drop=explicit\|unknown=error\|sparse=True | True | 6/6 | expected_error | ['ValueError during transform', 'ValueError during transform'] | — | expected_transform_rejection |
| multi_column\|drop=explicit\|unknown=ignore\|sparse=False | True | 6/6 | encoded | [None, None] | ['blue', 'M'] | documented_contract_mismatch |
| multi_column\|drop=explicit\|unknown=ignore\|sparse=True | True | 6/6 | encoded | [None, None] | ['blue', 'M'] | documented_contract_mismatch |
| multi_column\|drop=explicit\|unknown=infrequent_if_exist\|sparse=False | True | 4/4 | encoded | ['infrequent_sklearn', 'infrequent_sklearn'] | ['infrequent_sklearn', 'infrequent_sklearn'] | contract_conformant |
| multi_column\|drop=explicit\|unknown=infrequent_if_exist\|sparse=True | True | 4/4 | encoded | ['infrequent_sklearn', 'infrequent_sklearn'] | ['infrequent_sklearn', 'infrequent_sklearn'] | contract_conformant |
| multi_column\|drop=explicit\|unknown=warn\|sparse=False | True | 4/4 | encoded | ['infrequent_sklearn', 'infrequent_sklearn'] | ['blue', 'M'] | documented_contract_mismatch |
| multi_column\|drop=explicit\|unknown=warn\|sparse=True | True | 4/4 | encoded | ['infrequent_sklearn', 'infrequent_sklearn'] | ['blue', 'M'] | documented_contract_mismatch |
