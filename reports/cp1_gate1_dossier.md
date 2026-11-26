# CP1 Gate 1 Dossier and Requirements Baseline

**Artifact:** CP1 problem, evidence, and acceptance baseline  
**Version:** 1.0.0  
**Prepared:** 2026-11-02  
**Status:** Candidate baseline for review — **Gate 1 approval is pending**  
**Scope:** Semester VII / Capstone Project I (O1 and O2 only)

> This dossier records the evidence available to the student team. It does not
> assert stakeholder approval, sponsor ownership, or a KL deployment decision
> owner that has not been identified.

## 1. Problem and beneficiary

With scikit-learn `OneHotEncoder`, a dropped known category and an unknown
category can both transform to an all-zero feature block when
`drop != None` and `handle_unknown='ignore'`. Inverse decoding cannot recover
which source value produced that block and may return the dropped known label
for an unknown input.

The primary beneficiaries stated in the project charter are domain engineers
and technical reviewers. The cited scikit-learn issue namespace is the
upstream problem issuer/custodian, not the owner of the KL student
implementation. **KL deployment stakeholder, operational decision owner,
sponsor, and faculty approver: not yet named or evidenced.**

## 2. Source-to-claim map

| ID | Source | Claim supported | Evidence and limitation |
|---|---|---|---|
| SRC-1 | [scikit-learn issue #34549](https://github.com/scikit-learn/scikit-learn/issues/34549) | The issue reporter describes a dropped/unknown all-zero collision, an incorrect inverse label, and an inconsistency between parameter and inverse-transform documentation. | The issue reports the problem using scikit-learn 1.9.0. It is an upstream issue report, not evidence that the KL team has deployed or experienced this incident. |
| SRC-2 | [scikit-learn 1.6 OneHotEncoder API](https://scikit-learn.org/1.6/modules/generated/sklearn.preprocessing.OneHotEncoder.html) | `ignore` encodes unknown categories as zero and documents `None` for inverse decoding; `infrequent_if_exist` and `warn` have separate documented behavior. | Public reference used to define policy-conformance expectations; the local pinned runtime is tested independently. |
| SRC-3 | Local reproduction, `CP1-baseline-1.0.1` | In scikit-learn 1.6.1, binary `cat` (dropped) and unknown `fish` both encode as `[0.0]`; inverse decoding returns `cat` for both. | Reproduced by the executable harness, independent source-label oracle, and 96-condition matrix in [`cp1_reference_report.md`](./cp1_reference_report.md) and [`cp1_baseline.json`](./cp1_baseline.json). |
| SRC-4 | scikit-learn 1.6.1 installed source and direct reproduction | `handle_unknown='warn'` is documented to proceed as `infrequent_if_exist`; its implementation can nevertheless produce all-zero output and the inverse decoder returns a dropped label or raises. | Direct source inspection and 8 reproduced inverse exceptions in the 96-condition matrix; expected and actual output are retained per condition in the JSON report. |
| SRC-5 | Local test suite | CP1 reference harness regression tests and the existing CP2 prototype suite pass locally. | Test count and result are captured by the CP1 Gate 2 validation run. This does not constitute independent stakeholder acceptance. |

### Stakeholder and evidence access

- Public upstream issue and versioned API documentation are accessible.
- The pinned runtime and project source are locally accessible.
- No production dataset, operational logs, stakeholder interview, sponsor
  statement, or deployment evidence was supplied. No personal or customer data
  is used in this CP1 baseline.
- Gate 1 remains unapproved until a KL deployment/decision owner and an
  independent technical reviewer are identified and sign the baseline.

## 3. System boundary and interfaces

**In scope:** `OneHotEncoder.fit`, `transform`, and `inverse_transform` in
scikit-learn 1.6.1; drop modes `None`, `first`, `if_binary`, and explicit
categories; unknown policies `error`, `ignore`, `infrequent_if_exist`, and
`warn`; dense and CSR outputs; synthetic single- and multi-feature fixtures;
the reference oracle, evidence report, and local Streamlit interface.

**Out of scope:** production model quality, downstream business decisions,
KL deployment or ownership, production data validation, package changes to
scikit-learn, and the CP2 contribution as a new production system.

**Interfaces under test:** two-dimensional NumPy-like categorical input;
fitted encoder schema; dense or sparse encoded matrices; inverse-decoded
category arrays; captured warnings and exceptions. Pandas/NumPy, missing
values, sparse/dense, and persistence remain represented by the existing
conformance suite; the CP1 reference matrix focuses on NumPy fixtures and
scikit-learn's raw API.

## 4. Requirements baseline

| ID | Requirement | Verification / acceptance rule |
|---|---|---|
| CP1-R1 | Pin and report the runtime used for reproduction. | Report includes Python, scikit-learn, NumPy, pandas, and SciPy versions; dependency pins remain in project manifests. |
| CP1-R2 | Reproduce fit → transform → inverse-transform across all four drop modes and all four supported unknown policies. | The seeded matrix attempts 3 fixture families × 4 drop modes × 4 policies × 2 output densities (96 conditions); each result and error is recorded. |
| CP1-R3 | Establish independent ground truth without deriving expected labels from inverse-transform output. | Original known/unknown input labels and predeclared fixture categories are the oracle. |
| CP1-R4 | Quantify the ambiguity and known-label behavior. | Report the six defined KPIs, numerators, denominators, and condition-wise outcomes. |
| CP1-R5 | Make reproduction deterministic and leakage-resistant. | Fixed seed `20261102`; fit rows are shuffled only with that seed. Unseen-category values are held out of fit; known evaluation rows are distinct fixture rows. |
| CP1-R6 | Preserve failure and resource evidence. | Expected rejections and unexpected failures are logged separately; wall time and traced Python allocation peak are reported with scope limitations. |
| CP1-R7 | Demonstrate a reviewable vertical slice. | Streamlit page presents the dossier, executes the reference matrix, and renders metrics and condition evidence. |
| CP1-R8 | Do not represent a reference reproduction as a safety fix. | UI and report identify the silent misdecode as an observed baseline and state CP2/production work is outside this phase. |

## 5. Acceptance rules

The source charter names AC-1 and AC-4 without defining them. The following
operational definitions are the CP1 baseline. The project user accepted these
definitions on 2026-11-02; independent reviewer sign-off remains pending.

- **AC-1 — collision reproduction:** with binary `drop='if_binary'` and
  `handle_unknown='ignore'`, the dropped known value and unknown value have
  identical encodings, and the unknown inverse-decodes to the dropped label.
- **AC-2 — known round trip:** frequent known categories round-trip exactly;
  categories deliberately grouped as infrequent are reported separately.
- **AC-3 — representation parity:** sparse and dense executions produce the
  same decoded results for the same condition.
- **AC-4 — policy condition evidence:** `error`, `ignore`,
  `infrequent_if_exist`, and `warn` outcomes are measured against the pinned
  API contract, with exceptions and warnings retained rather than hidden.
- **AC-5 — reproducibility:** the same seed and environment produce the same
  condition outcomes and KPI numerators/denominators.

These are measurement rules for reproducing the current behavior, not claims
that every documented contract is satisfied. In particular, the pinned
baseline exposes a discrepancy that the report must preserve.

## 6. Architecture decision record

**ADR-CP1-001 — Use a condition matrix with an independent input-label oracle**

**Decision:** use the seeded matrix in `cp1_reference.reproducible_baseline`
as the authoritative CP1 evaluator; retain the direct upstream-style binary
case as the smallest demonstration.

| Candidate | Benefits | Trade-offs |
|---|---|---|
| A. Single hand-run issue reproduction | Small, easy to audit, closely mirrors the upstream example. | Does not cover drop modes, policy variants, sparse output, or condition-specific failures. |
| B. Matrix harness + original-input oracle | Measures all declared dimensions, provides independent expected labels, records failures and resources, and emits machine-readable evidence. | More code and longer runtime; synthetic fixtures cannot establish downstream impact. |

**Rationale:** candidate B is selected for coverage and repeatability under
AC-1 and AC-4. Candidate A remains embedded as the minimal binary fixture.
The oracle is the original fixture input and its declared categories, never
the output of `inverse_transform`.

## 7. Data card and leakage-resistant partitions

- **Data:** deterministic synthetic categorical fixtures only; binary,
  multi-category, and multi-column cases.
- **Collection:** hand-authored to include common categories, a low-frequency
  category for grouped-policy conditions, and unseen strings.
- **Sensitive data:** none; no user or production records.
- **Partition rule:** fit uses only declared training rows. Known evaluation
  values are represented by separate evaluation rows; unknown labels are
  disjoint from every fit vocabulary and are never introduced during fit.
  Categories remain shared between fit and known evaluation by design because
  the evaluation measures known-category inverse round trips.
- **Seed control:** `20261102` shuffles fit-row order with
  `numpy.random.default_rng`; the category-level train/known/unknown partition
  is fixed in source. No random test rows are generated.
- **Limitations:** synthetic category balance, type diversity, null handling,
  and real-world prevalence are not representative of a deployment dataset.

## 8. Model card / reference-system card

- **System:** scikit-learn `OneHotEncoder`, Python 3.11.15; this is a
  preprocessing reference, not a trained predictive model.
- **Exact package baseline:** scikit-learn 1.6.1, NumPy 1.26.4, pandas 2.2.3,
  SciPy 1.14.1; Streamlit 1.64.0 is used only for the local review UI.
- **Intended use:** characterize inverse-decoding behavior and compare it with
  the public API contract.
- **Not intended for:** production inference, policy decisions, or claims
  about other scikit-learn versions.
- **Observed limitation:** a zero feature block has no provenance. When a
  dropped category and ignored unknown share that block, source identity is
  not recoverable from the encoded matrix alone.

## 9. Risk register

| ID | Hazard | Likelihood / impact | Mitigation / evidence |
|---|---|---|---|
| R1 | Unknown value silently becomes a valid dropped label. | Demonstrated / high data-integrity impact. | AC-1 fixture, unknown-misdecode KPI, prominent warning; do not use baseline as a safety fix. |
| R2 | API documentation and observed inverse behavior disagree. | Observed / high reviewer-confusion impact. | Pin versions, cite docs and upstream issue, retain the condition-level failure evidence. |
| R3 | `warn` policy may not behave as documented during transform/inverse decoding. | Confirmed in 1.6.1: 8 inverse errors plus additional returned values that mismatch the documented expected output / medium compatibility impact. | Compare the 1.6.1 source with the public contract; keep each expected/actual result in the baseline failure log. Do not patch or suppress upstream behavior. |
| R4 | Synthetic conditions do not represent domain distributions. | Certain / medium external-validity impact. | State limitations; require deployment-owner data and acceptance review before deployment. |
| R5 | Rare-category grouping changes the meaning of known round-trip accuracy. | Likely under configured grouping / medium measurement impact. | Exclude deliberately grouped categories from exact known-label KPI and disclose denominator. |
| R6 | Dependency drift makes results non-repeatable. | Possible / medium evidence impact. | Pin versions, include environment metadata, fix the seed, and retain JSON outputs. |
| R7 | Approval could be mistaken for technical completion. | Possible / high governance impact. | Keep Gate 1 status pending until decision owner and reviewer sign; no self-approval. |
| R8 | Traced allocation peak understates native-library/process memory. | Certain / low profiling impact. | Label `tracemalloc` scope explicitly; do not present it as total RSS. |

## 10. CP1 gate status and approval record

| Gate | Evidence status | Approval status |
|---|---|---|
| CP1 Gate 1 — problem, scope, evidence, and acceptance plan | Candidate dossier, source map, requirements, ADR, risk register, cards, and acceptance rules prepared. Proposed AC-1/AC-4 definitions accepted by the project user on 2026-11-02. | **Pending:** KL deployment/decision owner and independent reviewer are not identified by name; role-specific sign-off is not recorded. |
| CP1 Gate 2 — reproducible reference and vertical slice | Seeded 96-condition matrix, independent oracle, six KPI values with sample counts and failed-condition lists, resource profile, expected/actual failure log, regression tests, generated report/JSON, and existing Streamlit vertical slice. | **Local evidence complete:** matrix coverage 96/96 and full test suite 108/108 passed. External acceptance remains subject to project reviewers. |

| Approval role | Name / organization | Decision / date |
|---|---|---|
| KL deployment / operational decision owner | Not provided | Pending |
| Independent technical reviewer | Not provided | Pending |
| Faculty / capstone approver | Not provided | Pending |
| Project user — AC-1 / AC-4 definitions | Name not provided | Accepted proposed definitions; 2026-11-02 |

The project user indicated authority to record approvals on behalf of the
decision owner and reviewer, but did not identify those roles or provide
role-specific sign-off. **Gate 1 therefore remains pending.** Generating this
dossier or running the application does not itself constitute approval.
