"""Generate versioned CP1 reference results and a condition-wise report."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from cp1_reference.reproducible_baseline import run_baseline


def _cell(value: Any) -> str:
    if value is None:
        return "—"
    return str(value).replace("|", "\\|").replace("\n", " ")


def generate_report(
    output_dir: str | Path = "reports",
    baseline: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Run the pinned baseline and write its JSON evidence and Markdown report."""
    if baseline is None:
        baseline = run_baseline()
    report_dir = Path(output_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    json_path = report_dir / "cp1_baseline.json"
    report_path = report_dir / "cp1_reference_report.md"
    json_path.write_text(json.dumps(baseline, indent=2, sort_keys=True), encoding="utf-8")

    metadata = baseline["metadata"]
    metrics = baseline["metrics"]
    failures = baseline["failure_log"]
    warn_inverse_errors = [
        row for row in baseline["condition_results"]
        if row["handle_unknown"] == "warn"
        and row["unknown_inverse_status"] == "error"
    ]
    lines = [
        "# CP1 Reference Baseline",
        "",
        f"**Baseline:** {metadata['baseline_version']}  ",
        f"**Generated (UTC):** {datetime.now(timezone.utc).isoformat()}  ",
        f"**Seed:** `{metadata['seed']}`  ",
        (
            f"**Runtime:** Python {metadata['python']}; scikit-learn "
            f"{metadata['scikit_learn']}; NumPy {metadata['numpy']}; "
            f"pandas {metadata['pandas']}; SciPy {metadata['scipy']}"
        ),
        "",
        "## Six requested KPI baselines",
        "",
        "| KPI | Measured value | Sample count | Failed conditions | Definition |",
        "|---|---:|---:|---:|---|",
    ]
    for name, result in metrics.items():
        label = (
            name.removesuffix("_pct")
            .removesuffix("_bytes")
            .removesuffix("_seconds")
            .replace("_", " ")
            .title()
        )
        measured_value = (
            f"{result['value']:.4f}{result['unit']}"
            if result["unit"] == "%"
            else f"{result['value']} {result['unit']}"
        )
        lines.append(
            f"| {label} | {measured_value} | {result['sample_count']} | "
            f"{len(result['failed_conditions'])} | {result['definition']} |"
        )

    lines.extend(["", "Rate KPI numerators and denominators:", ""])
    for name, result in metrics.items():
        if result["unit"] == "%":
            label = name.removesuffix("_pct").replace("_", " ").title()
            lines.append(f"- {label}: {result['numerator']} / {result['denominator']}.")

    lines.extend([
        "",
        "Unknown-category misdecode is evaluated only for `handle_unknown='ignore'` "
        "with an active dropped category. Known round-trip scoring excludes "
        "categories deliberately grouped as infrequent. Failed-condition counts "
        "are tied to the input-label oracle or the documented encoder contract.",
        "",
        "## Additional run summary",
        "",
        (
            f"- Condition coverage: "
            f"{baseline['summary_metrics']['condition_coverage_pct']['numerator']} / "
            f"{baseline['summary_metrics']['condition_coverage_pct']['denominator']}."
        ),
        (
            f"- Documented unknown-policy conformance: "
            f"{baseline['summary_metrics']['documented_unknown_policy_conformance_pct']['numerator']} / "
            f"{baseline['summary_metrics']['documented_unknown_policy_conformance_pct']['denominator']} "
            f"({baseline['summary_metrics']['documented_unknown_policy_conformance_pct']['value']:.4f}%)."
        ),
        "",
        "## Resource profile",
        "",
        f"- Matrix runtime: {baseline['resource_profile']['wall_clock_seconds']:.6f} seconds.",
        f"- Peak traced Python allocations: {baseline['resource_profile']['peak_traced_python_bytes']} bytes.",
        f"- Scope: {baseline['resource_profile']['memory_scope']}.",
        "",
        "## scikit-learn 1.6.1 `warn` investigation",
        "",
        "`OneHotEncoder` documents `handle_unknown='warn'` as warning and "
        "proceeding as `infrequent_if_exist`. The pinned 1.6.1 source changes "
        "the local transform policy at `sklearn/preprocessing/_encoders.py` "
        "around line 1035, but its infrequent-mapping helper only marks unknown "
        "values valid when `self.handle_unknown == 'infrequent_if_exist'` "
        "(around line 437). `inverse_transform` then tests zero blocks and "
        "raises for no-drop conditions or returns a dropped category. The "
        "eight inverse exceptions are verified scikit-learn behavior that "
        "violates the documented policy, not harness expected-result errors. "
        "No third-party implementation was modified.",
        "",
        f"- Observed documented-contract mismatches: "
        f"{len(failures['observed_documented_contract_failures'])}.",
        f"- `warn` inverse-transform exceptions: {len(warn_inverse_errors)}.",
        f"- Unexpected harness/runtime exceptions: {len(failures['unexpected_failures'])}.",
        "",
        "## Failure log",
        "",
        f"- Expected `handle_unknown='error'` transform rejections: "
        f"{len(failures['expected_unknown_transform_rejections'])}.",
        f"- Documented-contract mismatches: "
        f"{len(failures['observed_documented_contract_failures'])}.",
        f"- Unexpected harness/runtime failures: {len(failures['unexpected_failures'])}.",
    ])
    if failures["observed_documented_contract_failures"]:
        lines.extend([
            "",
            "| Condition | Expected output | Actual output / error | Cause |",
            "|---|---|---|---|",
        ])
        for item in failures["observed_documented_contract_failures"]:
            observed = item.get("error") or item.get("actual")
            lines.append(
                f"| {_cell(item['condition'])} | {_cell(item.get('expected'))} | "
                f"{_cell(observed)} | {_cell(item.get('cause'))} |"
            )
    else:
        lines.append("- No documented-contract mismatches.")

    if failures["unexpected_failures"]:
        lines.extend([
            "",
            "### Unexpected harness/runtime failures",
            "",
            "| Condition | Error |",
            "|---|---|",
        ])
        for item in failures["unexpected_failures"]:
            lines.append(f"| {_cell(item['condition'])} | {_cell(item['error'])} |")

    lines.extend([
        "",
        "## Condition-wise evidence",
        "",
        "Each row is one independently executed dataset × drop strategy × "
        "unknown policy × output-density condition. The JSON file retains "
        "original inputs, expected versus actual outputs, encoded matrices, "
        "warnings, errors, and status.",
        "",
        "| Condition | Fit | Known round trip | Unknown transform | Expected unknown output | Actual inverse output | Status |",
        "|---|---:|---:|---|---|---|---|",
    ])
    for item in baseline["condition_results"]:
        known = (
            f"{item['known_round_trip_correct']}/"
            f"{item['known_round_trip_scored']}"
        )
        lines.append(
            f"| {_cell(item['condition'])} | {item['fit_ok']} | "
            f"{known} | {_cell(item['unknown_transform'])} | "
            f"{_cell(item['expected_unknown_decoded'])} | "
            f"{_cell(item['actual_unknown_decoded'])} | "
            f"{_cell(item.get('condition_status'))} |"
        )

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path, json_path


if __name__ == "__main__":
    markdown_path, json_path = generate_report()
    print(f"CP1 report generated: {markdown_path}")
    print(f"CP1 machine-readable evidence generated: {json_path}")
