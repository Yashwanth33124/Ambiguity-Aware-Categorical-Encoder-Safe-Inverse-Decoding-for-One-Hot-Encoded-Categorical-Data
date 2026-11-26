"""
Ambiguity-Aware Categorical Encoder — Streamlit Dashboard
===========================================================
Premium frontend for the CP1 + CP2 capstone implementation.
Runs against the REAL encoder, detector, policies and test suite.

Run:
    streamlit run demo/app.py
"""

import sys
import os
import io
import subprocess
import warnings
import time
import json
import datetime
import re

import streamlit as st
import numpy as np
import pandas as pd
from scipy import sparse

# ---------------------------------------------------------------------------
# Path setup — ensure project root is importable
# ---------------------------------------------------------------------------
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

# ---------------------------------------------------------------------------
# Page config (must be first Streamlit call)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Ambiguity-Aware Categorical Encoder",
    page_icon="🔐",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Inline CSS — clean, professional ML-dashboard aesthetic
# ---------------------------------------------------------------------------
st.markdown("""
<style>
/* ── Typography ────────────────────────────────────────────── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* ── Page background ───────────────────────────────────────── */
.stApp { background: #0f1117; }

/* ── Sidebar ───────────────────────────────────────────────── */
[data-testid="stSidebar"] {
    background: #161b27;
    border-right: 1px solid #222d42;
}

/* ── Hero banner ───────────────────────────────────────────── */
.hero-banner {
    background: linear-gradient(135deg, #1a2540 0%, #0d1b2a 50%, #162032 100%);
    border: 1px solid #2a3f5f;
    border-radius: 12px;
    padding: 2rem 2.5rem;
    margin-bottom: 1.5rem;
}
.hero-title {
    font-size: 2.2rem;
    font-weight: 700;
    color: #e2e8f0;
    margin: 0 0 0.35rem 0;
    letter-spacing: -0.02em;
}
.hero-subtitle {
    font-size: 1.05rem;
    font-weight: 400;
    color: #7890b2;
    margin: 0;
}

/* ── Section headings ──────────────────────────────────────── */
.section-heading {
    font-size: 1.15rem;
    font-weight: 600;
    color: #c9d8ee;
    border-left: 3px solid #3b82f6;
    padding-left: 0.75rem;
    margin: 1.5rem 0 0.75rem 0;
}

/* ── Cards ─────────────────────────────────────────────────── */
.card {
    background: #161b27;
    border: 1px solid #222d42;
    border-radius: 10px;
    padding: 1.25rem 1.5rem;
    margin-bottom: 1rem;
}
.card-green  { border-left: 4px solid #22c55e; }
.card-amber  { border-left: 4px solid #f59e0b; }
.card-red    { border-left: 4px solid #ef4444; }
.card-blue   { border-left: 4px solid #3b82f6; }
.card-purple { border-left: 4px solid #a855f7; }

/* ── Metric boxes ──────────────────────────────────────────── */
.metric-box {
    background: #1a2035;
    border: 1px solid #253047;
    border-radius: 8px;
    padding: 1rem;
    text-align: center;
}
.metric-value {
    font-size: 2rem;
    font-weight: 700;
    color: #60a5fa;
}
.metric-label {
    font-size: 0.78rem;
    color: #7890b2;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-top: 0.2rem;
}

/* ── Status badges ─────────────────────────────────────────── */
.badge {
    display: inline-block;
    padding: 0.2em 0.65em;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.04em;
}
.badge-green  { background: #14532d; color: #4ade80; }
.badge-amber  { background: #451a03; color: #fbbf24; }
.badge-red    { background: #450a0a; color: #f87171; }
.badge-blue   { background: #1e3a5f; color: #93c5fd; }

/* ── Code / matrix display ─────────────────────────────────── */
.mono { font-family: 'JetBrains Mono', monospace; font-size: 0.85rem; }

/* ── Architecture flow ─────────────────────────────────────── */
.arch-flow {
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 0.3rem;
    padding: 1rem 0;
}
.arch-node {
    background: #1e2d45;
    border: 1px solid #2f4a6e;
    border-radius: 6px;
    padding: 0.5rem 1.5rem;
    color: #93c5fd;
    font-weight: 500;
    font-size: 0.9rem;
    width: 100%;
    max-width: 340px;
    text-align: center;
}
.arch-arrow { color: #3b82f6; font-size: 1.1rem; }

/* ── Ambiguity visual ──────────────────────────────────────── */
.ambig-visual {
    font-family: 'JetBrains Mono', monospace;
    background: #0d1117;
    border: 1px solid #30363d;
    border-radius: 8px;
    padding: 1.2rem;
    color: #e6edf3;
    white-space: pre;
    font-size: 0.83rem;
    line-height: 1.7;
}
.ambig-highlight { color: #fbbf24; font-weight: 600; }

/* ── Table overrides ───────────────────────────────────────── */
.dataframe { background: #161b27 !important; }

/* ── Policy cards ──────────────────────────────────────────── */
.policy-card {
    background: #0f1621;
    border-radius: 10px;
    padding: 1.5rem;
    height: 100%;
}
.policy-name {
    font-size: 1rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-bottom: 0.75rem;
}
.policy-result {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.3rem;
    font-weight: 600;
    padding: 0.5rem 0;
}

/* ── Test file rows ────────────────────────────────────────── */
.test-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.55rem 1rem;
    border-radius: 6px;
    margin-bottom: 0.4rem;
    background: #161b27;
    border: 1px solid #1f2d42;
}
.test-name { color: #c9d8ee; font-family: 'JetBrains Mono', monospace; font-size: 0.85rem; }
</style>
""", unsafe_allow_html=True)


# ===========================================================================
# Helper utilities
# ===========================================================================

@st.cache_resource(show_spinner=False)
def _import_modules():
    """Import all project modules once and cache them."""
    from cp2_contribution.ambiguity_encoder import AmbiguityAwareEncoder
    from cp2_contribution.provenance import ProvenanceRecord, EncodingOrigin
    from cp2_contribution.ambiguity_detector import AmbiguityDetector
    from cp2_contribution.inverse_policies import (
        SentinelPolicy, ProvenancePolicy, StrictPolicy,
        AmbiguousInverseError, AMBIGUOUS_SENTINEL, UNKNOWN_SENTINEL,
        AVAILABLE_POLICIES,
    )
    from sklearn.preprocessing import OneHotEncoder
    return {
        "AmbiguityAwareEncoder": AmbiguityAwareEncoder,
        "ProvenanceRecord": ProvenanceRecord,
        "EncodingOrigin": EncodingOrigin,
        "AmbiguityDetector": AmbiguityDetector,
        "SentinelPolicy": SentinelPolicy,
        "ProvenancePolicy": ProvenancePolicy,
        "StrictPolicy": StrictPolicy,
        "AmbiguousInverseError": AmbiguousInverseError,
        "AMBIGUOUS_SENTINEL": AMBIGUOUS_SENTINEL,
        "UNKNOWN_SENTINEL": UNKNOWN_SENTINEL,
        "AVAILABLE_POLICIES": AVAILABLE_POLICIES,
        "OneHotEncoder": OneHotEncoder,
    }


def _hero(title: str, subtitle: str = ""):
    st.markdown(f"""
    <div class="hero-banner">
      <p class="hero-title">{title}</p>
      {'<p class="hero-subtitle">' + subtitle + '</p>' if subtitle else ''}
    </div>""", unsafe_allow_html=True)


def _section(label: str):
    st.markdown(f'<p class="section-heading">{label}</p>', unsafe_allow_html=True)


def _badge(text: str, color: str = "blue"):
    return f'<span class="badge badge-{color}">{text}</span>'


def _card(content_html: str, color: str = "blue"):
    st.markdown(f'<div class="card card-{color}">{content_html}</div>',
                unsafe_allow_html=True)


def _metric_box(value, label: str):
    st.markdown(f"""
    <div class="metric-box">
        <div class="metric-value">{value}</div>
        <div class="metric-label">{label}</div>
    </div>""", unsafe_allow_html=True)


def _format_array(arr) -> str:
    if arr is None:
        return "None"
    if sparse.issparse(arr):
        arr = arr.toarray()
    arr = np.asarray(arr)
    if arr.ndim == 1:
        return "[" + "  ".join(f"{v:.3g}" for v in arr) + "]"
    rows = []
    for row in arr:
        rows.append("[" + "  ".join(f"{v:.3g}" for v in row) + "]")
    return "[" + "\n ".join(rows) + "]"


def _run_pytest(extra_args=None):
    """Run pytest and return parsed results dict."""
    cmd = [
        sys.executable, "-m", "pytest", "tests/",
        "--tb=short", "-q", "--no-header",
        "--color=no",
    ]
    if extra_args:
        cmd.extend(extra_args)

    result = subprocess.run(
        cmd,
        capture_output=True, text=True,
        cwd=_ROOT,
        timeout=120,
        env={**os.environ, "PYTHONPATH": _ROOT, "PYTHONIOENCODING": "utf-8"},
    )
    return result


def _parse_pytest_output(stdout: str, stderr: str) -> dict:
    """Parse pytest -q output into a structured dict."""
    lines = (stdout + stderr).splitlines()
    summary = {}

    # Look for the final summary line: "X passed, Y failed, Z warnings in Ws"
    summary_line = ""
    for line in reversed(lines):
        if "passed" in line or "failed" in line or "error" in line:
            summary_line = line.strip()
            break

    counts = {"passed": 0, "failed": 0, "error": 0, "skipped": 0,
              "warnings": 0, "total": 0}
    for key in ("passed", "failed", "error", "skipped", "warnings"):
        m = re.search(rf"(\d+)\s+{key}", summary_line)
        if m:
            counts[key] = int(m.group(1))

    # Duration
    m_dur = re.search(r"in\s+([\d.]+)s", summary_line)
    counts["duration"] = float(m_dur.group(1)) if m_dur else 0.0
    counts["total"] = counts["passed"] + counts["failed"] + counts["error"]
    counts["summary_line"] = summary_line

    # Per-file test counts (from -v output we'll do a separate run)
    return counts


def _run_pytest_verbose():
    """Run pytest -v and parse per-test results."""
    cmd = [
        sys.executable, "-m", "pytest", "tests/",
        "--tb=short", "-v", "--no-header", "--color=no",
    ]
    result = subprocess.run(
        cmd, capture_output=True, text=True, cwd=_ROOT,
        timeout=120,
        env={**os.environ, "PYTHONPATH": _ROOT, "PYTHONIOENCODING": "utf-8"},
    )
    output = result.stdout + result.stderr
    lines = output.splitlines()

    per_file = {}  # filename -> {"passed": N, "failed": N, "tests": [...]}
    failures = []

    # Collect PASSED/FAILED lines
    for line in lines:
        m = re.match(
            r"(tests[\\/][\w.]+\.py)::([\w\[\].-]+)\s+(PASSED|FAILED|ERROR|SKIPPED)",
            line.strip()
        )
        if m:
            fname = os.path.basename(m.group(1).replace("\\", "/"))
            status = m.group(3)
            if fname not in per_file:
                per_file[fname] = {"passed": 0, "failed": 0, "skipped": 0, "tests": []}
            per_file[fname]["tests"].append({"name": m.group(2), "status": status})
            if status == "PASSED":
                per_file[fname]["passed"] += 1
            elif status in ("FAILED", "ERROR"):
                per_file[fname]["failed"] += 1
            elif status == "SKIPPED":
                per_file[fname]["skipped"] += 1

    # Collect failure blocks
    in_failure = False
    failure_buf = []
    for line in lines:
        if line.startswith("FAILED ") or line.startswith("ERROR "):
            failures.append(line)
        if line.startswith("_ ") and line.endswith(" _"):
            if failure_buf:
                failures.append("\n".join(failure_buf))
                failure_buf = []
            in_failure = True
        if in_failure:
            failure_buf.append(line)

    summary_line = ""
    for line in reversed(lines):
        if "passed" in line or "failed" in line:
            summary_line = line.strip()
            break

    return {
        "per_file": per_file,
        "failures": failures,
        "summary_line": summary_line,
        "returncode": result.returncode,
        "raw_output": output,
    }


# ===========================================================================
# Sidebar navigation
# ===========================================================================

PAGES = [
    "🏠  Project Overview",
    "🔬  CP1: Reference Behavior",
    "🔍  Ambiguity Detector",
    "⚖️  CP2: Policy Comparison",
    "🧪  Experiment Lab",
    "✅  Conformance Tests",
    "📋  Diagnostic Report",
    "📘  CP1 Gates & Evidence",
]

with st.sidebar:
    st.markdown("""
    <div style="padding:1rem 0 0.5rem 0;">
      <p style="font-size:1.1rem;font-weight:700;color:#e2e8f0;margin:0;">
        🔐 AAE Dashboard
      </p>
      <p style="font-size:0.78rem;color:#5a7a9e;margin:0.2rem 0 0 0;">
        Capstone Project · CP1 evidence
      </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    page = st.radio("Navigation", PAGES, label_visibility="collapsed")
    st.caption("CP1 O1/O2: reference evidence. CP2 detector, policy, and integrated contribution: Planned / prototype.")
    st.markdown("---")

    import sklearn, scipy
    st.markdown(f"""
    <div style="font-size:0.74rem;color:#4a6a8a;line-height:1.8">
      <b style="color:#6a8aaa;">Environment</b><br>
      sklearn {sklearn.__version__}<br>
      numpy {np.__version__}<br>
      pandas {pd.__version__}<br>
      scipy {scipy.__version__}
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f"""
    <div style="font-size:0.7rem;color:#3a5a7a;margin-top:1rem;">
      scikit-learn issue #34549
    </div>
    """, unsafe_allow_html=True)


# ===========================================================================
# PAGE 1 — Project Overview
# ===========================================================================

if page == PAGES[0]:
    _hero(
        "Ambiguity-Aware Categorical Encoder",
        "Safe Inverse Decoding for One-Hot Encoded Categorical Data",
    )

    # ── Problem statement ─────────────────────────────────────────────────
    _section("Problem Statement")
    st.markdown("""
    <div class="card card-amber">
      <p style="color:#fbbf24;font-weight:600;margin:0 0 0.5rem 0;">
        ⚠&nbsp; scikit-learn Issue #34549
      </p>
      <p style="color:#d1c4a0;margin:0;line-height:1.7;">
        When <code>drop='first'</code> is combined with
        <code>handle_unknown='ignore'</code>, an all-zero encoded vector may
        represent <b>either</b> a dropped known category <b>or</b> an unseen
        category. During <code>inverse_transform</code>, the decoder silently
        returns the <em>dropped</em> category label — producing incorrect
        predictions with no warning.
      </p>
    </div>
    """, unsafe_allow_html=True)

    # ── Architecture ──────────────────────────────────────────────────────
    col_arch, col_comp = st.columns([1, 1], gap="large")

    with col_arch:
        _section("System Architecture")
        steps = [
            ("Input Data", "seeded categorical fixtures"),
            ("OneHotEncoder.fit()", "pinned scikit-learn 1.6.1"),
            ("transform()", "dense and sparse reference cases"),
            ("inverse_transform()", "actual output and exceptions"),
            ("Independent Oracle", "original fixture labels"),
            ("CP1 Evidence", "KPIs, failures, resources"),
        ]
        flow_html = '<div class="arch-flow">'
        for i, (name, sub) in enumerate(steps):
            flow_html += f"""
            <div class="arch-node">
              <b>{name}</b>
              <span style="display:block;font-size:0.72rem;color:#4a6a8a;margin-top:2px;">{sub}</span>
            </div>"""
            if i < len(steps) - 1:
                flow_html += '<div class="arch-arrow">↓</div>'
        flow_html += '</div>'
        st.markdown(flow_html, unsafe_allow_html=True)

    with col_comp:
        _section("Project Components")

        components = [
            ("CP1 O1/O2 — Reference Evidence", "green",
             "Dossier, source mapping, requirements, and measured scikit-learn behavior."),
            ("CP1 Gate 1", "amber",
             "Pending external stakeholder and independent reviewer confirmation."),
            ("CP1 Gate 2", "blue",
             "Reference matrix and test status are shown on the CP1 evidence page."),
            ("CP2 Contribution — Planned", "purple",
             "Detector, inverse policies, and integrated wrapper remain prototype work; not marked complete."),
        ]
        for name, color, desc in components:
            st.markdown(f"""
            <div class="card card-{color}" style="padding:1rem 1.25rem;margin-bottom:0.6rem;">
              <p style="font-weight:600;color:#c9d8ee;margin:0 0 0.25rem 0;">{name}</p>
              <p style="color:#5a7a9e;font-size:0.85rem;margin:0;">{desc}</p>
            </div>""", unsafe_allow_html=True)

    # ── Live statistics ───────────────────────────────────────────────────
    _section("Project Statistics (Live)")

    with st.spinner("Computing statistics from real implementation..."):
        M = _import_modules()
        AmbiguityAwareEncoder = M["AmbiguityAwareEncoder"]
        AmbiguityDetector = M["AmbiguityDetector"]

        # Count source lines
        def _count_lines(path):
            try:
                with open(path, encoding="utf-8") as f:
                    return sum(1 for _ in f)
            except Exception:
                return 0

        src_files = [
            os.path.join(_ROOT, "cp1_reference", fn)
            for fn in os.listdir(os.path.join(_ROOT, "cp1_reference"))
            if fn.endswith(".py")
        ] + [
            os.path.join(_ROOT, "cp2_contribution", fn)
            for fn in os.listdir(os.path.join(_ROOT, "cp2_contribution"))
            if fn.endswith(".py")
        ]
        total_src_lines = sum(_count_lines(f) for f in src_files)

        test_files = [
            f for f in os.listdir(os.path.join(_ROOT, "tests"))
            if f.startswith("test_") and f.endswith(".py")
        ]
        n_test_files = len(test_files)

        # Quick pytest count
        res = _run_pytest(["--collect-only", "-q"])
        collected = 0
        for line in (res.stdout + res.stderr).splitlines():
            m = re.search(r"(\d+)\s+test", line)
            if m:
                collected = int(m.group(1))
                break
        if collected == 0:
            # fallback: count from per-file verbose
            pres = _run_pytest_verbose()
            for fd in pres["per_file"].values():
                collected += fd["passed"] + fd["failed"] + fd["skipped"]

        # Count policies
        n_policies = len(M["AVAILABLE_POLICIES"])

        # Count drop modes
        n_drop_modes = 4  # None, first, if_binary, explicit

    cols = st.columns(5)
    with cols[0]: _metric_box(n_test_files, "Test Files")
    with cols[1]: _metric_box(collected, "Test Cases")
    with cols[2]: _metric_box(n_policies, "Ambiguity Policies")
    with cols[3]: _metric_box(n_drop_modes, "Drop Modes")
    with cols[4]: _metric_box(f"{total_src_lines:,}", "Source Lines")

    # ── Ambiguity visual ──────────────────────────────────────────────────
    _section("The Ambiguity Problem — Visual Explanation")

    st.markdown("""
    <div class="ambig-visual">
  ┌─────────────────────────┐   ┌─────────────────────────┐
  │  KNOWN DROPPED CATEGORY │   │    UNKNOWN CATEGORY     │
  │         "cat"           │   │         "fish"          │
  └───────────┬─────────────┘   └────────────┬────────────┘
              │  OneHotEncoder(drop='if_binary',│
              │  handle_unknown='ignore')       │
              ▼                                ▼
          <span class="ambig-highlight">  [ 0 ]                          [ 0 ]  </span>
              │                                │
              └──────────────┬─────────────────┘
                             ▼
                  <span class="ambig-highlight">IDENTICAL ENCODING</span>
                  inverse_transform cannot distinguish them

  ─────────────────────────────────────────────────────────
  CP2 Resolution:

  SENTINEL   → returns "&lt;AMBIGUOUS&gt;" instead of guessing
  PROVENANCE → uses transformation metadata to recover truth
  STRICT     → raises AmbiguousInverseError immediately
    </div>
    """, unsafe_allow_html=True)


# ===========================================================================
# PAGE 2 — CP1: Reference Behavior
# ===========================================================================

elif page == PAGES[1]:
    _hero(
        "CP1 — Reference Behavior",
        "Interactive reproduction of scikit-learn issue #34549",
    )

    M = _import_modules()
    OneHotEncoder = M["OneHotEncoder"]

    # ── Controls ──────────────────────────────────────────────────────────
    _section("Experiment Configuration")
    st.caption("CP1 O2 reference reproduction: outputs below come from the pinned raw scikit-learn encoder.")

    col_a, col_b, col_c = st.columns(3)

    with col_a:
        dataset = st.selectbox(
            "Dataset",
            ["Binary (cat / dog)", "Multi-category (4 labels)", "Multi-column"],
        )
    with col_b:
        drop_mode = st.selectbox(
            "Drop Strategy",
            ["None", "first", "if_binary", "explicit"],
        )
    with col_c:
        hu_mode = st.selectbox(
            "Unknown Handling",
            ["ignore", "error", "infrequent_if_exist", "warn"],
        )

    # Build training data based on selection
    if dataset == "Binary (cat / dog)":
        X_train = np.array([["cat"], ["cat"], ["dog"], ["dog"]])
        known_opts = ["cat", "dog"]
        unknown_opts = ["fish", "bird", "lizard"]
    elif dataset == "Multi-category (4 labels)":
        X_train = np.array([
            ["alpha"], ["alpha"], ["alpha"],
            ["beta"], ["beta"], ["beta"],
            ["gamma"], ["delta"], ["delta"], ["delta"],
        ])
        known_opts = ["alpha", "beta", "gamma", "delta"]
        unknown_opts = ["epsilon", "zeta", "eta"]
    else:
        X_train = np.array([
            ["blue", "M"], ["blue", "M"], ["blue", "M"],
            ["red", "S"], ["red", "S"], ["red", "S"],
            ["green", "L"],
        ])
        known_opts = ["red", "blue", "green"]
        unknown_opts = ["purple", "yellow", "orange"]

    col_k, col_u = st.columns(2)
    with col_k:
        known_val = st.selectbox("Known Category", known_opts)
    with col_u:
        unknown_val = st.selectbox("Unknown Category", unknown_opts)

    # Resolve drop parameter
    drop_param: object = None
    if drop_mode == "first":
        drop_param = "first"
    elif drop_mode == "if_binary":
        drop_param = "if_binary"
    elif drop_mode == "explicit":
        if dataset == "Multi-column":
            drop_param = [known_opts[0], "S"]
        else:
            drop_param = [known_opts[0]]
    else:
        drop_param = None

    if st.button("▶  FIT → TRANSFORM → INVERSE TRANSFORM", use_container_width=True):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")

                enc = OneHotEncoder(
                    drop=drop_param,
                    handle_unknown=hu_mode,
                    sparse_output=False,
                    min_frequency=2 if hu_mode in ("infrequent_if_exist", "warn") else None,
                )
                enc.fit(X_train)

                # Construct known, dropped-known, and unseen inputs from the fitted schema.
                if dataset == "Multi-column":
                    X_known = np.array([[known_val, "M"]])
                    X_unknown = np.array([[unknown_val, "XL"]])
                else:
                    X_known = np.array([[known_val]])
                    X_unknown = np.array([[unknown_val]])
                drop_indices = enc.drop_idx_
                dropped_values = []
                dropped_input_values = []
                if drop_indices is None:
                    dropped_indices = [None] * len(enc.categories_)
                else:
                    dropped_indices = list(drop_indices)
                for feature_idx, categories in enumerate(enc.categories_):
                    drop_index = dropped_indices[feature_idx]
                    if drop_index is None:
                        dropped_values.append(None)
                        dropped_input_values.append(categories[0])
                    else:
                        dropped_values.append(categories[drop_index])
                        dropped_input_values.append(categories[drop_index])
                X_dropped = np.asarray([dropped_input_values], dtype=object)
                has_dropped_category = any(value is not None for value in dropped_values)

                def _run_reference_case(values, label, expected):
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always")
                        try:
                            encoded = enc.transform(values)
                        except ValueError as exc:
                            return {
                                "input": values[0].tolist(),
                                "case": label,
                                "fitted_categories": [list(c) for c in enc.categories_],
                                "dropped_categories": dropped_values,
                                "encoded": f"ValueError: {exc}",
                                "inverse": "Not run",
                                "expected": expected,
                                "actual": f"ValueError during transform: {exc}",
                                "warning": " | ".join(str(item.message) for item in caught),
                            }, None, None
                        try:
                            decoded = enc.inverse_transform(encoded)
                            actual = decoded[0].tolist()
                        except ValueError as exc:
                            decoded = None
                            actual = f"ValueError during inverse_transform: {exc}"
                        row = {
                            "input": values[0].tolist(),
                            "case": label,
                            "fitted_categories": [list(c) for c in enc.categories_],
                            "dropped_categories": dropped_values,
                            "encoded": _format_array(encoded[0]),
                            "inverse": actual,
                            "expected": expected,
                            "actual": actual,
                            "warning": " | ".join(str(item.message) for item in caught),
                        }
                        return row, encoded, decoded

                known_expected = []
                infrequent_by_feature = getattr(
                    enc, "infrequent_categories_", [None] * len(enc.categories_)
                )
                for feature_idx, category in enumerate(X_known[0]):
                    infrequent = infrequent_by_feature[feature_idx]
                    known_expected.append(
                        "infrequent_sklearn"
                        if infrequent is not None and category in infrequent
                        else category
                    )
                dropped_expected = dropped_input_values if has_dropped_category else "No dropped category"
                if hu_mode == "error":
                    unknown_expected = "ValueError during transform"
                elif hu_mode in ("infrequent_if_exist", "warn"):
                    unknown_expected = [
                        "infrequent_sklearn"
                        if getattr(enc, "infrequent_categories_", [None] * len(enc.categories_))[i] is not None
                        else None
                        for i in range(len(enc.categories_))
                    ]
                else:
                    unknown_expected = [None] * len(enc.categories_)

                result_rows = []
                if has_dropped_category:
                    dropped_row, enc_dropped, dec_dropped = _run_reference_case(
                        X_dropped, "Known dropped", dropped_expected
                    )
                    result_rows.append(dropped_row)
                else:
                    enc_dropped = dec_dropped = None
                known_row, enc_known, dec_known = _run_reference_case(
                    X_known, "Known input", known_expected
                )
                unknown_row, enc_unknown, dec_unknown = _run_reference_case(
                    X_unknown, "Unknown input", unknown_expected
                )
                result_rows.extend([known_row, unknown_row])
                enc_unknown_ok = enc_unknown is not None
                unknown_error = unknown_row["actual"]

            # ── Schema info ────────────────────────────────────────────
            _section("Encoder Schema")

            schema_cols = st.columns(3)
            with schema_cols[0]:
                cats = [list(c) for c in enc.categories_]
                st.write("**Categories:**", cats)
            with schema_cols[1]:
                drop_idx = enc.drop_idx_
                if drop_idx is not None:
                    dropped = [enc.categories_[i][drop_idx[i]]
                               for i in range(len(drop_idx))]
                    st.write("**Dropped values:**", dropped)
                else:
                    st.write("**Drop:** None")
            with schema_cols[2]:
                st.write("**handle_unknown:**", hu_mode)

            # ── Encoding table ─────────────────────────────────────────
            _section("Encoding Results")

            st.dataframe(
                pd.DataFrame([
                    {
                        "Case": row["case"],
                        "Original input": row["input"],
                        "Fitted categories": row["fitted_categories"],
                        "Dropped category": row["dropped_categories"],
                        "Encoded output": row["encoded"],
                        "Inverse-transformed output": row["inverse"],
                        "Expected output": row["expected"],
                        "Actual output": row["actual"],
                        "Transform warning": row["warning"] or "None",
                    }
                    for row in result_rows
                ]),
                use_container_width=True,
                hide_index=True,
            )

            # ── Collision detection ─────────────────────────────────────
            if enc_unknown_ok and enc_dropped is not None and hu_mode == "ignore":
                dropped_enc_arr = enc_dropped[0]
                unknown_enc_arr = enc_unknown[0]
                vectors_identical = np.array_equal(dropped_enc_arr, unknown_enc_arr)

                if vectors_identical:
                    st.markdown("""
                    <div class="card card-red" style="margin-top:1rem;">
                      <p style="font-size:1.2rem;font-weight:700;color:#f87171;margin:0 0 0.5rem 0;">
                        🔴 AMBIGUITY DETECTED
                      </p>
                      <p style="color:#fca5a5;margin:0;line-height:1.7;">
                        The all-zero encoded vector for the <b>known dropped category</b>
                        and the <b>unknown category</b> is <b>identical</b>.
                        <code>inverse_transform</code> cannot distinguish them —
                        it will silently return the wrong label.
                      </p>
                    </div>
                    """, unsafe_allow_html=True)

                    col_v1, col_arr, col_v2 = st.columns([2, 1, 2])
                    with col_v1:
                        st.markdown(f"""
                        <div style="text-align:center;padding:1rem;
                             background:#1a2035;border-radius:8px;">
                          <p style="color:#94a3b8;font-size:0.8rem;margin:0;">Known Dropped</p>
                          <p style="font-size:1.1rem;font-weight:700;color:#4ade80;
                             font-family:monospace;margin:0.3rem 0;">"{dropped_input_values}"</p>
                          <p style="color:#64748b;font-size:0.75rem;margin:0;">category dropped during fit</p>
                        </div>""", unsafe_allow_html=True)
                    with col_arr:
                        st.markdown(f"""
                        <div style="text-align:center;padding:2rem 0;">
                          <p style="font-family:monospace;font-size:1.1rem;
                             color:#fbbf24;font-weight:700;margin:0;">
                            {_format_array(dropped_enc_arr)}
                          </p>
                          <p style="color:#ef4444;font-size:0.75rem;margin:0.2rem 0;">
                            ← SAME →
                          </p>
                          <p style="font-family:monospace;font-size:1.1rem;
                             color:#fbbf24;font-weight:700;margin:0;">
                            {_format_array(unknown_enc_arr)}
                          </p>
                        </div>""", unsafe_allow_html=True)
                    with col_v2:
                        st.markdown(f"""
                        <div style="text-align:center;padding:1rem;
                             background:#1a2035;border-radius:8px;">
                          <p style="color:#94a3b8;font-size:0.8rem;margin:0;">Unknown</p>
                          <p style="font-size:1.1rem;font-weight:700;color:#f87171;
                             font-family:monospace;margin:0.3rem 0;">"{X_unknown[0].tolist()}"</p>
                          <p style="color:#64748b;font-size:0.75rem;margin:0;">
                            not seen during training
                          </p>
                        </div>""", unsafe_allow_html=True)

                    st.caption(
                        "Expected inverse output for an ignored unknown is None; "
                        f"actual output: {unknown_row['actual']!r}."
                    )
            elif enc_unknown_ok and drop_param is not None and hu_mode != "ignore":
                st.info(
                    "This condition is shown for reference, but the canonical "
                    "dropped-known/unknown collision is specifically the "
                    "drop + handle_unknown='ignore' configuration."
                )

            elif hu_mode == "error":
                st.info("ℹ️ handle_unknown='error' raises ValueError before encoding — "
                        "no silent corruption possible in this mode.")

        except Exception as exc:
            st.error(f"Error: {exc}")
            import traceback
            st.code(traceback.format_exc())

    # ── Technical detail ──────────────────────────────────────────────────
    with st.expander("📖 Root Cause Explanation"):
        st.markdown("""
**Root Cause**

1. When `drop` is set, the encoder removes one column per feature during `transform`.
2. When `handle_unknown='ignore'`, unknown values produce an **all-zero** row
   (across the kept columns).
3. During `inverse_transform`, an all-zero row is interpreted as
   *"no active category among the kept columns"*, which the decoder maps to
   the **dropped category**.
4. There is no metadata or flag to distinguish *"was dropped"* from *"was unknown"*.

**Reference:** [scikit-learn issue #34549](https://github.com/scikit-learn/scikit-learn/issues/34549)
        """)


# ===========================================================================
# PAGE 3 — Ambiguity Detector
# ===========================================================================

elif page == PAGES[2]:
    _hero(
        "Ambiguity Detector",
        "Real-time per-cell ambiguity analysis using AmbiguityDetector",
    )
    st.info("CP2 contribution — Planned. This existing detector page is a prototype/reference aid, not an accepted CP1 deliverable.")

    M = _import_modules()
    AmbiguityAwareEncoder = M["AmbiguityAwareEncoder"]
    AmbiguityDetector = M["AmbiguityDetector"]
    OneHotEncoder = M["OneHotEncoder"]

    _section("Configuration")

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        det_drop = st.selectbox("Drop Strategy", ["first", "if_binary", "None"], key="det_drop")
    with col_b:
        det_hu = st.selectbox("Handle Unknown", ["ignore", "error"], key="det_hu")
    with col_c:
        det_sparse = st.checkbox("Sparse output", value=False, key="det_sparse")

    _section("Training Categories")
    raw_cats = st.text_input(
        "Enter categories (comma-separated)",
        value="alpha, beta, gamma, delta",
        key="det_cats",
    )
    cats = [c.strip() for c in raw_cats.split(",") if c.strip()]

    _section("Test Inputs")
    raw_test = st.text_input(
        "Enter test values (comma-separated, can include unknowns)",
        value="alpha, epsilon, beta, zeta",
        key="det_test",
    )
    test_vals = [v.strip() for v in raw_test.split(",") if v.strip()]

    if st.button("🔍  Run Ambiguity Detection", use_container_width=True):
        if len(cats) < 2:
            st.warning("Enter at least 2 categories.")
        elif not test_vals:
            st.warning("Enter at least one test value.")
        else:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")

                    X_train = np.array([[c] for c in cats])
                    drop_param = None if det_drop == "None" else det_drop

                    enc = OneHotEncoder(
                        drop=drop_param,
                        handle_unknown=det_hu,
                        sparse_output=det_sparse,
                    )
                    enc.fit(X_train)

                    detector = AmbiguityDetector(enc)

                    X_test = np.array([[v] for v in test_vals])

                    if det_hu == "error":
                        # Filter to known only
                        known_mask = [v in cats for v in test_vals]
                        X_test_safe = np.array([[v] for v, ok in zip(test_vals, known_mask) if ok])
                        if len(X_test_safe) == 0:
                            st.error("All test values are unknown and handle_unknown='error'.")
                            st.stop()
                        X_encoded = enc.transform(X_test_safe)
                        test_vals_used = [v for v, ok in zip(test_vals, known_mask) if ok]
                    else:
                        X_encoded = enc.transform(X_test)
                        test_vals_used = test_vals

                    ambig_mask = detector.detect(X_encoded)
                    counts = detector.count_ambiguities(X_encoded)

                # ── Summary metrics ─────────────────────────────────────
                _section("Detection Summary")
                m1, m2, m3, m4 = st.columns(4)
                with m1:
                    _metric_box(
                        "YES" if detector.is_ambiguity_possible() else "NO",
                        "Ambiguity Possible"
                    )
                with m2: _metric_box(counts["total_cells"], "Total Cells")
                with m3: _metric_box(counts["ambiguous_cells"], "Ambiguous Cells")
                with m4: _metric_box(counts["ambiguous_rows"], "Ambiguous Rows")

                # ── Per-row table ───────────────────────────────────────
                _section("Per-Row Analysis")
                if sparse.issparse(X_encoded):
                    X_enc_dense = X_encoded.toarray()
                else:
                    X_enc_dense = np.asarray(X_encoded)

                rows = []
                for i, val in enumerate(test_vals_used):
                    is_known = val in cats
                    is_ambig = bool(ambig_mask[i, 0]) if ambig_mask.shape[1] > 0 else False
                    enc_repr = _format_array(X_enc_dense[i])

                    if is_ambig:
                        status_html = _badge("🟡 AMBIGUOUS", "amber")
                    elif not is_known:
                        status_html = _badge("Unknown / Not ambiguous", "blue")
                    else:
                        status_html = _badge("🟢 SAFE", "green")

                    rows.append({
                        "Input": val,
                        "Known?": "✅" if is_known else "❌",
                        "Encoded": enc_repr,
                        "Ambiguous": "🟡 YES" if is_ambig else "🟢 NO",
                    })

                df_rows = pd.DataFrame(rows)
                st.dataframe(df_rows, use_container_width=True, hide_index=True)

                # ── Detailed report ─────────────────────────────────────
                _section("AmbiguityDetector Report")
                st.code(detector.report(X_encoded), language=None)

                # ── Configuration notes ─────────────────────────────────
                if drop_param is not None and det_hu == "ignore":
                    dropped_val = enc.categories_[0][enc.drop_idx_[0]]
                    st.markdown(f"""
                    <div class="card card-amber">
                      <b>Configuration produces ambiguity.</b><br>
                      Dropped category: <code>{dropped_val!r}</code><br>
                      Any unknown value encodes as all-zeros — identical to the
                      dropped category encoding. The AmbiguityDetector marks
                      these cells as ambiguous.
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown("""
                    <div class="card card-green">
                      <b>No ambiguity with this configuration.</b><br>
                      Ambiguity requires <code>drop ≠ None</code> AND
                      <code>handle_unknown='ignore'</code> simultaneously.
                    </div>
                    """, unsafe_allow_html=True)

            except Exception as exc:
                st.error(f"Error: {exc}")
                import traceback
                st.code(traceback.format_exc())


# ===========================================================================
# PAGE 4 — CP2: Policy Comparison
# ===========================================================================

elif page == PAGES[3]:
    _hero(
        "CP2 — Policy Comparison",
        "Three explicit ambiguity policies, same input, real implementation",
    )
    st.info("CP2 contribution — Planned. Policy outcomes are prototype comparisons; CP1 O2 acceptance evaluates raw scikit-learn behavior.")

    M = _import_modules()
    AmbiguityAwareEncoder = M["AmbiguityAwareEncoder"]
    AmbiguousInverseError = M["AmbiguousInverseError"]
    AMBIGUOUS_SENTINEL = M["AMBIGUOUS_SENTINEL"]
    UNKNOWN_SENTINEL = M["UNKNOWN_SENTINEL"]

    # ── Input configuration ───────────────────────────────────────────────
    _section("Experiment Input")

    col_a, col_b = st.columns(2)
    with col_a:
        pc_drop = st.selectbox(
            "Drop Strategy",
            ["if_binary", "first", "explicit"],
            key="pc_drop",
        )
        pc_cats_raw = st.text_input(
            "Training categories",
            value="cat, dog",
            key="pc_cats",
        )
        pc_cats = [c.strip() for c in pc_cats_raw.split(",") if c.strip()]
    with col_b:
        pc_known = st.text_input("Known dropped input", value="cat", key="pc_known")
        pc_unknown = st.text_input("Unknown input", value="fish", key="pc_unknown")

    if pc_drop == "explicit":
        drop_param = [pc_cats[0]] if pc_cats else ["cat"]
    else:
        drop_param = pc_drop

    if st.button("⚖️  Compare All Three Policies", use_container_width=True):
        if len(pc_cats) < 2:
            st.warning("Enter at least 2 training categories.")
        else:
            X_train = np.array([[c] for c in pc_cats])
            X_known = np.array([[pc_known]])
            X_unknown = np.array([[pc_unknown]])

            results = {}
            for policy_name in ["sentinel", "provenance", "strict"]:
                row = {}
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        enc = AmbiguityAwareEncoder(
                            drop=drop_param,
                            handle_unknown="ignore",
                            inverse_policy=policy_name,
                        )
                        enc.fit(X_train)

                        X_enc_k, prov_k = enc.transform(X_known)
                        X_enc_u, prov_u = enc.transform(X_unknown)

                        # Known (dropped)
                        try:
                            dec_k = enc.inverse_transform(X_enc_k, provenance=prov_k)
                            row["known_result"] = str(dec_k[0][0])
                            row["known_error"] = None
                        except AmbiguousInverseError as e:
                            row["known_result"] = None
                            row["known_error"] = str(e)[:120]

                        # Unknown
                        try:
                            dec_u = enc.inverse_transform(X_enc_u, provenance=prov_u)
                            row["unknown_result"] = str(dec_u[0][0])
                            row["unknown_error"] = None
                        except AmbiguousInverseError as e:
                            row["unknown_result"] = None
                            row["unknown_error"] = str(e)[:120]

                        row["encoded_known"] = _format_array(
                            X_enc_k.toarray()[0] if sparse.issparse(X_enc_k) else X_enc_k[0]
                        )
                        row["encoded_unknown"] = _format_array(
                            X_enc_u.toarray()[0] if sparse.issparse(X_enc_u) else X_enc_u[0]
                        )
                        row["prov_k"] = prov_k
                        row["prov_u"] = prov_u
                        row["schema"] = enc.get_schema()
                        row["ambig"] = enc.detector_.count_ambiguities(X_enc_u)

                except Exception as exc:
                    row["error"] = str(exc)

                results[policy_name] = row

            # ── Three policy cards ──────────────────────────────────────
            _section("Policy Results")
            col1, col2, col3 = st.columns(3, gap="medium")

            POLICY_CONFIGS = {
                "sentinel": {
                    "color": "#f59e0b",
                    "bg": "#1c1a0a",
                    "border": "#854d0e",
                    "icon": "🟡",
                    "name": "SENTINEL POLICY",
                    "desc": "Returns <code>&lt;AMBIGUOUS&gt;</code> instead of guessing. "
                            "Makes ambiguity visible in the output stream without crashing."
                },
                "provenance": {
                    "color": "#3b82f6",
                    "bg": "#0a1020",
                    "border": "#1d4ed8",
                    "icon": "🔵",
                    "name": "PROVENANCE POLICY",
                    "desc": "Uses transformation metadata to recover the true original value. "
                            "Dropped categories are restored; unknowns are marked as "
                            "<code>&lt;UNKNOWN&gt;</code>."
                },
                "strict": {
                    "color": "#ef4444",
                    "bg": "#1a0a0a",
                    "border": "#991b1b",
                    "icon": "🔴",
                    "name": "STRICT POLICY",
                    "desc": "Raises <code>AmbiguousInverseError</code> immediately. "
                            "Fail-fast approach — prevents any silent corruption in "
                            "safety-critical pipelines."
                },
            }

            for col, policy_name in zip([col1, col2, col3],
                                         ["sentinel", "provenance", "strict"]):
                pc_cfg = POLICY_CONFIGS[policy_name]
                row = results.get(policy_name, {})
                if "error" in row:
                    col.error(f"{policy_name}: {row['error']}")
                    continue

                with col:
                    # Known result
                    known_display = (
                        row.get("known_result") or
                        f"🚫 {row.get('known_error','Error')[:60]}"
                    )
                    unknown_display = (
                        row.get("unknown_result") or
                        f"🚫 AmbiguousInverseError"
                    )

                    st.markdown(f"""
                    <div style="background:{pc_cfg['bg']};border:1px solid {pc_cfg['border']};
                         border-radius:10px;padding:1.25rem;height:100%;">
                      <p style="color:{pc_cfg['color']};font-size:0.85rem;font-weight:700;
                           text-transform:uppercase;letter-spacing:0.08em;margin:0 0 0.75rem 0;">
                        {pc_cfg['icon']}  {pc_cfg['name']}
                      </p>

                      <p style="color:#94a3b8;font-size:0.72rem;margin:0 0 0.2rem 0;">
                        Dropped known input: <code>"{pc_known}"</code>
                      </p>
                      <p style="font-family:monospace;font-size:1rem;font-weight:600;
                           color:{pc_cfg['color']};margin:0 0 0.75rem 0;
                           background:#00000040;padding:0.35rem 0.6rem;border-radius:4px;">
                        → {known_display}
                      </p>

                      <p style="color:#94a3b8;font-size:0.72rem;margin:0 0 0.2rem 0;">
                        Unknown input: <code>"{pc_unknown}"</code>
                      </p>
                      <p style="font-family:monospace;font-size:1rem;font-weight:600;
                           color:{pc_cfg['color']};margin:0 0 1rem 0;
                           background:#00000040;padding:0.35rem 0.6rem;border-radius:4px;">
                        → {unknown_display}
                      </p>

                      <p style="color:#64748b;font-size:0.78rem;line-height:1.5;margin:0;">
                        {pc_cfg['desc']}
                      </p>
                    </div>
                    """, unsafe_allow_html=True)

            # ── Comparison table ────────────────────────────────────────
            _section("Side-by-Side Comparison Table")

            table_rows = []
            for pol in ["sentinel", "provenance", "strict"]:
                row = results.get(pol, {})
                if "error" in row:
                    continue
                table_rows.append({
                    "Policy": pol.capitalize(),
                    "Ambiguous Input Encoded": row.get("encoded_unknown", "—"),
                    "Known Dropped → Decoded": (
                        row.get("known_result") or "⛔ Error"
                    ),
                    "Unknown → Decoded": (
                        row.get("unknown_result") or "⛔ AmbiguousInverseError"
                    ),
                    "Distinguishable?": (
                        "✅ YES"
                        if row.get("known_result") != row.get("unknown_result")
                        else "❌ NO"
                    ),
                })

            if table_rows:
                st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

            # ── Provenance deep-dive ────────────────────────────────────
            if "provenance" in results and "prov_k" in results["provenance"]:
                with st.expander("🔬 Provenance Record Deep-Dive"):
                    prov_k = results["provenance"]["prov_k"]
                    prov_u = results["provenance"]["prov_u"]

                    prov_data = []
                    for label, prov, val in [
                        (f"'{pc_known}' (dropped)", prov_k, pc_known),
                        (f"'{pc_unknown}' (unknown)", prov_u, pc_unknown),
                    ]:
                        cell = prov.get_cell(0, 0)
                        prov_data.append({
                            "Input": label,
                            "EncodingOrigin": cell.origin.value,
                            "original_value": str(cell.original_value),
                            "is_ambiguous": str(cell.is_ambiguous),
                        })

                    st.dataframe(pd.DataFrame(prov_data), use_container_width=True, hide_index=True)

            # ── Schema info ─────────────────────────────────────────────
            if "sentinel" in results and "schema" in results["sentinel"]:
                with st.expander("📐 Encoder Schema"):
                    schema = results["sentinel"]["schema"]
                    st.json(schema)


# ===========================================================================
# PAGE 5 — Experiment Lab
# ===========================================================================

elif page == PAGES[4]:
    _hero(
        "Experiment Lab",
        "Interactive full-pipeline experiment — configure, run, explore",
    )
    st.info("CP2 integrated encoder experiment — Planned prototype; not counted as CP1 reference evidence.")

    M = _import_modules()
    AmbiguityAwareEncoder = M["AmbiguityAwareEncoder"]
    AmbiguousInverseError = M["AmbiguousInverseError"]
    AMBIGUOUS_SENTINEL = M["AMBIGUOUS_SENTINEL"]
    UNKNOWN_SENTINEL = M["UNKNOWN_SENTINEL"]
    EncodingOrigin = M["EncodingOrigin"]

    # ── Sidebar controls ──────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("---")
        st.markdown("**⚙️ Lab Controls**")

        lab_drop = st.selectbox(
            "Drop Strategy",
            ["first", "if_binary", "None", "explicit"],
            key="lab_drop",
        )
        lab_hu = st.selectbox(
            "Unknown Handling",
            ["ignore", "error"],
            key="lab_hu",
        )
        lab_policy = st.selectbox(
            "Inverse Policy",
            ["sentinel", "provenance", "strict"],
            key="lab_policy",
        )
        lab_input_type = st.selectbox(
            "Input Type",
            ["NumPy", "Pandas DataFrame"],
            key="lab_input_type",
        )
        lab_sparse = st.checkbox("Sparse matrix output", value=False, key="lab_sparse")

        st.markdown("---")
        st.markdown("**📊 Dataset**")
        lab_cats_raw = st.text_input(
            "Training categories",
            value="alpha, beta, gamma, delta",
            key="lab_cats",
        )
        lab_cats = [c.strip() for c in lab_cats_raw.split(",") if c.strip()]

        lab_known = st.text_input("Known input", value="alpha", key="lab_known")
        lab_unknown = st.text_input("Unknown input", value="epsilon", key="lab_unknown")
        lab_include_missing = st.checkbox("Include None/missing value", False, key="lab_missing")

        run_btn = st.button("▶  RUN EXPERIMENT", use_container_width=True)

    if not run_btn:
        st.markdown("""
        <div class="card card-blue" style="margin-top:2rem;">
          <p style="color:#60a5fa;font-weight:600;margin:0 0 0.5rem 0;">
            👈 Configure the experiment in the sidebar
          </p>
          <p style="color:#4a6a8a;margin:0;">
            Select dataset, drop strategy, unknown-handling policy, and input type,
            then press <b>RUN EXPERIMENT</b> to see the full pipeline in action.
          </p>
        </div>
        """, unsafe_allow_html=True)
    else:
        if len(lab_cats) < 2:
            st.error("Enter at least 2 training categories.")
            st.stop()

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")

                drop_param = None if lab_drop == "None" else (
                    [lab_cats[0]] if lab_drop == "explicit" else lab_drop
                )

                # ── 1. INPUT DATA ───────────────────────────────────────
                tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs([
                    "1 Input", "2 Config", "3 Encoded Matrix",
                    "4 Schema", "5 Ambiguity", "6 Decoding",
                    "7 Policy Result", "8 Provenance",
                ])

                with tab1:
                    _section("Input Data")
                    test_vals = [lab_known, lab_unknown]
                    if lab_include_missing:
                        test_vals.append(None)

                    if lab_input_type == "NumPy":
                        X_train = np.array([[c] for c in lab_cats])
                        X_test_rows = [[v] for v in test_vals]
                        X_test = np.array(X_test_rows, dtype=object)
                        df_train = pd.DataFrame({"category": lab_cats})
                        df_test = pd.DataFrame({
                            "value": [str(v) if v is not None else "None"
                                      for v in test_vals]
                        })
                    else:
                        X_train = pd.DataFrame({"category": lab_cats})
                        X_test = pd.DataFrame({
                            "category": [str(v) if v is not None else None
                                         for v in test_vals]
                        })
                        df_train = X_train
                        df_test = X_test

                    col_tr, col_te = st.columns(2)
                    with col_tr:
                        st.write("**Training Data**")
                        st.dataframe(df_train, use_container_width=True, hide_index=True)
                    with col_te:
                        st.write("**Test Data**")
                        if isinstance(df_test, pd.DataFrame):
                            st.dataframe(df_test, use_container_width=True, hide_index=True)
                        else:
                            st.dataframe(pd.DataFrame({"value": [str(v) for v in test_vals]}),
                                         use_container_width=True, hide_index=True)

                with tab2:
                    _section("Encoder Configuration")
                    config = {
                        "drop": str(drop_param),
                        "handle_unknown": lab_hu,
                        "sparse_output": lab_sparse,
                        "inverse_policy": lab_policy,
                        "input_type": lab_input_type,
                    }
                    st.json(config)

                # ── Fit + transform ─────────────────────────────────────
                enc = AmbiguityAwareEncoder(
                    drop=drop_param,
                    handle_unknown=lab_hu,
                    sparse_output=lab_sparse,
                    inverse_policy=lab_policy,
                )
                enc.fit(X_train)
                X_enc, prov = enc.transform(X_test)

                with tab3:
                    _section("Encoded Matrix")
                    if sparse.issparse(X_enc):
                        X_display = X_enc.toarray()
                        st.caption("Sparse matrix (shown as dense for display)")
                    else:
                        X_display = np.asarray(X_enc)

                    feature_cols = []
                    for fi, cats in enumerate(enc.categories_):
                        dropped_idx = None
                        if enc.drop_idx_ is not None and enc.drop_idx_[fi] is not None:
                            dropped_idx = enc.drop_idx_[fi]
                        for ci, cat in enumerate(cats):
                            if dropped_idx is not None and ci == dropped_idx:
                                continue
                            feature_cols.append(f"F{fi}:{cat}")

                    df_enc = pd.DataFrame(X_display, columns=feature_cols[:X_display.shape[1]])
                    df_enc.insert(0, "Input", [str(v) for v in test_vals])
                    st.dataframe(df_enc, use_container_width=True, hide_index=True)

                with tab4:
                    _section("Encoder Schema")
                    schema = enc.get_schema()
                    col_s1, col_s2 = st.columns(2)
                    with col_s1:
                        st.json({
                            "n_features": schema["n_features"],
                            "column_names": schema["column_names"],
                            "drop": schema["drop"],
                            "handle_unknown": schema["handle_unknown"],
                            "ambiguity_possible": schema["ambiguity_possible"],
                        })
                    with col_s2:
                        for f in schema["features"]:
                            st.markdown(f"""
                            <div class="card card-blue" style="padding:0.75rem 1rem;margin-bottom:0.4rem;">
                              <b>Feature {f['index']}</b> — {f['n_categories']} categories<br>
                              <span style="color:#7890b2;font-size:0.82rem;">
                                Dropped: <code>{f['dropped_value']!r}</code>
                              </span>
                            </div>
                            """, unsafe_allow_html=True)

                with tab5:
                    _section("Ambiguity Analysis")
                    det = enc.detector_
                    ambig_mask = det.detect(X_enc)
                    counts = det.count_ambiguities(X_enc)

                    mc1, mc2, mc3 = st.columns(3)
                    with mc1: _metric_box(counts["ambiguous_cells"], "Ambiguous Cells")
                    with mc2: _metric_box(counts["ambiguous_rows"], "Ambiguous Rows")
                    with mc3: _metric_box(counts["total_cells"], "Total Cells")

                    st.code(det.report(X_enc), language=None)

                    ambig_df = pd.DataFrame(
                        ambig_mask,
                        index=[str(v) for v in test_vals],
                        columns=[f"Feature {i}" for i in range(ambig_mask.shape[1])],
                    )
                    st.dataframe(ambig_df, use_container_width=True)

                with tab6:
                    _section("Inverse Decoding")
                    try:
                        decoded = enc.inverse_transform(X_enc, provenance=prov)
                        dec_error = None
                    except AmbiguousInverseError as e:
                        decoded = None
                        dec_error = str(e)

                    if dec_error:
                        st.error(f"AmbiguousInverseError (strict policy): {dec_error}")
                    else:
                        rows_dec = []
                        for i, inp in enumerate(test_vals):
                            rows_dec.append({
                                "Input": str(inp),
                                "Decoded": str(list(decoded[i])),
                                "Ambiguous Row": "🟡" if bool(np.any(ambig_mask[i])) else "🟢",
                            })
                        st.dataframe(pd.DataFrame(rows_dec), use_container_width=True, hide_index=True)

                with tab7:
                    _section("Policy Result")
                    if dec_error:
                        st.markdown(f"""
                        <div class="card card-red">
                          <p style="font-weight:700;color:#f87171;margin:0 0 0.3rem 0;">
                            🔴 STRICT REJECTION
                          </p>
                          <p style="color:#fca5a5;font-family:monospace;font-size:0.85rem;margin:0;">
                            {dec_error}
                          </p>
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        color_map = {
                            "sentinel": "amber", "provenance": "blue", "strict": "red"
                        }
                        card_color = color_map.get(lab_policy, "blue")
                        for i, (inp, row) in enumerate(zip(test_vals, decoded)):
                            ambig = bool(np.any(ambig_mask[i]))
                            result_vals = list(row)
                            icon = "🟡" if ambig else "🟢"
                            st.markdown(f"""
                            <div class="card card-{card_color}"
                                 style="padding:0.75rem 1rem;margin-bottom:0.4rem;">
                              <span style="color:#94a3b8;font-size:0.8rem;">
                                Input: <code>"{inp}"</code>
                              </span> {icon}<br>
                              <span style="font-family:monospace;font-size:0.95rem;
                                   font-weight:600;color:#c9d8ee;">
                                → {result_vals}
                              </span>
                            </div>
                            """, unsafe_allow_html=True)

                with tab8:
                    _section("Provenance Record")
                    prov_summary = prov.summary()
                    st.json(prov_summary)

                    prov_rows = []
                    for i, inp in enumerate(test_vals):
                        for j in range(prov.n_features):
                            cell = prov.get_cell(i, j)
                            prov_rows.append({
                                "Sample": str(inp),
                                "Feature": j,
                                "EncodingOrigin": cell.origin.value,
                                "original_value": str(cell.original_value),
                                "is_ambiguous": cell.is_ambiguous,
                            })

                    st.dataframe(pd.DataFrame(prov_rows), use_container_width=True, hide_index=True)

        except Exception as exc:
            st.error(f"Experiment failed: {exc}")
            import traceback
            st.code(traceback.format_exc())


# ===========================================================================
# PAGE 6 — Conformance Test Dashboard
# ===========================================================================

elif page == PAGES[5]:
    _hero(
        "Conformance Test Dashboard",
        "Live execution of the full O5 acceptance test suite",
    )

    st.info(
        "CP2 prototype conformance tests. Click **Run Tests** to execute the real pytest suite. "
        "Results come directly from subprocess output — nothing is hardcoded."
    )

    col_btn, col_cov = st.columns([2, 1])
    with col_btn:
        run_tests = st.button("🧪  Run Tests Now", use_container_width=True)
    with col_cov:
        show_cov = st.checkbox("Coverage report", value=False)

    if run_tests:
        with st.spinner("Running pytest… this takes a few seconds."):
            t0 = time.time()
            verbose_results = _run_pytest_verbose()
            elapsed = time.time() - t0

        # ── Summary metrics ───────────────────────────────────────────────
        per_file = verbose_results["per_file"]
        summary_line = verbose_results["summary_line"]

        total_passed = sum(f["passed"] for f in per_file.values())
        total_failed = sum(f["failed"] for f in per_file.values())
        total_skipped = sum(f["skipped"] for f in per_file.values())
        total_tests = total_passed + total_failed + total_skipped

        # Extract warning count from summary line
        w_match = re.search(r"(\d+)\s+warning", summary_line)
        total_warnings = int(w_match.group(1)) if w_match else 0

        _section("Test Run Summary")
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        with c1: _metric_box(total_tests, "Total Tests")
        with c2: _metric_box(total_passed, "Passed")
        with c3: _metric_box(total_failed, "Failed")
        with c4: _metric_box(total_skipped, "Skipped")
        with c5: _metric_box(total_warnings, "Warnings")
        with c6: _metric_box(f"{elapsed:.1f}s", "Duration")

        if total_failed == 0:
            st.success(f"✅ All {total_tests} tests passed  ·  {summary_line}")
        else:
            st.error(f"❌ {total_failed} test(s) failed  ·  {summary_line}")

        # ── Per-file results ──────────────────────────────────────────────
        _section("Per-File Results")

        for fname in sorted(per_file.keys()):
            fd = per_file[fname]
            file_total = fd["passed"] + fd["failed"] + fd["skipped"]
            all_pass = fd["failed"] == 0
            badge_color = "green" if all_pass else "red"
            badge_txt = "PASS" if all_pass else f"FAIL ({fd['failed']})"

            with st.expander(
                f"{'✅' if all_pass else '❌'}  {fname}  "
                f"— {fd['passed']}/{file_total} passed",
                expanded=not all_pass,
            ):
                test_rows = []
                for t in fd["tests"]:
                    icon = {"PASSED": "✅", "FAILED": "❌", "SKIPPED": "⏭️", "ERROR": "🔴"}.get(
                        t["status"], "?"
                    )
                    test_rows.append({"Test": t["name"], "Status": f"{icon} {t['status']}"})
                if test_rows:
                    st.dataframe(pd.DataFrame(test_rows), use_container_width=True, hide_index=True)

        # ── Failures ──────────────────────────────────────────────────────
        if total_failed > 0:
            _section("Failure Details")
            st.code(verbose_results["raw_output"][-3000:], language=None)

        # ── Coverage ──────────────────────────────────────────────────────
        if show_cov:
            with st.spinner("Running with coverage…"):
                cov_result = _run_pytest(["--cov=cp2_contribution", "--cov=cp1_reference",
                                          "--cov-report=term-missing"])
            _section("Coverage Report")
            st.code(cov_result.stdout[-4000:], language=None)

    else:
        # Show test file list without running
        _section("Test Files")
        tests_dir = os.path.join(_ROOT, "tests")
        test_files = sorted(
            f for f in os.listdir(tests_dir)
            if f.startswith("test_") and f.endswith(".py")
        )

        for tf in test_files:
            acc_map = {
                "test_binary_collision.py": "Binary collision (O5)",
                "test_multi_drop.py":       "Multiple dropped categories (O5)",
                "test_sparse_dense.py":     "Sparse/dense matrices (O5)",
                "test_pandas_numpy.py":     "Pandas/NumPy + missing values (O5)",
                "test_persistence.py":      "Model persistence (O5)",
                "test_round_trip.py":       "Unambiguous round-trip (O5)",
                "test_conformance.py":      "Full conformance suite",
            }
            label = acc_map.get(tf, "Additional tests")
            st.markdown(f"""
            <div class="test-row">
              <span class="test-name">📄 {tf}</span>
              <span style="color:#5a7a9e;font-size:0.78rem;">{label}</span>
            </div>
            """, unsafe_allow_html=True)


# ===========================================================================
# PAGE 7 — Diagnostic Report
# ===========================================================================

elif page == PAGES[6]:
    _hero(
        "Diagnostic Report",
        "Live report generation from cp2_contribution.diagnostic_report",
    )
    st.info("CP2 diagnostic-report prototype — Planned; generated output is not CP1 Gate 1 approval evidence.")

    M = _import_modules()
    AmbiguityAwareEncoder = M["AmbiguityAwareEncoder"]
    AmbiguousInverseError = M["AmbiguousInverseError"]
    AMBIGUOUS_SENTINEL = M["AMBIGUOUS_SENTINEL"]
    UNKNOWN_SENTINEL = M["UNKNOWN_SENTINEL"]

    col_cfg1, col_cfg2 = st.columns(2)
    with col_cfg1:
        dr_cats_raw = st.text_input("Training categories", value="A, B, C", key="dr_cats")
        dr_cats = [c.strip() for c in dr_cats_raw.split(",") if c.strip()]
        dr_drop = st.selectbox("Drop", ["first", "if_binary", "None", "explicit"], key="dr_drop")
    with col_cfg2:
        dr_policy = st.selectbox("Policy", ["sentinel", "provenance", "strict"], key="dr_pol")
        dr_test_raw = st.text_input("Test inputs", value="A, D, B", key="dr_test")
        dr_test = [v.strip() for v in dr_test_raw.split(",") if v.strip()]

    gen_btn = st.button("📋  Generate Diagnostic Report", use_container_width=True)

    if gen_btn:
        if len(dr_cats) < 2:
            st.error("Enter at least 2 training categories.")
        else:
            with st.spinner("Running diagnostic…"):
                # Run the existing diagnostic_report module
                result = subprocess.run(
                    [sys.executable, "-m", "cp2_contribution.diagnostic_report"],
                    capture_output=True, text=True, cwd=_ROOT,
                    timeout=30,
                    env={**os.environ, "PYTHONPATH": _ROOT, "PYTHONIOENCODING": "utf-8"},
                )

                # Also compute live results for the user's custom config
                drop_param = None if dr_drop == "None" else (
                    [dr_cats[0]] if dr_drop == "explicit" else dr_drop
                )

                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")

                        enc = AmbiguityAwareEncoder(
                            drop=drop_param,
                            handle_unknown="ignore",
                            inverse_policy=dr_policy,
                        )
                        X_train = np.array([[c] for c in dr_cats])
                        enc.fit(X_train)

                        X_test = np.array([[v] for v in dr_test])
                        X_enc, prov = enc.transform(X_test)
                        schema = enc.get_schema()
                        counts = enc.detector_.count_ambiguities(X_enc)

                        try:
                            decoded = enc.inverse_transform(X_enc, provenance=prov)
                            dec_error = None
                        except AmbiguousInverseError as e:
                            decoded = None
                            dec_error = str(e)

                except Exception as e:
                    st.error(f"Failed to run encoder: {e}")
                    st.stop()

            # ── Encoder configuration ─────────────────────────────────────
            tab_live, tab_module = st.tabs(["📊 Live Report", "📄 Module Report"])

            with tab_live:
                _section("Encoder Configuration")
                cfg_cols = st.columns(4)
                with cfg_cols[0]:
                    st.metric("Drop", str(drop_param))
                with cfg_cols[1]:
                    st.metric("Handle Unknown", "ignore")
                with cfg_cols[2]:
                    st.metric("Policy", dr_policy)
                with cfg_cols[3]:
                    st.metric("Ambiguity Possible",
                              "✅ YES" if schema["ambiguity_possible"] else "❌ NO")

                # Schema
                _section("Schema")
                for f in schema["features"]:
                    st.markdown(f"""
                    <div class="card card-blue" style="padding:0.75rem 1rem;margin-bottom:0.4rem;">
                      <b>Feature {f['index']}</b> ·
                      {f['n_categories']} categories ·
                      dropped: <code>{f['dropped_value']!r}</code><br>
                      <span style="font-size:0.8rem;color:#4a6a8a;">
                        {f['categories']}
                      </span>
                    </div>
                    """, unsafe_allow_html=True)

                # Ambiguity stats
                _section("Ambiguity Statistics")
                ac1, ac2, ac3 = st.columns(3)
                with ac1: _metric_box(counts["total_cells"], "Total Cells")
                with ac2: _metric_box(counts["ambiguous_cells"], "Ambiguous Cells")
                with ac3: _metric_box(counts["ambiguous_rows"], "Ambiguous Rows")

                # Inverse results
                _section("Inverse Decoding Results")
                if dec_error:
                    st.error(f"AmbiguousInverseError: {dec_error}")
                else:
                    dec_rows = []
                    for i, val in enumerate(dr_test):
                        cell = prov.get_cell(i, 0)
                        dec_rows.append({
                            "Input": val,
                            "EncodingOrigin": cell.origin.value,
                            "is_ambiguous": cell.is_ambiguous,
                            "Decoded": str(decoded[i][0]) if decoded is not None else "—",
                        })
                    st.dataframe(pd.DataFrame(dec_rows), use_container_width=True, hide_index=True)

                # Provenance
                _section("Provenance Summary")
                st.json(prov.summary())

                # Download
                report_md = f"""# CP2 Diagnostic Report (Live)

Generated: {datetime.datetime.now().isoformat()}
scikit-learn: {sklearn.__version__}

## Configuration
- drop: {drop_param}
- handle_unknown: ignore
- policy: {dr_policy}
- ambiguity_possible: {schema['ambiguity_possible']}

## Schema
{json.dumps(schema, indent=2)}

## Ambiguity Counts
{json.dumps(counts, indent=2)}

## Provenance Summary
{json.dumps(prov.summary(), indent=2)}
"""
                st.download_button(
                    "⬇️  Download Diagnostic Report (.md)",
                    data=report_md,
                    file_name=f"diagnostic_report_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.md",
                    mime="text/markdown",
                )

            with tab_module:
                _section("cp2_contribution.diagnostic_report — Module Output")

                # Show the generated file if it exists
                report_path = os.path.join(_ROOT, "reports", "cp2_diagnostic_report.md")
                if os.path.exists(report_path):
                    with open(report_path, encoding="utf-8") as f:
                        report_content = f.read()
                    st.markdown(report_content)
                    st.download_button(
                        "⬇️  Download Module Report",
                        data=report_content,
                        file_name="cp2_diagnostic_report.md",
                        mime="text/markdown",
                    )
                else:
                    if result.returncode == 0 or "CP2 Diagnostic Report generated" in result.stdout:
                        st.success("Report generated successfully.")
                        st.code(result.stdout, language=None)
                    else:
                        st.warning("Module report not found. Module stdout:")
                        st.code(result.stdout + result.stderr, language=None)


# ===========================================================================
# PAGE 8 — CP1 Gates and Evidence
# ===========================================================================

elif page == PAGES[7]:
    from cp1_reference.reference_report import generate_report
    from cp1_reference.reproducible_baseline import run_baseline

    _hero(
        "CP1 Gates & Evidence",
        "Versioned problem dossier, reference baseline, and reviewer sign-off status",
    )

    st.warning(
        "**Gate 1: Pending.** External stakeholder/decision-owner confirmation "
        "and independent reviewer sign-off are not present in the evidence record."
    )

    dossier_path = os.path.join(_ROOT, "reports", "cp1_gate1_dossier.md")
    if not os.path.isfile(dossier_path):
        st.error(f"Required CP1 dossier was not found: {dossier_path}")
        st.stop()
    with open(dossier_path, encoding="utf-8") as dossier_file:
        dossier_text = dossier_file.read()

    tab_dossier, tab_baseline = st.tabs(["Gate 1 · Dossier", "Gate 2 · Baseline"])
    with tab_dossier:
        st.markdown(dossier_text)
        st.download_button(
            "Download CP1 Gate 1 dossier",
            data=dossier_text,
            file_name="cp1_gate1_dossier.md",
            mime="text/markdown",
        )
        st.link_button(
            "Open upstream scikit-learn issue #34549",
            "https://github.com/scikit-learn/scikit-learn/issues/34549",
        )

    with tab_baseline:
        report_path = os.path.join(_ROOT, "reports", "cp1_reference_report.md")
        json_path = os.path.join(_ROOT, "reports", "cp1_baseline.json")
        st.markdown(
            "Runs 96 seeded conditions across three fixture families, four drop "
            "modes, four unknown policies, and dense/CSR output. The oracle uses "
            "the original input labels, not the decoder output."
        )
        if st.button("Run CP1 experiments and test suite", type="primary"):
            with st.spinner("Executing the pinned matrix and full project test suite..."):
                baseline = run_baseline()
                report_path, json_path = generate_report(baseline=baseline)
                test_run = _run_pytest()
                test_counts = _parse_pytest_output(test_run.stdout, test_run.stderr)
            st.session_state["cp1_baseline_result"] = baseline
            st.session_state["cp1_validation_tests"] = {
                "returncode": test_run.returncode,
                "counts": test_counts,
                "output": test_run.stdout + test_run.stderr,
            }
            with open(report_path, encoding="utf-8") as report_file:
                st.session_state["cp1_baseline_report"] = report_file.read()
            with open(json_path, encoding="utf-8") as json_file:
                st.session_state["cp1_baseline_json"] = json_file.read()

        baseline = st.session_state.get("cp1_baseline_result")
        if baseline is None:
            st.info("Run CP1 experiments and tests to populate evidence and determine Gate 2 status.")
        else:
            test_status = st.session_state.get("cp1_validation_tests")
            experiment_complete = (
                len(baseline["condition_results"])
                == baseline["metadata"]["planned_conditions"]
                and baseline["summary_metrics"]["condition_coverage_pct"]["value"] == 100.0
            )
            metrics_complete = {
                "unknown_category_misdecode_rate_pct",
                "known_category_round_trip_accuracy_pct",
                "ambiguity_detection_recall_pct",
                "false_ambiguity_rate_pct",
                "memory_consumption_bytes",
                "execution_time_seconds",
            }.issubset(baseline["metrics"])
            failure_log_complete = (
                "observed_documented_contract_failures" in baseline["failure_log"]
                and "unexpected_failures" in baseline["failure_log"]
                and "expected_unknown_transform_rejections" in baseline["failure_log"]
                and not baseline["failure_log"]["unexpected_failures"]
            )
            tests_passed = test_status is not None and test_status["returncode"] == 0
            gate2_complete = all((
                experiment_complete,
                metrics_complete,
                failure_log_complete,
                tests_passed,
                os.path.isfile(report_path),
                os.path.isfile(json_path),
            ))
            gate_status_cols = st.columns(2)
            with gate_status_cols[0]:
                st.metric("Gate 1", "Pending")
                st.caption("Awaiting external stakeholder and independent reviewer confirmation.")
            with gate_status_cols[1]:
                st.metric("Gate 2", "Complete" if gate2_complete else "Pending")
                st.caption(
                    "Local O2 evidence and vertical slice are complete."
                    if gate2_complete
                    else "Run the experiment matrix and full tests; inspect any incomplete evidence below."
                )
            st.dataframe(
                pd.DataFrame([
                    {"Gate 2 evidence": "96-condition reference experiment", "Status": "Complete" if experiment_complete else "Pending"},
                    {"Gate 2 evidence": "Six baseline KPIs with sample/failure counts", "Status": "Complete" if metrics_complete else "Pending"},
                    {"Gate 2 evidence": "Expected and observed failure logs", "Status": "Complete" if failure_log_complete else "Pending"},
                    {
                        "Gate 2 evidence": "Full test suite",
                        "Status": (
                            f"Passed ({test_status['counts']['passed']})"
                            if tests_passed
                            else "Failed" if test_status is not None else "Not run"
                        ),
                    },
                    {"Gate 2 evidence": "Streamlit vertical slice and generated reports", "Status": "Complete" if os.path.isfile(report_path) and os.path.isfile(json_path) else "Pending"},
                ]),
                use_container_width=True,
                hide_index=True,
            )
            st.caption(
                f"{baseline['metadata']['baseline_version']} · "
                f"scikit-learn {baseline['metadata']['scikit_learn']} · "
                f"seed {baseline['metadata']['seed']} · "
                f"{baseline['metadata']['planned_conditions']} planned conditions"
            )
            metrics = list(baseline["metrics"].items())
            for start in range(0, len(metrics), 3):
                cols = st.columns(3)
                for col, (name, value) in zip(cols, metrics[start:start + 3]):
                    unit = value["unit"]
                    formatted_value = (
                        f"{value['value']:.2f}%"
                        if unit == "%"
                        else f"{value['value']:,} {unit}"
                        if unit == "bytes"
                        else f"{value['value']:.3f} {unit}"
                    )
                    with col:
                        st.metric(
                            name.removesuffix("_pct").removesuffix("_bytes").removesuffix("_seconds").replace("_", " ").title(),
                            formatted_value,
                            help=(
                                f"{value['definition']} "
                                f"Sample count: {value['sample_count']}. "
                                f"Failed conditions: {len(value['failed_conditions'])}."
                            ),
                        )
            st.dataframe(
                pd.DataFrame([
                    {
                        "KPI": name.removesuffix("_pct").removesuffix("_bytes").removesuffix("_seconds").replace("_", " ").title(),
                        "Sample count": value["sample_count"],
                        "Numerator / denominator": (
                            f"{value['numerator']} / {value['denominator']}"
                            if value["denominator"] is not None
                            else "Not applicable"
                        ),
                        "Failed condition count": len(value["failed_conditions"]),
                        "Failed conditions": value["failed_conditions"],
                    }
                    for name, value in metrics
                ]),
                use_container_width=True,
                hide_index=True,
            )

            _section("Measured collision — binary condition")
            collision = next(
                item for item in baseline["condition_results"]
                if item["condition"]
                == "binary|drop=if_binary|unknown=ignore|sparse=False"
            )
            st.dataframe(
                pd.DataFrame([
                    {
                        "Input": collision["known_inputs"][0][0],
                        "Encoded": collision["known_encoded"][0],
                        "Decoded": collision["known_decoded"][0][0],
                        "Oracle class": "known dropped",
                    },
                    {
                        "Input": collision["unknown_input"][0][0],
                        "Encoded": collision["unknown_encoded"][0],
                        "Decoded": collision["unknown_decoded"][0],
                        "Oracle class": "unseen",
                    },
                ]),
                width="stretch",
                hide_index=True,
            )
            st.error(
                "The unknown input and dropped known input collide, and the raw "
                "scikit-learn inverse decoder returns the dropped known label."
            )

            _section("Condition-wise results")
            st.dataframe(
                pd.DataFrame(baseline["condition_results"]),
                width="stretch",
                hide_index=True,
            )
            with st.expander("Failure log and resource profile"):
                st.json(baseline["failure_log"])
                st.json(baseline["resource_profile"])
            if test_status is not None:
                with st.expander("Full test-suite output"):
                    st.code(test_status["output"], language="text")

            st.download_button(
                "Download CP1 baseline report",
                data=st.session_state["cp1_baseline_report"],
                file_name="cp1_reference_report.md",
                mime="text/markdown",
            )
            st.download_button(
                "Download complete machine-readable evidence",
                data=st.session_state["cp1_baseline_json"],
                file_name="cp1_baseline.json",
                mime="application/json",
            )
