"""Great Expectations-based statistical/schema validation and drift detection for T5,
ADE, glaucoma, and synthetic data, run as the `data_quality` DVC stage after `validate`
(structural checks only; see validate_data.py) and before `data_report`.

Only derived scalar columns (lengths, counts) are ever handed to GX or written to
reports/ -- raw 'text'/'input'/'target'/label text never appears in any DataFrame, log
line, or report produced here. This is the primary privacy guarantee: even if GX's
result object included sample values, there would be no record text among them to
include. As defense in depth, every validation run also passes
RESULT_FORMAT={"result_format": "BASIC", "partial_unexpected_count": 0} to
ValidationDefinition.run() -- NOT to each Expectation's constructor, whose own
result_format kwarg GX Core 1.25.0 silently ignores (verified empirically: it has no
effect on the result's detail level, which defaults to something between GX's
documented SUMMARY and COMPLETE otherwise). "BASIC" alone still populates
partial_unexpected_list/partial_unexpected_counts with actual values; only
partial_unexpected_count=0 empties them while keeping unexpected_count. Even so,
summarize_validation_result() below only ever reads `.unexpected_count`, never
`.partial_unexpected_list`/`.unexpected_list`, as a third layer. GX_ANALYTICS_ENABLED
is disabled below, before `import great_expectations`, since GX's telemetry client can
initialize at import time.

Statistics are written to --stats-dir every run and compared against a baseline
committed under --baseline-dir. The baseline is never written by a normal run -- only
by `--accept-baseline DATASET [DATASET ...]`, invoked solely via `make
data-quality-baseline DATASETS=...` (see Makefile). `--accept-baseline` always takes
explicit dataset names (from BASELINE_DATASETS) and rewrites only those files --
bare `--accept-baseline` with no names refuses rather than silently overwriting every
committed baseline, since a run triggered by investigating one dataset's drift should
never also launder an unrelated one's. A failed expectation or drift beyond
params.yaml's documented tolerances fails this stage's exit code, which fires the
existing Slack alert (lablens.alerts, wired generically via the DAG's default_args)
the same way validate_data.py already does.

Runnable as: python -m lablens.data_quality [--t5-dir data/t5] [--ade-dir data/ade]
    [--glaucoma-dir data/glaucoma] [--synthetic-dir data/synthetic] [--params-path params.yaml]
    [--out reports/data_quality/data_quality_report.json]
    [--stats-dir reports/data_quality/stats] [--baseline-dir reports/data_quality/baseline]
    [--accept-baseline DATASET [DATASET ...]]
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("GX_ANALYTICS_ENABLED", "False")

import great_expectations as gx
import great_expectations.expectations as gxe
import pandas as pd
import yaml

from lablens.glaucoma_data import LABEL_FIELD_MAP
from lablens.t5_format import parse_medications

logger = logging.getLogger(__name__)

# GX logs its own context/datasource bookkeeping at INFO (e.g. "Created temporary
# directory ... for ephemeral docs site" on every gx.get_context() call) -- noise, not
# a real problem, so keep it at WARNING regardless of the root logger's level.
# great_expectations.data_context.types.base sets its OWN explicit level at import
# time, which short-circuits inheritance from the "great_expectations" logger above
# (confirmed empirically: it's the only great_expectations.* logger with a non-NOTSET
# level after a full run) -- silence it directly too.
logging.getLogger("great_expectations").setLevel(logging.WARNING)
logging.getLogger("great_expectations.data_context.types.base").setLevel(logging.WARNING)

RESULT_FORMAT = {"result_format": "BASIC", "partial_unexpected_count": 0}

# Valid --accept-baseline dataset names, in the order their baseline files are listed
# elsewhere in this module.
BASELINE_DATASETS: tuple[str, ...] = ("t5", "ade", "glaucoma", "synthetic")

# data/t5-mixed deliberately has no suite or baseline here. Its two sources have very
# different length distributions (real notes run 1,500-2,700 characters, synthetic
# documents 200-750), so a single set of min/max expectations over the combined frame
# would have to span both -- bounds so wide that nothing real could fail them, which reads
# as coverage while providing none. The mixed file is checked where the checks can
# actually bite instead: lablens.validate_data verifies every line parses, that its
# train/val splits are disjoint, and that it is a strict superset of the real training set
# (validate_mixed_is_superset_of_real -- the premise of the whole V2/V3 ablation), while
# its composition is tracked by the DVC metric reports/t5_mix_report.json.


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Duplicated from data_report.load_jsonl rather than imported, so this module has
    no import-time dependency on data_report.py's HF-revision constants."""
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


# --- Frame builders: raw JSONL -> flat scalar-only DataFrame ------------------------
# List-valued fields (drugs/dosages/labels) are reduced to counts/lengths here, since
# GX's pandas engine needs scalar columns -- this reduction is also the privacy
# boundary: no text ever enters a DataFrame. A missing/malformed field becomes None
# (-> NaN once in the DataFrame), never silently dropped, so ExpectColumnValuesToNotBeNull
# on the derived column *is* the "required fields non-null" check.


def build_t5_frame(train_path: Path, val_path: Path) -> pd.DataFrame:
    """One row per T5 example (train+val combined). Columns: input_length,
    target_length, n_medications (NaN iff target missing/unparseable -- validate_data.py
    already flags that separately; this is defense in depth, not a duplicate check)."""
    rows = []
    for record in _load_jsonl(train_path) + _load_jsonl(val_path):
        input_value = record.get("input")
        target_value = record.get("target")
        medications = parse_medications(target_value) if isinstance(target_value, str) else None
        rows.append(
            {
                "input_length": len(input_value) if isinstance(input_value, str) else None,
                "target_length": len(target_value) if isinstance(target_value, str) else None,
                "n_medications": len(medications) if medications is not None else None,
            }
        )
    return pd.DataFrame(rows, columns=["input_length", "target_length", "n_medications"])


def build_ade_frame(sentences_path: Path) -> pd.DataFrame:
    """One row per ADE sentence. Columns: text_length, n_drugs, n_dosages."""
    rows = []
    for record in _load_jsonl(sentences_path):
        text_value = record.get("text")
        drugs = record.get("drugs")
        dosages = record.get("dosages")
        rows.append(
            {
                "text_length": len(text_value) if isinstance(text_value, str) else None,
                "n_drugs": len(drugs) if isinstance(drugs, list) else None,
                "n_dosages": len(dosages) if isinstance(dosages, list) else None,
            }
        )
    return pd.DataFrame(rows, columns=["text_length", "n_drugs", "n_dosages"])


def build_glaucoma_frame(original_path: Path) -> pd.DataFrame:
    """One row per glaucoma sentence, from sentences_original.jsonl only (matches
    data_report.py's existing convention of treating "original" as canonical for label
    stats -- sentences_deduplicated.jsonl is a derived filter of the same records).
    Columns: text_length, n_labels."""
    rows = []
    for record in _load_jsonl(original_path):
        text_value = record.get("text")
        labels = record.get("labels")
        rows.append(
            {
                "text_length": len(text_value) if isinstance(text_value, str) else None,
                "n_labels": len(labels) if isinstance(labels, list) else None,
            }
        )
    return pd.DataFrame(rows, columns=["text_length", "n_labels"])


def build_glaucoma_label_frame(original_path: Path) -> pd.DataFrame:
    """One row per individual label triple (flattened, from sentences_original.jsonl).
    Columns: label_name, span_length, source_line (traceability only, never text). The
    only frame with a categorical vocabulary column -- label_name is a closed 9-value
    enum (glaucoma_data.LABEL_FIELD_MAP keys), never free text."""
    rows = []
    for record in _load_jsonl(original_path):
        source_line = record.get("source_line")
        labels = record.get("labels")
        if not isinstance(labels, list):
            continue
        for label in labels:
            if not isinstance(label, list) or len(label) != 3:
                rows.append({"label_name": None, "span_length": None, "source_line": source_line})
                continue
            start, end, name = label
            span_length = end - start if isinstance(start, int) and isinstance(end, int) else None
            rows.append(
                {"label_name": name, "span_length": span_length, "source_line": source_line}
            )
    return pd.DataFrame(rows, columns=["label_name", "span_length", "source_line"])


def build_synthetic_frame(train_path: Path, test_path: Path) -> pd.DataFrame:
    """One row per synthetic document (train+test combined, matching the t5 frame's
    train+val convention).

    Two files are deliberately excluded, for the same reason: invariance.jsonl is a
    fixed-size robustness set and documents_abbrev.jsonl a fixed-size abbreviation probe
    (every one of its documents carries every abbreviation axis by construction, so its
    length/medication distribution is narrow and deliberately unrepresentative). Neither
    is part of the generated-volume distribution these stats track, and folding either in
    would move the committed baseline without describing anything real.

    Columns: text_length, n_medications, n_non_prescriptions, n_distinct_drugs."""
    rows = []
    for record in _load_jsonl(train_path) + _load_jsonl(test_path):
        text_value = record.get("text")
        medications = record.get("medications")
        non_prescriptions = record.get("non_prescriptions")
        n_distinct_drugs = None
        if isinstance(medications, list):
            n_distinct_drugs = len({m.get("drug") for m in medications if isinstance(m, dict)})
        rows.append(
            {
                "text_length": len(text_value) if isinstance(text_value, str) else None,
                "n_medications": len(medications) if isinstance(medications, list) else None,
                "n_non_prescriptions": (
                    len(non_prescriptions) if isinstance(non_prescriptions, list) else None
                ),
                "n_distinct_drugs": n_distinct_drugs,
            }
        )
    return pd.DataFrame(
        rows, columns=["text_length", "n_medications", "n_non_prescriptions", "n_distinct_drugs"]
    )


# --- Suite builders: pure, parameterized by thresholds (never read params.yaml
# directly), so they stay unit-testable with tiny synthetic thresholds. -------------


def _resolve_context(context: Any = None) -> Any:
    """GX 1.x's ExpectationSuite.add_expectation() resolves an active Data Context
    through a process-global project manager -- it raises DataContextRequiredError if
    none has been created yet, even though the suite isn't registered with any
    particular context until it's explicitly added to one (context.suites.add() in
    _run_suite). Pass an existing `context` to reuse it -- main() creates exactly one
    and threads it through every build_*_suite/_run_suite call for a full run, instead
    of spinning up a new ephemeral context (and its temp "ephemeral docs site"
    directory) per suite. Omit it (as the tests do, each calling a builder in
    isolation) to create a fresh one; which ephemeral context ends up "current"
    globally doesn't matter, since suite registration always goes through the explicit
    context object, not that global pointer."""
    return context if context is not None else gx.get_context()


def build_t5_suite(thresholds: dict[str, float], context: Any = None) -> gx.ExpectationSuite:
    _resolve_context(context)
    suite = gx.ExpectationSuite(name="t5_suite")
    for column in ("input_length", "target_length", "n_medications"):
        suite.add_expectation(gxe.ExpectColumnValuesToNotBeNull(column=column))
    suite.add_expectation(
        gxe.ExpectColumnValuesToBeBetween(
            column="input_length",
            min_value=thresholds["input_length_min"],
            max_value=thresholds["input_length_max"],
        )
    )
    suite.add_expectation(
        gxe.ExpectColumnValuesToBeBetween(
            column="target_length",
            min_value=thresholds["target_length_min"],
            max_value=thresholds["target_length_max"],
        )
    )
    suite.add_expectation(
        gxe.ExpectColumnValuesToBeBetween(
            column="n_medications",
            min_value=thresholds["n_medications_min"],
            max_value=thresholds["n_medications_max"],
        )
    )
    return suite


def build_ade_suite(thresholds: dict[str, float], context: Any = None) -> gx.ExpectationSuite:
    _resolve_context(context)
    suite = gx.ExpectationSuite(name="ade_suite")
    for column in ("text_length", "n_drugs", "n_dosages"):
        suite.add_expectation(gxe.ExpectColumnValuesToNotBeNull(column=column))
    suite.add_expectation(
        gxe.ExpectColumnValuesToBeBetween(
            column="text_length",
            min_value=thresholds["text_length_min"],
            max_value=thresholds["text_length_max"],
        )
    )
    suite.add_expectation(
        gxe.ExpectColumnValuesToBeBetween(
            column="n_drugs",
            min_value=0,
            max_value=thresholds["n_drugs_max"],
        )
    )
    suite.add_expectation(
        gxe.ExpectColumnValuesToBeBetween(
            column="n_dosages",
            min_value=0,
            max_value=thresholds["n_dosages_max"],
        )
    )
    return suite


def build_glaucoma_suite(thresholds: dict[str, float], context: Any = None) -> gx.ExpectationSuite:
    _resolve_context(context)
    suite = gx.ExpectationSuite(name="glaucoma_suite")
    for column in ("text_length", "n_labels"):
        suite.add_expectation(gxe.ExpectColumnValuesToNotBeNull(column=column))
    suite.add_expectation(
        gxe.ExpectColumnValuesToBeBetween(
            column="text_length",
            min_value=thresholds["text_length_min"],
            max_value=thresholds["text_length_max"],
        )
    )
    suite.add_expectation(
        gxe.ExpectColumnValuesToBeBetween(
            column="n_labels",
            min_value=0,
            max_value=thresholds["n_labels_max"],
        )
    )
    return suite


def build_glaucoma_label_suite(
    thresholds: dict[str, float], context: Any = None
) -> gx.ExpectationSuite:
    _resolve_context(context)
    suite = gx.ExpectationSuite(name="glaucoma_label_suite")
    suite.add_expectation(gxe.ExpectColumnValuesToNotBeNull(column="label_name"))
    suite.add_expectation(
        gxe.ExpectColumnValuesToBeInSet(
            column="label_name",
            value_set=sorted(LABEL_FIELD_MAP),
        )
    )
    suite.add_expectation(
        gxe.ExpectColumnValuesToBeBetween(
            column="span_length",
            min_value=1,
            max_value=thresholds["max_span_length"],
        )
    )
    return suite


def build_synthetic_suite(thresholds: dict[str, float], context: Any = None) -> gx.ExpectationSuite:
    _resolve_context(context)
    suite = gx.ExpectationSuite(name="synthetic_suite")
    for column in ("text_length", "n_medications", "n_non_prescriptions", "n_distinct_drugs"):
        suite.add_expectation(gxe.ExpectColumnValuesToNotBeNull(column=column))
    suite.add_expectation(
        gxe.ExpectColumnValuesToBeBetween(
            column="text_length",
            min_value=thresholds["text_length_min"],
            max_value=thresholds["text_length_max"],
        )
    )
    suite.add_expectation(
        gxe.ExpectColumnValuesToBeBetween(
            # min_value is hardcoded 0, not threshold-driven: every renderer in
            # synthetic_templates.py emits at least one medication, unlike t5's
            # n_medications (where a "none" target is legitimately 0) -- matches the
            # ade/glaucoma suites' n_drugs/n_labels convention below.
            column="n_medications",
            min_value=0,
            max_value=thresholds["n_medications_max"],
        )
    )
    suite.add_expectation(
        gxe.ExpectColumnValuesToBeBetween(
            column="n_non_prescriptions",
            min_value=0,
            max_value=thresholds["n_non_prescriptions_max"],
        )
    )
    suite.add_expectation(
        gxe.ExpectColumnValuesToBeBetween(
            column="n_distinct_drugs",
            min_value=0,
            max_value=thresholds["n_distinct_drugs_max"],
        )
    )
    return suite


def _run_suite(
    df: pd.DataFrame, suite: gx.ExpectationSuite, *, asset_name: str, context: Any = None
):
    """Each call needs a distinct asset_name -- GX requires unique names for data
    sources/assets/suites/validation definitions even within one context. Pass an
    existing `context` (as main() does, for all four suites in one run) to reuse it
    instead of spinning up a new ephemeral context per call; omit it to create a fresh
    one, as the tests do. A fresh ephemeral gx.get_context() is cheap either way: this
    is a once-per-run batch CLI over at most a few thousand rows, not a long-lived
    service.

    result_format is passed here, to .run() -- NOT to each Expectation's constructor,
    which GX Core 1.25.0 ignores (see module docstring)."""
    context = _resolve_context(context)
    data_source = context.data_sources.add_pandas(name=f"{asset_name}_datasource")
    data_asset = data_source.add_dataframe_asset(name=f"{asset_name}_asset")
    batch_definition = data_asset.add_batch_definition_whole_dataframe(f"{asset_name}_batch_def")
    registered_suite = context.suites.add(suite)
    validation_definition = context.validation_definitions.add(
        gx.ValidationDefinition(
            name=f"{asset_name}_validation", data=batch_definition, suite=registered_suite
        )
    )
    return validation_definition.run(
        batch_parameters={"dataframe": df}, result_format=RESULT_FORMAT
    )


def summarize_validation_result(name: str, result: Any) -> list[str]:
    """Counts-only violation strings for a failed GX result -- expectation type,
    column, and unexpected_count only, never sample values. This is a layer on top of
    RESULT_FORMAT (see module docstring): it only ever reads `.unexpected_count`, never
    `.partial_unexpected_list`/`.unexpected_list`."""
    if result is None or result.success:
        return []
    violations = []
    for expectation_result in result.results:
        if expectation_result.success:
            continue
        expectation_type = expectation_result.expectation_config.type
        column = expectation_result.expectation_config.kwargs.get("column")
        count = expectation_result.result.get("unexpected_count")
        violations.append(
            f"{name}: {expectation_type} on '{column}' failed ({count} unexpected values)"
        )
    return violations


# --- Statistics: counts, null rates, length quantiles, label distributions ----------


def _quantiles(series: pd.Series) -> dict[str, float | None]:
    clean = series.dropna()
    if clean.empty:
        return {"min": None, "p50": None, "p90": None, "p99": None, "max": None, "mean": None}
    return {
        "min": float(clean.min()),
        "p50": float(clean.quantile(0.5)),
        "p90": float(clean.quantile(0.9)),
        "p99": float(clean.quantile(0.99)),
        "max": float(clean.max()),
        "mean": float(clean.mean()),
    }


def _null_rates(df: pd.DataFrame, columns: tuple[str, ...]) -> dict[str, float]:
    if not len(df):
        return {c: 0.0 for c in columns}
    return {c: float(df[c].isna().mean()) for c in columns}


def compute_t5_quality_stats(df: pd.DataFrame) -> dict[str, Any]:
    n_medications_clean = df["n_medications"].dropna()
    share_with_medications = (
        float((n_medications_clean > 0).mean()) if len(n_medications_clean) else 0.0
    )
    return {
        "count": len(df),
        "null_rate": _null_rates(df, ("input_length", "target_length", "n_medications")),
        "length": {
            "input_length": _quantiles(df["input_length"]),
            "target_length": _quantiles(df["target_length"]),
        },
        "n_medications": _quantiles(df["n_medications"]),
        "share_with_medications": share_with_medications,
    }


def compute_ade_quality_stats(df: pd.DataFrame) -> dict[str, Any]:
    return {
        "count": len(df),
        "null_rate": _null_rates(df, ("text_length", "n_drugs", "n_dosages")),
        "length": {"text_length": _quantiles(df["text_length"])},
        "n_drugs": _quantiles(df["n_drugs"]),
        "n_dosages": _quantiles(df["n_dosages"]),
    }


def compute_glaucoma_quality_stats(
    sentence_df: pd.DataFrame, label_df: pd.DataFrame
) -> dict[str, Any]:
    total_labels = len(label_df)
    label_counts = label_df["label_name"].value_counts().to_dict() if total_labels else {}
    return {
        "count": len(sentence_df),
        "null_rate": _null_rates(sentence_df, ("text_length", "n_labels")),
        "length": {"text_length": _quantiles(sentence_df["text_length"])},
        "n_labels": _quantiles(sentence_df["n_labels"]),
        "total_label_entries": total_labels,
        "label_distribution": {
            str(name): {
                "count": int(count),
                "share": float(count / total_labels) if total_labels else 0.0,
            }
            for name, count in sorted(label_counts.items(), key=lambda kv: str(kv[0]))
        },
    }


def compute_synthetic_quality_stats(df: pd.DataFrame) -> dict[str, Any]:
    return {
        "count": len(df),
        "null_rate": _null_rates(
            df, ("text_length", "n_medications", "n_non_prescriptions", "n_distinct_drugs")
        ),
        "length": {"text_length": _quantiles(df["text_length"])},
        "n_medications": _quantiles(df["n_medications"]),
        "n_non_prescriptions": _quantiles(df["n_non_prescriptions"]),
        "n_distinct_drugs": _quantiles(df["n_distinct_drugs"]),
    }


# --- Drift comparison: current stats vs. committed baseline, given tolerances -------
# Pure functions over plain dicts -- directly unit-testable without JSONL/GX.


def _check_relative_drift(
    violations: list[str], label: str, current: float, baseline: float, rel_tol: float
) -> None:
    if baseline == 0:
        if current != 0:
            violations.append(f"{label}: baseline was 0, current is {current}")
        return
    rel_change = abs(current - baseline) / abs(baseline)
    if rel_change > rel_tol:
        violations.append(
            f"{label}: {baseline} -> {current} ({rel_change:.1%} change; tolerance {rel_tol:.1%})"
        )


def _check_absolute_drift(
    violations: list[str],
    label: str,
    current: float | None,
    baseline: float | None,
    abs_tol: float,
) -> None:
    if current is None or baseline is None:
        return
    diff = abs(current - baseline)
    if diff > abs_tol:
        violations.append(
            f"{label}: {baseline} -> {current} (abs diff {diff}; tolerance {abs_tol})"
        )


def compare_t5_stats(
    current: dict[str, Any], baseline: dict[str, Any], tolerances: dict[str, float]
) -> list[str]:
    violations: list[str] = []
    _check_relative_drift(
        violations, "t5.count", current["count"], baseline["count"], tolerances["count_rel_tol"]
    )
    for column in ("input_length", "target_length"):
        for quantile in ("p50", "p90"):
            _check_absolute_drift(
                violations,
                f"t5.length.{column}.{quantile}",
                current["length"][column][quantile],
                baseline["length"][column][quantile],
                tolerances["length_quantile_abs_tol"],
            )
    _check_absolute_drift(
        violations,
        "t5.share_with_medications",
        current["share_with_medications"],
        baseline["share_with_medications"],
        tolerances["share_abs_tol"],
    )
    return violations


def compare_ade_stats(
    current: dict[str, Any], baseline: dict[str, Any], tolerances: dict[str, float]
) -> list[str]:
    violations: list[str] = []
    _check_relative_drift(
        violations, "ade.count", current["count"], baseline["count"], tolerances["count_rel_tol"]
    )
    _check_absolute_drift(
        violations,
        "ade.length.text_length.p50",
        current["length"]["text_length"]["p50"],
        baseline["length"]["text_length"]["p50"],
        tolerances["length_quantile_abs_tol"],
    )
    return violations


def compare_glaucoma_stats(
    current: dict[str, Any], baseline: dict[str, Any], tolerances: dict[str, float]
) -> list[str]:
    violations: list[str] = []
    _check_relative_drift(
        violations,
        "glaucoma.count",
        current["count"],
        baseline["count"],
        tolerances["count_rel_tol"],
    )
    _check_absolute_drift(
        violations,
        "glaucoma.length.text_length.p50",
        current["length"]["text_length"]["p50"],
        baseline["length"]["text_length"]["p50"],
        tolerances["length_quantile_abs_tol"],
    )
    for name in LABEL_FIELD_MAP:
        current_share = current["label_distribution"].get(name, {}).get("share", 0.0)
        baseline_share = baseline["label_distribution"].get(name, {}).get("share", 0.0)
        _check_absolute_drift(
            violations,
            f"glaucoma.label_share.{name}",
            current_share,
            baseline_share,
            tolerances["share_abs_tol"],
        )
    return violations


def compare_synthetic_stats(
    current: dict[str, Any], baseline: dict[str, Any], tolerances: dict[str, float]
) -> list[str]:
    violations: list[str] = []
    _check_relative_drift(
        violations,
        "synthetic.count",
        current["count"],
        baseline["count"],
        tolerances["count_rel_tol"],
    )
    _check_absolute_drift(
        violations,
        "synthetic.length.text_length.p50",
        current["length"]["text_length"]["p50"],
        baseline["length"]["text_length"]["p50"],
        tolerances["length_quantile_abs_tol"],
    )
    return violations


# --- CLI -----------------------------------------------------------------------------


def load_data_quality_params(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)["data_quality"]


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=2)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Great Expectations-based schema/statistics checks and drift detection."
    )
    parser.add_argument("--t5-dir", type=Path, default=Path("data/t5"))
    parser.add_argument("--ade-dir", type=Path, default=Path("data/ade"))
    parser.add_argument("--glaucoma-dir", type=Path, default=Path("data/glaucoma"))
    parser.add_argument("--synthetic-dir", type=Path, default=Path("data/synthetic"))
    parser.add_argument("--params-path", type=Path, default=Path("params.yaml"))
    parser.add_argument(
        "--out", type=Path, default=Path("reports/data_quality/data_quality_report.json")
    )
    parser.add_argument("--stats-dir", type=Path, default=Path("reports/data_quality/stats"))
    parser.add_argument("--baseline-dir", type=Path, default=Path("reports/data_quality/baseline"))
    parser.add_argument(
        "--accept-baseline",
        nargs="*",
        default=None,
        metavar="DATASET",
        help=(
            "Overwrite the committed baseline for one or more datasets with current "
            f"stats (choices: {', '.join(BASELINE_DATASETS)}). Requires at least one "
            "name -- bare --accept-baseline with none refuses rather than rewriting "
            "every baseline. Never run as part of `dvc repro`/the Airflow DAG -- only "
            "via `make data-quality-baseline DATASETS=...`."
        ),
    )
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])

    t5_df = build_t5_frame(args.t5_dir / "train.jsonl", args.t5_dir / "val.jsonl")
    ade_df = build_ade_frame(args.ade_dir / "sentences.jsonl")
    glaucoma_df = build_glaucoma_frame(args.glaucoma_dir / "sentences_original.jsonl")
    glaucoma_label_df = build_glaucoma_label_frame(args.glaucoma_dir / "sentences_original.jsonl")
    synthetic_df = build_synthetic_frame(
        args.synthetic_dir / "documents_train.jsonl", args.synthetic_dir / "documents_test.jsonl"
    )

    t5_stats = compute_t5_quality_stats(t5_df)
    ade_stats = compute_ade_quality_stats(ade_df)
    glaucoma_stats = compute_glaucoma_quality_stats(glaucoma_df, glaucoma_label_df)
    synthetic_stats = compute_synthetic_quality_stats(synthetic_df)

    _write_json(args.stats_dir / "t5_stats.json", t5_stats)
    _write_json(args.stats_dir / "ade_stats.json", ade_stats)
    _write_json(args.stats_dir / "glaucoma_stats.json", glaucoma_stats)
    _write_json(args.stats_dir / "synthetic_stats.json", synthetic_stats)

    if args.accept_baseline is not None:
        # Deliberately short-circuits before any threshold/params.yaml parsing --
        # accepting a baseline never needs expectation thresholds, only the stats above.
        if not args.accept_baseline:
            print(
                "ERROR: --accept-baseline requires at least one dataset name -- it "
                "never rewrites every baseline by default. Choices: "
                f"{', '.join(BASELINE_DATASETS)}"
            )
            sys.exit(1)

        unknown = [name for name in args.accept_baseline if name not in BASELINE_DATASETS]
        if unknown:
            print(
                f"ERROR: unknown dataset(s) for --accept-baseline: {', '.join(unknown)}. "
                f"Choices: {', '.join(BASELINE_DATASETS)}"
            )
            sys.exit(1)

        stats_by_dataset = {
            "t5": t5_stats,
            "ade": ade_stats,
            "glaucoma": glaucoma_stats,
            "synthetic": synthetic_stats,
        }
        for name in args.accept_baseline:
            _write_json(args.baseline_dir / f"{name}_baseline.json", stats_by_dataset[name])
        print(
            f"Accepted current stats as new baseline for {', '.join(args.accept_baseline)} "
            f"in {args.baseline_dir}"
        )
        return

    config = load_data_quality_params(args.params_path)
    violations: list[str] = []

    # One context, reused for all four suites (their names -- t5_suite, ade_suite,
    # glaucoma_suite, glaucoma_label_suite -- are already distinct, so this is safe;
    # see _resolve_context's docstring).
    context = gx.get_context()
    suite_results: dict[str, Any] = {
        "t5": _run_suite(
            t5_df, build_t5_suite(config["t5"], context=context), asset_name="t5", context=context
        ),
        "ade": _run_suite(
            ade_df,
            build_ade_suite(config["ade"], context=context),
            asset_name="ade",
            context=context,
        ),
        "glaucoma_sentence": _run_suite(
            glaucoma_df,
            build_glaucoma_suite(config["glaucoma"], context=context),
            asset_name="glaucoma_sentence",
            context=context,
        ),
        "synthetic": _run_suite(
            synthetic_df,
            build_synthetic_suite(config["synthetic"], context=context),
            asset_name="synthetic",
            context=context,
        ),
    }
    if len(glaucoma_label_df):
        suite_results["glaucoma_label"] = _run_suite(
            glaucoma_label_df,
            build_glaucoma_label_suite(config["glaucoma"], context=context),
            asset_name="glaucoma_label",
            context=context,
        )
    else:
        suite_results["glaucoma_label"] = None
        logger.info("No labeled glaucoma sentences found; skipping glaucoma_label suite")

    for name, result in suite_results.items():
        violations += summarize_validation_result(name, result)

    baseline_paths = {
        "t5": args.baseline_dir / "t5_baseline.json",
        "ade": args.baseline_dir / "ade_baseline.json",
        "glaucoma": args.baseline_dir / "glaucoma_baseline.json",
        "synthetic": args.baseline_dir / "synthetic_baseline.json",
    }
    baseline: dict[str, Any] = {}
    for name, path in baseline_paths.items():
        if not path.exists():
            violations.append(
                f"{name}: no committed baseline at {path} -- run `make data-quality-baseline` once"
            )
        else:
            with open(path, encoding="utf-8") as f:
                baseline[name] = json.load(f)

    if "t5" in baseline:
        violations += compare_t5_stats(t5_stats, baseline["t5"], config["drift"])
    if "ade" in baseline:
        violations += compare_ade_stats(ade_stats, baseline["ade"], config["drift"])
    if "glaucoma" in baseline:
        violations += compare_glaucoma_stats(glaucoma_stats, baseline["glaucoma"], config["drift"])
    if "synthetic" in baseline:
        violations += compare_synthetic_stats(
            synthetic_stats, baseline["synthetic"], config["drift"]
        )

    report = {
        "ok": not violations,
        "violations": violations,
        "expectation_suite_success": {
            name: (result.success if result is not None else None)
            for name, result in suite_results.items()
        },
    }
    _write_json(args.out, report)

    print(f"Data quality check: {len(violations)} violation(s)")
    for violation in violations:
        print(f"  {violation}")
    print(f"Wrote {args.out}")

    if violations:
        sys.exit(1)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
