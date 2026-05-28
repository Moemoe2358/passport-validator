"""
evaluate.py
===========
**Role**: Batch evaluation, metrics, and experiment management.
Use this (not pipeline.py) when you want performance numbers or want to
compare runs over time.

Two operating modes
-------------------
**Scan mode** — no ground-truth labels; just run OCR + validation on a
folder of images and see what fires.

    python evaluate.py --scan --exp-name "sprint_3"
    python evaluate.py --scan --images-dir my_photos

**Evaluate mode** — compare predictions against a ground_truth.csv that
labels each image as genuine/tampered and specifies which rules must fire.

    python evaluate.py --gt tests/ground_truth_real.csv --exp-name "real_v2"
    python evaluate.py --verbose   # show per-case breakdown
    python evaluate.py --baselines-only   # instant — no API calls

Experiment outputs  (auto-created in experiments/exp_NNN_<name>_<ts>/)
-----------------------------------------------------------------------
    plan.md        What this run tests and why
    report.txt     Full terminal transcript
    results.csv    Per-image comparison table  (evaluate mode)
    summary.json   Raw metrics dict            (evaluate mode)
    summary.md     ★ Stakeholder-facing report — share this one

Key ground truth CSV columns
-----------------------------
    image_path       : relative path to image
    group            : genuine | high_risk | medium_risk | low_risk | edge_case | multi
    manipulation     : short tag describing the edit (or "none")
    expected_valid   : True / False
    rules_must_fail  : pipe-separated rule names that MUST fire
    rules_must_pass  : pipe-separated rule names that MUST NOT fire
    notes            : free text

Metrics computed
----------------
    Per-rule:
      Sensitivity (TPR) — proportion of must-fire cases that actually fire
      Specificity       — proportion of must-pass cases that correctly stay silent
      FPR               — 1 − Specificity

    Overall (binary genuine / tampered classification):
      Precision, Recall, F1, Accuracy
      Baselines: B1 Always-Flag, B2 Never-Flag, B3 MRZ-Only

ALL_RULES list
--------------
The constant ALL_RULES at the top of this file must stay in sync with the
check_name strings returned by passport_validator_greece.py.  Update it
whenever you add or rename a rule.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import sys
from collections import defaultdict, Counter
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Optional, TextIO

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from passport_ocr_greece import GreekPassportOCR
from passport_validator_greece import GreekPassportValidator, PassportValidationReport


# ──────────────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────────────

_GT_FILE = Path("tests/ground_truth.csv")
_IMAGES_DIR = Path("tests/images")
_RESULT_CSV = Path("evaluation_results.csv")
_SUMMARY_JSON = Path("evaluation_summary.json")
_REPORT_TXT = Path("evaluation_report.txt")
_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".jpge", ".webp"}


# ──────────────────────────────────────────────────────────────────────────────
# Tee: write to both terminal and file simultaneously
# ──────────────────────────────────────────────────────────────────────────────

class _Tee:
    """Forwards write() calls to multiple streams in parallel."""

    def __init__(self, *streams: TextIO):
        self._streams = streams

    def write(self, data: str) -> int:
        for s in self._streams:
            s.write(data)
        return len(data)

    def flush(self) -> None:
        for s in self._streams:
            s.flush()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.flush()

# Severity → display label
_SEVERITY_LABEL = {"error": "🔴 High Risk", "warning": "🟡 Medium Risk", "info": "🔵 Low Risk"}

# All rule names (must stay in sync with passport_validator_greece.py)
ALL_RULES = [
    "MRZ Line Length",
    "MRZ Line 1 Prefix",
    "MRZ Passport No. Check Digit",
    "MRZ Date of Birth Check Digit",
    "MRZ Expiry Date Check Digit",
    "Passport Number Format",
    "Passport Number Consistency",
    "Sex Field",
    "Date Ordering",
    "Height Anomaly",
    "Validity Period Length",
    "Non-Standard Validity Period",
    "Nationality vs Issuing Country",
    "Minor Independent Passport",
    "Passport Overdue for Renewal",
]


# ──────────────────────────────────────────────────────────────────────────────
# Data structures
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class GroundTruthCase:
    """A single ground-truth record."""
    image_path: Path
    group: str                       # genuine / high_risk / medium_risk / low_risk / edge_case / multi
    manipulation: str
    expected_valid: bool             # True = should pass, False = should be flagged
    rules_must_fail: list[str]       # rules that must fire (failed)
    rules_must_pass: list[str]       # rules that must not fire (may be empty)
    notes: str = ""


@dataclass
class CaseResult:
    """Evaluation result for a single test case."""
    case: GroundTruthCase
    skipped: bool = False
    skip_reason: str = ""
    actual_valid: Optional[bool] = None
    actual_failed_rules: list[str] = field(default_factory=list)
    # Comparison outcomes
    valid_match: Optional[bool] = None            # expected_valid == actual_valid
    missed_rules: list[str] = field(default_factory=list)       # should fire but didn't
    extra_rules: list[str] = field(default_factory=list)        # shouldn't fire but did (re: must_pass)
    must_pass_violated: list[str] = field(default_factory=list) # must_pass rules that fired


# ──────────────────────────────────────────────────────────────────────────────
# Ground truth loading
# ──────────────────────────────────────────────────────────────────────────────

def load_ground_truth(gt_path: Path) -> list[GroundTruthCase]:
    """Load ground truth from CSV; skip comment lines (starting with #)."""
    if not gt_path.exists():
        print(f"[Error] Ground truth file not found: {gt_path}", file=sys.stderr)
        sys.exit(2)

    cases: list[GroundTruthCase] = []
    with open(gt_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(
            (line for line in f if not line.strip().startswith("#"))
        )
        for row in reader:
            rules_must_fail = [
                r.strip() for r in row.get("rules_must_fail", "").split("|")
                if r.strip()
            ]
            rules_must_pass = [
                r.strip() for r in row.get("rules_must_pass", "").split("|")
                if r.strip()
            ]
            cases.append(GroundTruthCase(
                image_path=Path(row["image_path"]),
                group=row.get("group", "unknown"),
                manipulation=row.get("manipulation", ""),
                expected_valid=row.get("expected_valid", "True").strip().lower() == "true",
                rules_must_fail=rules_must_fail,
                rules_must_pass=rules_must_pass,
                notes=row.get("notes", ""),
            ))
    return cases


# ──────────────────────────────────────────────────────────────────────────────
# Single-case evaluation
# ──────────────────────────────────────────────────────────────────────────────

def evaluate_one(
    case: GroundTruthCase,
    ocr: GreekPassportOCR,
    validator: GreekPassportValidator,
    verbose: bool = False,
) -> CaseResult:
    """Run a single test case and return the result."""
    result = CaseResult(case=case)

    if not case.image_path.exists():
        result.skipped = True
        result.skip_reason = "Image file not found"
        return result

    # OCR
    try:
        passport_data = ocr.extract_from_image(case.image_path)
    except Exception as exc:
        result.skipped = True
        result.skip_reason = f"OCR failed: {exc}"
        return result

    # Validation
    report: PassportValidationReport = validator.validate(passport_data)
    result.actual_valid = report.is_valid
    result.actual_failed_rules = [r.check_name for r in report.results if not r.passed]

    # Comparison
    result.valid_match = (result.actual_valid == case.expected_valid)

    # Rules that should fire but didn't (missed detections)
    result.missed_rules = [
        r for r in case.rules_must_fail if r not in result.actual_failed_rules
    ]

    # Rules that should pass but fired (false alarms, relative to must_pass list)
    result.must_pass_violated = [
        r for r in case.rules_must_pass if r in result.actual_failed_rules
    ]

    if verbose:
        status = "✅" if (result.valid_match and not result.missed_rules and not result.must_pass_violated) else "❌"
        print(f"  {status} [{case.group}] {case.image_path.name}  —  {case.manipulation}")
        if result.missed_rules:
            print(f"       Missed rules: {result.missed_rules}")
        if result.must_pass_violated:
            print(f"       False alarm rules: {result.must_pass_violated}")

    return result


# ──────────────────────────────────────────────────────────────────────────────
# Metrics computation
# ──────────────────────────────────────────────────────────────────────────────

def compute_metrics(results: list[CaseResult]) -> dict:
    """
    Compute overall and per-rule evaluation metrics.

    Metric definitions
    ------------------
    For overall valid/invalid classification:
      TP = expected_valid=False and actual_valid=False  (correctly flagged tampered)
      TN = expected_valid=True  and actual_valid=True   (correctly passed genuine)
      FP = expected_valid=True  and actual_valid=False  (genuine flagged as tampered)
      FN = expected_valid=False and actual_valid=True   (tampered passport missed)

    For each rule (treating "should fire" as positive):
      TP = rule in rules_must_fail and rule fired
      FN = rule in rules_must_fail and rule did not fire (missed)
      TN = rule in rules_must_pass and rule did not fire
      FP = rule in rules_must_pass and rule fired (false alarm)
    """
    valid_results = [r for r in results if not r.skipped]
    skipped = len(results) - len(valid_results)

    # ── Overall metrics ───────────────────────────────────────────────────────
    tp = sum(1 for r in valid_results if not r.case.expected_valid and not r.actual_valid)
    tn = sum(1 for r in valid_results if r.case.expected_valid and r.actual_valid)
    fp = sum(1 for r in valid_results if r.case.expected_valid and not r.actual_valid)
    fn = sum(1 for r in valid_results if not r.case.expected_valid and r.actual_valid)

    precision = tp / (tp + fp) if (tp + fp) > 0 else None
    recall    = tp / (tp + fn) if (tp + fn) > 0 else None
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and (precision + recall) > 0
        else None
    )
    accuracy = (tp + tn) / len(valid_results) if valid_results else None

    # ── Per-rule metrics ──────────────────────────────────────────────────────
    rule_metrics: dict[str, dict] = {}
    for rule in ALL_RULES:
        r_tp = r_fn = r_tn = r_fp = 0
        for res in valid_results:
            should_fire = rule in res.case.rules_must_fail
            should_pass = rule in res.case.rules_must_pass
            did_fire = rule in res.actual_failed_rules
            if should_fire:
                if did_fire:
                    r_tp += 1
                else:
                    r_fn += 1
            if should_pass:
                if not did_fire:
                    r_tn += 1
                else:
                    r_fp += 1
        sensitivity = r_tp / (r_tp + r_fn) if (r_tp + r_fn) > 0 else None
        specificity = r_tn / (r_tn + r_fp) if (r_tn + r_fp) > 0 else None
        rule_metrics[rule] = {
            "TP": r_tp, "FN": r_fn, "TN": r_tn, "FP": r_fp,
            "sensitivity": sensitivity,   # recall: fired when it should
            "specificity": specificity,   # correctly silent when it should be
            "FPR": (1 - specificity) if specificity is not None else None,
        }

    # ── Per-group statistics ──────────────────────────────────────────────────
    group_stats: dict[str, dict] = defaultdict(lambda: {"total": 0, "pass": 0, "skip": 0})
    for res in results:
        g = res.case.group
        group_stats[g]["total"] += 1
        if res.skipped:
            group_stats[g]["skip"] += 1
        elif res.valid_match and not res.missed_rules and not res.must_pass_violated:
            group_stats[g]["pass"] += 1

    return {
        "total": len(results),
        "skipped": skipped,
        "evaluated": len(valid_results),
        "overall": {
            "TP": tp, "TN": tn, "FP": fp, "FN": fn,
            "precision": precision,
            "recall": recall,
            "F1": f1,
            "accuracy": accuracy,
        },
        "per_rule": rule_metrics,
        "per_group": dict(group_stats),
    }


# ──────────────────────────────────────────────────────────────────────────────
# Report printing
# ──────────────────────────────────────────────────────────────────────────────

def _pct(v: Optional[float]) -> str:
    return f"{v*100:.1f}%" if v is not None else "  N/A "


def print_report(metrics: dict, results: list[CaseResult]) -> None:
    """Print a formatted evaluation report to the terminal."""
    ov = metrics["overall"]
    print()
    print("=" * 70)
    print("Passport Validator — Evaluation Report")
    print("=" * 70)
    print(f"Test cases: {metrics['total']}  "
          f"(evaluated {metrics['evaluated']} / skipped {metrics['skipped']})")
    print()

    # Overall metrics
    print("[Overall Classification Metrics]")
    print(f"  Accuracy  : {_pct(ov['accuracy'])}")
    print(f"  Precision : {_pct(ov['precision'])}  "
          f"(of all flagged-invalid, fraction truly tampered)")
    print(f"  Recall    : {_pct(ov['recall'])}  "
          f"(of all tampered cases, fraction correctly identified)")
    print(f"  F1        : {_pct(ov['F1'])}")
    print(f"  TP={ov['TP']}  TN={ov['TN']}  FP={ov['FP']}  FN={ov['FN']}")
    print()

    # Per-group statistics
    print("[Results by Group]")
    print(f"  {'Group':20s}  {'Cases':>6}  {'Pass':>6}  {'Skip':>6}  {'Pass Rate':>9}")
    print("  " + "-" * 52)
    for group, stat in sorted(metrics["per_group"].items()):
        total = stat["total"]
        passed = stat["pass"]
        skip = stat["skip"]
        rate = passed / (total - skip) if (total - skip) > 0 else None
        print(f"  {group:20s}  {total:>6}  {passed:>6}  {skip:>6}  {_pct(rate):>9}")
    print()

    # Per-rule metrics
    print("[Per-Rule Metrics (Sensitivity / Specificity)]")
    print(f"  {'Rule':35s}  {'Sensitivity':>12}  {'Specificity':>12}  {'FPR':>8}  TP/FN  TN/FP")
    print("  " + "-" * 90)
    for rule, rm in metrics["per_rule"].items():
        if rm["TP"] + rm["FN"] + rm["TN"] + rm["FP"] == 0:
            continue  # rule not covered by ground truth — skip
        print(
            f"  {rule:35s}  {_pct(rm['sensitivity']):>12}  "
            f"{_pct(rm['specificity']):>12}  {_pct(rm['FPR']):>8}  "
            f"{rm['TP']}/{rm['FN']}    {rm['TN']}/{rm['FP']}"
        )
    print()

    # Cases requiring attention
    failed = [
        r for r in results
        if not r.skipped and (not r.valid_match or r.missed_rules or r.must_pass_violated)
    ]
    if failed:
        print("[Cases Requiring Attention]")
        for r in failed:
            print(f"  ❌ [{r.case.group}] {r.case.image_path.name}")
            if not r.valid_match:
                print(f"       is_valid: expected {r.case.expected_valid}, got {r.actual_valid}")
            if r.missed_rules:
                print(f"       Missed rules: {r.missed_rules}")
            if r.must_pass_violated:
                print(f"       False alarm rules: {r.must_pass_violated}")
    print("=" * 70)


# ──────────────────────────────────────────────────────────────────────────────
# Scan mode (no ground truth)
# ──────────────────────────────────────────────────────────────────────────────

def run_scan(
    images_dir: Path,
    ocr: "GreekPassportOCR",
    validator: "GreekPassportValidator",
) -> None:
    """
    Run OCR + validation on every image in a directory and print results.
    Output is written to sys.stdout (caller may redirect via _Tee).
    """
    images = sorted(p for p in images_dir.glob("*") if p.suffix.lower() in _IMAGE_EXTS)
    if not images:
        print(f"[Scan] No images found in {images_dir}.")
        return

    print(f"[Scan] Found {len(images)} image(s) in {images_dir}\n")

    SEVI = {"error": "🔴 High Risk", "warning": "🟡 Medium Risk", "info": "🔵 Low Risk"}
    all_results = []

    for img in images:
        print(f"{'='*60}")
        print(f"📄  {img.name}")
        print(f"{'='*60}")

        try:
            data = ocr.extract_from_image(img)
        except Exception as exc:
            print(f"  [OCR failed] {exc}\n")
            continue

        report = validator.validate(data)

        # Key OCR fields
        fields = [
            ("Passport No.", data.passport_number),
            ("Nationality",  data.nationality),
            ("Date of Birth", data.date_of_birth),
            ("Date of Issue", data.date_of_issue),
            ("Date of Expiry", data.date_of_expiry),
            ("Height",       data.height),
            ("Sex",          data.sex),
        ]
        printed_any = False
        for label, val in fields:
            if val:
                print(f"  {label:15s}: {val}")
                printed_any = True
        if printed_any:
            print()

        # Rule results
        failed = [r for r in report.results if not r.passed]
        if failed:
            for r in failed:
                print(f"  {SEVI[r.severity]}  [{r.check_name}]")
                print(f"           {r.message}")
        else:
            print("  ✅ All checks passed")

        conclusion = "✅ PASS" if report.is_valid else "❌ FAIL"
        print(
            f"\n  Verdict: {conclusion}  "
            f"(errors={len(report.errors)}  warnings={len(report.warnings)}  info={len(report.infos)})\n"
        )

        all_results.append({
            "file":     img.name,
            "is_valid": report.is_valid,
            "errors":   [r.check_name for r in report.errors],
            "warnings": [r.check_name for r in report.warnings],
            "infos":    [r.check_name for r in report.infos],
        })

    # Summary
    n = len(all_results)
    if n == 0:
        return
    n_invalid = sum(1 for r in all_results if not r["is_valid"])

    print(f"\n{'='*60}")
    print("📊  Summary")
    print(f"{'='*60}")
    print(f"Total {n}  |  ❌ FAIL {n_invalid}  |  ✅ PASS {n - n_invalid}\n")

    err_cnt  = Counter(rule for r in all_results for rule in r["errors"])
    warn_cnt = Counter(rule for r in all_results for rule in r["warnings"])
    info_cnt = Counter(rule for r in all_results for rule in r["infos"])

    for label, cnt, emoji in [
        ("High Risk",   err_cnt,  "🔴"),
        ("Medium Risk", warn_cnt, "🟡"),
        ("Low Risk",    info_cnt, "🔵"),
    ]:
        if cnt:
            print(f"{emoji} {label} rule trigger count:")
            for rule, c in cnt.most_common():
                bar = "█" * c + "░" * (n - c)
                print(f"    {bar}  {c}/{n}  {rule}")
            print()


def write_result_csv(results: list[CaseResult], path: Path) -> None:
    """Write per-case results to a CSV file."""
    fieldnames = [
        "image_path", "group", "manipulation",
        "expected_valid", "actual_valid", "valid_match",
        "missed_rules", "must_pass_violated",
        "actual_failed_rules", "skipped", "skip_reason",
    ]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow({
                "image_path":           str(r.case.image_path),
                "group":                r.case.group,
                "manipulation":         r.case.manipulation,
                "expected_valid":       r.case.expected_valid,
                "actual_valid":         r.actual_valid,
                "valid_match":          r.valid_match,
                "missed_rules":         "|".join(r.missed_rules),
                "must_pass_violated":   "|".join(r.must_pass_violated),
                "actual_failed_rules":  "|".join(r.actual_failed_rules),
                "skipped":              r.skipped,
                "skip_reason":          r.skip_reason,
            })


# ──────────────────────────────────────────────────────────────────────────────
# Baseline computation (no API calls required)
# ──────────────────────────────────────────────────────────────────────────────

def compute_baselines(cases: list[GroundTruthCase]) -> None:
    """
    Print theoretical metrics for three simple baselines (no OCR required):
      B1 Always-Flag : flag every passport as suspicious
      B2 Never-Flag  : pass every passport
      B3 MRZ-Only    : detect only via the 5 MRZ rules (assuming perfect rule execution)
    """
    total = len(cases)
    n_bad = sum(1 for c in cases if not c.expected_valid)
    n_good = total - n_bad

    print("\n[Theoretical Baselines (no OCR — derived from ground truth statistics)]")
    print(f"  Dataset: {total} cases  —  tampered {n_bad} / genuine {n_good}")
    print()

    # B1: Always-Flag
    b1_tp, b1_fp = n_bad, n_good
    b1_p = b1_tp / total if total else 0
    b1_r = 1.0
    b1_f1 = 2 * b1_p * b1_r / (b1_p + b1_r) if (b1_p + b1_r) > 0 else 0
    print(f"  B1 Always-Flag :  Precision={_pct(b1_p)}  Recall={_pct(b1_r)}  F1={_pct(b1_f1)}")

    # B2: Never-Flag
    b2_r = 0.0
    print(f"  B2 Never-Flag  :  Precision=  N/A    Recall={_pct(b2_r)}  F1=  N/A ")

    # B3: MRZ-Only (only cases whose rules_must_fail include an MRZ rule can be detected)
    mrz_rules = {
        "MRZ Line Length", "MRZ Line 1 Prefix", "MRZ Passport No. Check Digit",
        "MRZ Date of Birth Check Digit", "MRZ Expiry Date Check Digit",
    }
    b3_tp = sum(
        1 for c in cases
        if not c.expected_valid and any(r in mrz_rules for r in c.rules_must_fail)
    )
    b3_fn = n_bad - b3_tp
    b3_r = b3_tp / n_bad if n_bad > 0 else None
    print(f"  B3 MRZ-Only    :  (theoretical) Recall={_pct(b3_r)}  "
          f"({b3_tp} tampered detectable via MRZ rules, {b3_fn} not)")
    print()


# ──────────────────────────────────────────────────────────────────────────────
# Experiment directory management
# ──────────────────────────────────────────────────────────────────────────────

_EXP_BASE = Path("experiments")


def setup_experiment_dir(name: str) -> Path:
    """Create a new numbered experiment folder: experiments/exp_NNN_<slug>_<ts>/"""
    _EXP_BASE.mkdir(exist_ok=True)
    existing = sorted(_EXP_BASE.glob("exp_*"))
    n = len(existing) + 1
    slug = name.strip().lower().replace(" ", "_")[:30] if name else "run"
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_dir = _EXP_BASE / f"exp_{n:03d}_{slug}_{ts}"
    exp_dir.mkdir(parents=True)
    return exp_dir


# ──────────────────────────────────────────────────────────────────────────────
# plan.md — experiment design document
# ──────────────────────────────────────────────────────────────────────────────

def write_plan_md(
    exp_dir: Path,
    exp_name: str,
    mode: str,
    cases: Optional[list],
    images_dir: Optional[Path],
    gt_source: Optional[Path],
) -> Path:
    path = exp_dir / "plan.md"
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        f"# Experiment Plan: {exp_name}",
        f"",
        f"| Field | Value |",
        f"|-------|-------|",
        f"| **Date** | {now} |",
        f"| **Mode** | {mode} |",
        f"| **Validator rules** | 15 rules across High / Medium / Low risk |",
        f"| **OCR model** | claude-opus-4-7 |",
        f"",
        f"## Objective",
        f"",
        f"End-to-end evaluation of the Greek passport OCR + validation pipeline.",
        f"Measures how accurately the system flags forged / problematic passports",
        f"while avoiding false alarms on genuine documents.",
        f"",
    ]
    if mode == "scan":
        lines += [
            f"## Image Source",
            f"",
            f"Directory: `{images_dir}`  ",
            f"No ground-truth labels — raw scan only, no precision/recall computed.",
            f"",
        ]
    else:
        lines += [
            f"## Ground Truth Source",
            f"",
            f"File: `{gt_source}`",
            f"",
            f"## Test Cases",
            f"",
            f"| # | Image | Group | Expected Valid | Rules Must Fail | Notes |",
            f"|---|-------|-------|:--------------:|-----------------|-------|",
        ]
        if cases:
            for i, c in enumerate(cases, 1):
                must_fail = ", ".join(c.rules_must_fail) if c.rules_must_fail else "—"
                valid_str = "Yes" if c.expected_valid else "No"
                lines.append(
                    f"| {i} | `{c.image_path.name}` | {c.group} | {valid_str} "
                    f"| {must_fail} | {c.notes} |"
                )
        lines += [
            f"",
            f"## Metrics Collected",
            f"",
            f"- **Overall**: Accuracy, Precision, Recall, F1",
            f"- **Per rule**: Sensitivity (TPR), Specificity, FPR",
            f"- **Baselines**: Always-Flag (B1), Never-Flag (B2), MRZ-Only (B3)",
            f"",
            f"> **Note**: Labels are assumed/hypothetical for pipeline validation.",
            f"> Replace with verified labels once the Photoshop test set is ready.",
        ]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


# ──────────────────────────────────────────────────────────────────────────────
# summary.md — stakeholder report
# ──────────────────────────────────────────────────────────────────────────────

def write_summary_md(
    exp_dir: Path,
    exp_name: str,
    mode: str,
    metrics: Optional[dict],
    results: Optional[list],
    scan_records: Optional[list] = None,
) -> Path:
    path = exp_dir / "summary.md"
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines: list = []

    lines += [
        f"# Passport Validator — Experiment Summary",
        f"",
        f"**Experiment**: {exp_name}  ",
        f"**Date**: {now}  ",
        f"**Mode**: {mode.capitalize()}  ",
        f"",
    ]

    def pct(v):
        return f"{v*100:.1f}%" if v is not None else "N/A"

    # ── Scan mode ─────────────────────────────────────────────────────────────
    if mode == "scan" and scan_records is not None:
        n = len(scan_records)
        n_fail = sum(1 for r in scan_records if not r["is_valid"])
        lines += [
            f"## Executive Summary",
            f"",
            f"Scanned **{n}** passport image(s) with no ground-truth labels.  ",
            f"**{n_fail}** image(s) triggered at least one high-risk rule and were flagged.  ",
            f"**{n - n_fail}** image(s) passed all high-risk checks.",
            f"",
            f"## Results per Image",
            f"",
            f"| Image | Verdict | High Risk | Medium Risk | Low Risk | Rules Triggered |",
            f"|-------|:-------:|:---------:|:-----------:|:--------:|-----------------|",
        ]
        for r in scan_records:
            verdict = "FAIL" if not r["is_valid"] else "PASS"
            all_rules = r["errors"] + r["warnings"] + r["infos"]
            rules_str = ", ".join(all_rules) if all_rules else "—"
            lines.append(
                f"| `{r['file']}` | **{verdict}** "
                f"| {len(r['errors'])} | {len(r['warnings'])} | {len(r['infos'])} "
                f"| {rules_str} |"
            )
        err_cnt  = Counter(rule for r in scan_records for rule in r["errors"])
        warn_cnt = Counter(rule for r in scan_records for rule in r["warnings"])
        info_cnt = Counter(rule for r in scan_records for rule in r["infos"])
        lines += [f"", f"## Rule Trigger Frequency", f""]
        for label, cnt, emoji in [
            ("High Risk", err_cnt, "🔴"), ("Medium Risk", warn_cnt, "🟡"), ("Low Risk", info_cnt, "🔵")
        ]:
            if cnt:
                lines += [f"### {emoji} {label}", f"", f"| Rule | Triggered | Rate |",
                           f"|------|:---------:|:----:|"]
                for rule, c in cnt.most_common():
                    bar = "█" * c + "░" * (n - c)
                    lines.append(f"| {rule} | {c} / {n} | `{bar}` |")
                lines.append(f"")

    # ── Evaluate mode ─────────────────────────────────────────────────────────
    elif mode == "evaluate" and metrics is not None and results is not None:
        ov = metrics["overall"]
        n  = metrics["total"]
        n_bad  = sum(1 for r in results if not r.skipped and not r.case.expected_valid)
        n_good = n - n_bad

        b1_p  = n_bad / n if n else 0
        b1_f1 = 2 * b1_p / (b1_p + 1) if (b1_p + 1) > 0 else 0

        lines += [
            f"## Executive Summary",
            f"",
            f"Evaluated **{n}** passport image(s): **{n_bad}** assumed tampered, "
            f"**{n_good}** assumed genuine.  ",
            f"The system achieved **{pct(ov['accuracy'])} accuracy**, "
            f"**{pct(ov['recall'])} recall**, and **{pct(ov['precision'])} precision**.",
            f"",
            f"## Overall Metrics",
            f"",
            f"| Metric | **This System** | B1 Always-Flag | B2 Never-Flag |",
            f"|--------|:--------------:|:--------------:|:-------------:|",
            f"| Accuracy  | **{pct(ov['accuracy'])}** | {pct(n_bad/n if n else None)} | {pct(n_good/n if n else None)} |",
            f"| Precision | **{pct(ov['precision'])}** | {pct(b1_p)} | N/A |",
            f"| Recall    | **{pct(ov['recall'])}** | 100.0% | 0.0% |",
            f"| F1        | **{pct(ov['F1'])}** | {pct(b1_f1)} | N/A |",
            f"| TP / TN / FP / FN | **{ov['TP']} / {ov['TN']} / {ov['FP']} / {ov['FN']}** | — | — |",
            f"",
            f"## Results per Image",
            f"",
            f"| Image | Ground Truth | Prediction | Outcome | Rules Triggered |",
            f"|-------|:------------:|:----------:|:-------:|-----------------|",
        ]
        outcome_map = {
            (True,  True):  "TN (correct pass)",
            (False, False): "TP (correct flag)",
            (True,  False): "FP (false alarm)",
            (False, True):  "FN (missed)",
        }
        for r in results:
            if r.skipped:
                lines.append(f"| `{r.case.image_path.name}` | — | — | Skipped | {r.skip_reason} |")
                continue
            label    = "Genuine" if r.case.expected_valid else "Tampered"
            pred     = "PASS" if r.actual_valid else "FAIL"
            outcome  = outcome_map.get((r.case.expected_valid, r.actual_valid), "—")
            caveats  = []
            if r.missed_rules:
                caveats.append(f"missed: {', '.join(r.missed_rules)}")
            if r.must_pass_violated:
                caveats.append(f"false alarm on: {', '.join(r.must_pass_violated)}")
            if caveats:
                outcome += f"; ⚠️ {'; '.join(caveats)}"
            triggered = ", ".join(r.actual_failed_rules) if r.actual_failed_rules else "—"
            lines.append(
                f"| `{r.case.image_path.name}` | {label} | **{pred}** | {outcome} | {triggered} |"
            )

        lines += [
            f"",
            f"## Rule Coverage",
            f"",
            f"| Rule | Sensitivity | Specificity | FPR | TP/FN | TN/FP |",
            f"|------|:-----------:|:-----------:|:---:|:-----:|:-----:|",
        ]
        for rule, rm in metrics["per_rule"].items():
            if rm["TP"] + rm["FN"] + rm["TN"] + rm["FP"] == 0:
                continue
            lines.append(
                f"| {rule} | {pct(rm['sensitivity'])} | {pct(rm['specificity'])} "
                f"| {pct(rm['FPR'])} | {rm['TP']}/{rm['FN']} | {rm['TN']}/{rm['FP']} |"
            )

        attention = [
            r for r in results
            if not r.skipped and (not r.valid_match or r.missed_rules or r.must_pass_violated)
        ]
        if attention:
            lines += [f"", f"## Items Requiring Attention", f""]
            for r in attention:
                lines.append(f"- **`{r.case.image_path.name}`**")
                if not r.valid_match:
                    lines.append(
                        f"  - is_valid mismatch: expected `{r.case.expected_valid}`, "
                        f"got `{r.actual_valid}`"
                    )
                if r.missed_rules:
                    lines.append(f"  - Rules not triggered (missed): {r.missed_rules}")
                if r.must_pass_violated:
                    lines.append(f"  - Unexpected rule triggers: {r.must_pass_violated}")

    lines += [
        f"",
        f"## Key Observations",
        f"",
        f"1. **OCR non-determinism** — Claude Vision may read the same MRZ character "
        f"differently across runs; check-digit rules are most affected.",
        f"2. **Year misreads** — Two-digit years in MRZ (e.g. `33`) can be mis-parsed "
        f"as 1933 instead of 2033, causing spurious date-ordering failures.",
        f"3. **Image quality** — Cropped or low-resolution images lead to incomplete "
        f"MRZ reads and cascading rule failures.",
        f"",
        f"## Recommended Next Steps",
        f"",
        f"| Priority | Action |",
        f"|:--------:|--------|",
        f"| High | Prepare Photoshop test set with verified labels (`tests/ground_truth.csv`) |",
        f"| High | Add MRZ multi-sample voting to reduce OCR variance |",
        f"| Medium | Add year-range constraint to OCR prompt (expiry: 2000–2099) |",
        f"| Medium | Expand to 20+ images covering all 15 rules |",
        f"| Low | Integrate `summary.md` into a PDF/HTML report template |",
        f"",
        f"---",
        f"*Generated by `evaluate.py` — Greek Passport Validator*",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="evaluate",
        description="Greek passport validator — evaluation & experiment manager",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python evaluate.py --scan --exp-name "initial_scan"
  python evaluate.py --gt tests/ground_truth_real.csv --exp-name "real_images_v1"
  python evaluate.py --baselines-only
        """,
    )
    parser.add_argument("--exp-name", default="run",
                        help="Short experiment name used in folder/report titles")
    parser.add_argument("--scan", action="store_true",
                        help="Scan mode: run all images without ground-truth labels")
    parser.add_argument("--images-dir", default=str(_IMAGES_DIR), metavar="DIR",
                        help=f"Image directory for scan mode (default: {_IMAGES_DIR})")
    parser.add_argument("--baselines-only", action="store_true",
                        help="Print baseline metrics only, no OCR (eval mode)")
    parser.add_argument("--gt", default=str(_GT_FILE),
                        help="Ground-truth CSV path (eval mode)")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="Print per-case comparison detail (eval mode)")
    parser.add_argument("--api-key", default=None, help="Anthropic API Key")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    exp_dir = setup_experiment_dir(args.exp_name)
    mode    = "scan" if args.scan else "evaluate"
    print(f"\n[Experiment] {exp_dir.name}")
    print(f"[Experiment] All outputs -> {exp_dir}/\n")

    api_key = args.api_key or os.environ.get("ANTHROPIC_API_KEY")

    # ── Scan mode ─────────────────────────────────────────────────────────────
    if args.scan:
        images_dir = Path(args.images_dir)
        plan = write_plan_md(exp_dir, args.exp_name, mode,
                             cases=None, images_dir=images_dir, gt_source=None)
        print(f"[Plan] Written -> {plan}")

        if not api_key:
            print("[Error] ANTHROPIC_API_KEY not set.", file=sys.stderr)
            return 2

        ocr = GreekPassportOCR(api_key=api_key)
        validator = GreekPassportValidator()
        scan_records: list = []
        report_path = exp_dir / "report.txt"

        with open(report_path, "w", encoding="utf-8") as rf:
            orig = sys.stdout
            sys.stdout = _Tee(orig, rf)
            try:
                _run_scan_collecting(images_dir, ocr, validator, scan_records)
            finally:
                sys.stdout = orig

        summary = write_summary_md(
            exp_dir, args.exp_name, mode,
            metrics=None, results=None, scan_records=scan_records,
        )
        print(f"\n[Output] report.txt -> {report_path}")
        print(f"[Output] plan.md    -> {plan}")
        print(f"[Output] summary.md -> {summary}")
        print(f"\n[Experiment] Complete -> {exp_dir}/")
        return 0

    # ── Evaluate mode ──────────────────────────────────────────────────────────
    gt_path = Path(args.gt)
    cases = load_ground_truth(gt_path)
    print(f"[Eval] Loaded {len(cases)} ground-truth records from {gt_path}")

    import shutil
    shutil.copy(gt_path, exp_dir / "ground_truth.csv")

    plan = write_plan_md(exp_dir, args.exp_name, mode,
                         cases=cases, images_dir=None, gt_source=gt_path)
    print(f"[Plan] Written -> {plan}")

    compute_baselines(cases)

    if args.baselines_only:
        return 0

    if not api_key:
        print("[Error] ANTHROPIC_API_KEY not set.", file=sys.stderr)
        return 2

    ocr = GreekPassportOCR(api_key=api_key)
    validator = GreekPassportValidator()
    results: list = []
    report_path = exp_dir / "report.txt"

    with open(report_path, "w", encoding="utf-8") as rf:
        orig = sys.stdout
        sys.stdout = _Tee(orig, rf)
        try:
            for i, case in enumerate(cases, 1):
                print(f"[{i:2d}/{len(cases)}] {case.image_path.name} ...", end=" ", flush=True)
                result = evaluate_one(case, ocr, validator, verbose=args.verbose)
                results.append(result)
                if result.skipped:
                    print(f"Skipped ({result.skip_reason})")
                elif result.valid_match and not result.missed_rules and not result.must_pass_violated:
                    print("OK")
                else:
                    issues = []
                    if not result.valid_match:
                        issues.append(f"is_valid expected {result.case.expected_valid}")
                    if result.missed_rules:
                        issues.append(f"missed {result.missed_rules}")
                    if result.must_pass_violated:
                        issues.append(f"false alarm {result.must_pass_violated}")
                    print(f"MISMATCH  {'; '.join(issues)}")
            metrics = compute_metrics(results)
            print_report(metrics, results)
        finally:
            sys.stdout = orig

    results_csv  = exp_dir / "results.csv"
    summary_json = exp_dir / "summary.json"
    write_result_csv(results, results_csv)

    def _clean(obj):
        if isinstance(obj, dict):
            return {k: _clean(v) for k, v in obj.items()}
        return "N/A" if obj is None else (round(obj, 4) if isinstance(obj, float) else obj)

    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(_clean(metrics), f, ensure_ascii=False, indent=2)

    summary = write_summary_md(
        exp_dir, args.exp_name, mode,
        metrics=metrics, results=results,
    )

    print(f"\n[Output] report.txt   -> {report_path}")
    print(f"[Output] results.csv  -> {results_csv}")
    print(f"[Output] summary.json -> {summary_json}")
    print(f"[Output] plan.md      -> {plan}")
    print(f"[Output] summary.md   -> {summary}")
    print(f"\n[Experiment] Complete -> {exp_dir}/")
    return 0


def _run_scan_collecting(images_dir, ocr, validator, out_records):
    images = sorted(p for p in images_dir.glob("*") if p.suffix.lower() in _IMAGE_EXTS)
    if not images:
        print(f"[Scan] No images found in {images_dir}.")
        return
    print(f"[Scan] Found {len(images)} image(s) in {images_dir}\n")
    SEVI = {"error": "High Risk", "warning": "Medium Risk", "info": "Low Risk"}

    for img in images:
        print(f"{'='*60}")
        print(f"  {img.name}")
        print(f"{'='*60}")
        try:
            data = ocr.extract_from_image(img)
        except Exception as exc:
            print(f"  [OCR failed] {exc}\n"); continue

        report = validator.validate(data)
        for label, val in [
            ("Passport No.", data.passport_number), ("Nationality",  data.nationality),
            ("Date of Birth", data.date_of_birth),  ("Date of Issue", data.date_of_issue),
            ("Date of Expiry", data.date_of_expiry), ("Height", data.height), ("Sex", data.sex),
        ]:
            if val:
                print(f"  {label:15s}: {val}")
        print()

        failed = [r for r in report.results if not r.passed]
        if failed:
            for r in failed:
                print(f"  [{SEVI[r.severity]}]  {r.check_name}")
                print(f"    {r.message}")
        else:
            print("  All checks passed")

        verdict = "PASS" if report.is_valid else "FAIL"
        print(f"\n  Verdict: {verdict}  "
              f"(errors={len(report.errors)}  warnings={len(report.warnings)}  info={len(report.infos)})\n")

        out_records.append({
            "file": img.name, "is_valid": report.is_valid,
            "errors":   [r.check_name for r in report.errors],
            "warnings": [r.check_name for r in report.warnings],
            "infos":    [r.check_name for r in report.infos],
        })

    n = len(out_records)
    if not n:
        return
    n_fail = sum(1 for r in out_records if not r["is_valid"])
    print(f"\n{'='*60}\nScan Summary\n{'='*60}")
    print(f"Total {n}  |  FAIL {n_fail}  |  PASS {n - n_fail}\n")
    for label, key in [("High Risk", "errors"), ("Medium Risk", "warnings"), ("Low Risk", "infos")]:
        cnt = Counter(rule for r in out_records for rule in r[key])
        if cnt:
            print(f"{label} rule trigger count:")
            for rule, c in cnt.most_common():
                print(f"  {'#'*c}{'.'*(n-c)}  {c}/{n}  {rule}")
            print()


if __name__ == "__main__":
    sys.exit(main())
