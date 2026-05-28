"""
pipeline.py
===========
**Role**: Command-line entry point — glues OCR → Validator → output.
Handles a single image or a batch list; writes results as CSV, JSON, or a
human-readable report.

Quick usage
-----------
    # Single image, print a readable report
    python pipeline.py passport.jpg --output report

    # Batch mode — reads file paths from images.txt, writes results.csv
    python pipeline.py

    # Structured JSON output (useful for downstream scripts)
    python pipeline.py passport.jpg --output json

    # OCR only, skip validation
    python pipeline.py passport.jpg --no-validate

    # Custom CSV output path
    python pipeline.py --csv audit_2024.csv

images.txt format
-----------------
One file path per line.  Lines starting with # are comments; blank lines
are ignored.

CSV columns
-----------
Filename | Rule | Result | Risk Level | Notes

Exit codes
----------
    0  — all passports passed (or validation was skipped)
    1  — at least one passport failed validation
    2  — runtime error (file not found, API failure, etc.)

For batch evaluation with metrics and experiment tracking, use evaluate.py
instead of this script.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from datetime import datetime
from pathlib import Path

# Load .env file if present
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

_IMAGES_LIST_FILE = Path("images.txt")
_DEFAULT_CSV = Path("results.csv")

# Risk level mapping:
#   passed           → None
#   failed error     → High
#   failed warning   → Medium
#   failed info      → Low
def _risk_level(passed: bool, severity: str) -> str:
    if passed:
        return "None"
    return {"error": "High", "warning": "Medium", "info": "Low"}.get(severity, "Medium")


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def load_images_from_list(list_file: Path) -> list[Path]:
    """Read file paths from images.txt (skips blank lines and # comments)."""
    if not list_file.exists():
        print(f"[Error] File list not found: {list_file}", file=sys.stderr)
        sys.exit(2)
    paths = []
    for line in list_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        paths.append(Path(line))
    if not paths:
        print(f"[Error] No valid file paths found in {list_file}.", file=sys.stderr)
        sys.exit(2)
    return paths


def build_csv_rows(image_path: Path, report: PassportValidationReport) -> list[dict]:
    """Convert a validation report into a list of CSV row dicts."""
    rows = []
    for r in report.results:
        rows.append({
            "Filename":   image_path.name,
            "Rule":       r.check_name,
            "Result":     "Pass" if r.passed else "Fail",
            "Risk Level": _risk_level(r.passed, r.severity),
            "Notes":      r.message,
        })
    return rows


def write_csv(csv_path: Path, all_rows: list[dict], append: bool = False) -> None:
    """Write all rows to a CSV file."""
    mode = "a" if append else "w"
    write_header = not append or not csv_path.exists()
    fieldnames = ["Filename", "Rule", "Result", "Risk Level", "Notes"]
    with open(csv_path, mode, newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerows(all_rows)


# ──────────────────────────────────────────────────────────────────────────────
# CLI arguments
# ──────────────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pipeline",
        description="Greek passport OCR + validation pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python pipeline.py                        # Read images.txt, write results.csv
  python pipeline.py passport.jpg           # Process a single image
  python pipeline.py --output report        # Also print a human-readable report
  python pipeline.py --csv audit_2024.csv   # Specify CSV filename
  python pipeline.py --no-validate          # OCR only, skip validation
        """,
    )
    parser.add_argument(
        "image",
        nargs="?",
        default=None,
        help="Passport image path (JPG / PNG / GIF / WebP); omit to read images.txt",
    )
    parser.add_argument(
        "--output",
        choices=["csv", "report", "json"],
        default="csv",
        help="Terminal output format: csv (progress only, default) / report (human-readable) / json",
    )
    parser.add_argument(
        "--csv",
        default=str(_DEFAULT_CSV),
        metavar="FILE",
        help=f"CSV output path (default: {_DEFAULT_CSV})",
    )
    parser.add_argument(
        "--no-validate",
        action="store_true",
        default=False,
        help="Run OCR only, skip validation (no CSV output)",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="Anthropic API key (overrides .env / environment variable)",
    )
    return parser


# ──────────────────────────────────────────────────────────────────────────────
# Single-image processing
# ──────────────────────────────────────────────────────────────────────────────

def process_one(
    image_path: Path,
    ocr: GreekPassportOCR,
    args: argparse.Namespace,
) -> tuple[int, list[dict]]:
    """
    Process a single passport image.

    Returns:
        (exit_code, csv_rows)
        exit_code: 0 passed / 1 failed / 2 error
        csv_rows:  list of CSV row dicts for this image (empty if validation skipped)
    """
    if not image_path.exists():
        print(f"[Error] File not found: {image_path}", file=sys.stderr)
        return 2, []

    # OCR
    print(f"[OCR] Processing: {image_path} …", file=sys.stderr)
    try:
        passport_data = ocr.extract_from_image(image_path)
    except FileNotFoundError as exc:
        print(f"[Error] {exc}", file=sys.stderr)
        return 2, []
    except ValueError as exc:
        print(f"[Error] OCR parse failure: {exc}", file=sys.stderr)
        return 2, []
    except Exception as exc:  # noqa: BLE001
        print(f"[Error] API call failed: {exc}", file=sys.stderr)
        return 2, []

    print("[OCR] Extraction complete.", file=sys.stderr)

    # Validation
    report = None
    exit_code = 0
    csv_rows: list[dict] = []

    if not args.no_validate:
        print("[Validate] Running rule checks …", file=sys.stderr)
        validator = GreekPassportValidator()
        report = validator.validate(passport_data)
        exit_code = 0 if report.is_valid else 1
        csv_rows = build_csv_rows(image_path, report)
        print(
            f"[Validate] {'✅ Passed' if report.is_valid else '❌ Failed'}  "
            f"({len(report.errors)} error(s) / {len(report.warnings)} warning(s))",
            file=sys.stderr,
        )

    # Terminal output
    if args.output == "report":
        print("\n" + "=" * 60)
        print(f"[OCR Result] {image_path}")
        print("=" * 60)
        for key, val in ocr.to_dict(passport_data).items():
            if val is not None:
                print(f"  {key:25s}: {val}")
        if report is not None:
            print()
            print(report.summary())

    elif args.output == "json":
        output_obj: dict = {
            "file": str(image_path),
            "ocr": ocr.to_dict(passport_data),
            "validation": None,
        }
        if report is not None:
            output_obj["validation"] = {
                "is_valid": report.is_valid,
                "results": [
                    {
                        "check_name": r.check_name,
                        "passed": r.passed,
                        "message": r.message,
                        "severity": r.severity,
                    }
                    for r in report.results
                ],
            }
        print(json.dumps(output_obj, ensure_ascii=False, indent=2))

    return exit_code, csv_rows


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    # API key
    # [Migration] Replace "ANTHROPIC_API_KEY" with the target platform's env var name.
    #   OpenAI:        OPENAI_API_KEY
    #   Google Gemini: GOOGLE_API_KEY
    api_key = args.api_key or os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print(
            "[Error] API key not found.\n"
            "  Set the appropriate API key environment variable in .env, "
            "or pass it via --api-key.",
            file=sys.stderr,
        )
        return 2

    ocr = GreekPassportOCR(api_key=api_key)
    csv_path = Path(args.csv)

    # Image list
    if args.image:
        image_paths = [Path(args.image)]
    else:
        image_paths = load_images_from_list(_IMAGES_LIST_FILE)
        print(f"[Batch] Loaded {len(image_paths)} file(s) from {_IMAGES_LIST_FILE}.", file=sys.stderr)

    # Process each image and collect CSV rows
    overall_exit = 0
    all_csv_rows: list[dict] = []

    for image_path in image_paths:
        code, rows = process_one(image_path, ocr, args)
        all_csv_rows.extend(rows)
        if code != 0:
            overall_exit = code

    # Write CSV
    if all_csv_rows:
        write_csv(csv_path, all_csv_rows)
        print(f"\n[CSV] Results saved to: {csv_path}  ({len(all_csv_rows)} row(s))", file=sys.stderr)

    return overall_exit


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    sys.exit(main())
