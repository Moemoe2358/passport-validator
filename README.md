# Greek Passport Validator

An AI-powered pipeline that extracts fields from Greek passport images via Claude Vision OCR and validates them against 15 fraud-detection rules across three risk levels.

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set your Anthropic API key
cp .env.example .env          # then edit .env and add: ANTHROPIC_API_KEY=sk-ant-...

# 3. Run OCR + validation on a single image
python pipeline.py tests/images/pass-gr-inside.png --output report

# 4. Batch mode (reads images.txt)
python pipeline.py

# 5. Scan a folder — no labels needed
python evaluate.py --scan --exp-name "my_scan"

# 6. Full evaluation against ground truth
python evaluate.py --gt tests/ground_truth_real.csv --exp-name "real_v1"
```

Each `evaluate.py` run auto-creates `experiments/exp_NNN_<name>_<timestamp>/` with a plan, report, results CSV, and stakeholder summary.

---

## Architecture

```
Passport Image
      │
      ▼
┌─────────────────────┐
│  passport_ocr_      │   Claude claude-opus-4-7 Vision API
│  greece.py          │   Extracts 16 structured fields
│  GreekPassportOCR   │   (names, dates, MRZ lines, height…)
└────────┬────────────┘
         │  GreekPassportData (dataclass)
         ▼
┌─────────────────────┐
│  passport_          │   15 hard-coded rules
│  validator_         │   Pure Python — no API calls
│  greece.py          │
│  GreekPassportValidator │
└────────┬────────────┘
         │  PassportValidationReport
         ▼
    pipeline.py  ──►  terminal / CSV / JSON output
    evaluate.py  ──►  experiments/<exp_id>/  (plan + results + summary)
```

The OCR and validator are fully decoupled.  
**To swap the AI model**, only edit `passport_ocr_greece.py` — the validator is plain Python and never changes.

---

## File-by-File Guide

| File | Role | Edit this when… |
|------|------|-----------------|
| `passport_ocr_greece.py` | Calls the Vision API; returns a `GreekPassportData` dataclass | Changing AI provider, model, or OCR prompt |
| `passport_validator_greece.py` | Runs 15 fraud-detection rules on a `GreekPassportData`; returns `PassportValidationReport` | Adding / changing a rule or threshold |
| `pipeline.py` | CLI wrapper — glues OCR → validator → CSV/JSON/report output | Changing output format or CLI flags |
| `evaluate.py` | Batch evaluation, metrics computation, experiment folder management | Changing metrics, baselines, or report format |
| `tests/ground_truth.csv` | 22-case Photoshop test-set labels (in progress) | Adding new labelled test images |
| `tests/ground_truth_real.csv` | 5-case real-image labels (active) | Updating real-image ground truth |

---

## Key Data Structures

### `GreekPassportData` (passport_ocr_greece.py)
A dataclass with 16 `Optional[str]` fields that the OCR module fills in:

```
surname_latin / surname_greek
given_names_latin / given_names_greek
passport_number          # e.g. "AB1234567"
nationality              # e.g. "HELLENIC"
date_of_birth            # "DD MMM YY" (English month)
sex                      # "M" / "F" / "X"
place_of_birth
date_of_issue / date_of_expiry
height                   # comma decimal, e.g. "1,82"
personal_number
issuing_authority
mrz_line1 / mrz_line2   # 44-character MRZ strings
extraction_notes
```

### `PassportValidationReport` (passport_validator_greece.py)
Returned by `GreekPassportValidator.validate()`:

```python
report.is_valid          # True if no error-level rule fired
report.errors            # list of high-risk RuleResult objects
report.warnings          # list of medium-risk RuleResult objects
report.infos             # list of low-risk RuleResult objects
report.results           # flat list of all 15 RuleResult objects
report.summary()         # human-readable string
```

Each `RuleResult` has: `check_name`, `passed`, `severity`, `message`.

---

## Validation Rules

Rules run in this order. **MRZ checks always come first.**

| # | Rule | Risk | Severity |
|---|------|:----:|:--------:|
| 1 | MRZ Line Length (both lines must be 44 chars) | 🔴 High | error |
| 2 | MRZ Line 1 Prefix (`P<GRC`) | 🔴 High | error |
| 3 | MRZ Passport No. Check Digit (ICAO 9303) | 🔴 High | error |
| 4 | MRZ Date of Birth Check Digit | 🔴 High | error |
| 5 | MRZ Expiry Date Check Digit | 🔴 High | error |
| 6 | Passport Number Format (2 letters + 7 digits) | 🔴 High | error |
| 7 | Passport Number Consistency (data page vs MRZ) | 🔴 High | error |
| 8 | Sex Field Validity (M / F / X) | 🔴 High | error |
| 9 | Date Ordering (DOB < issue < expiry) | 🔴 High | error |
| 10 | Height Anomaly (< 0.50 m or > 2.30 m) | 🔴 High | error |
| 11 | Validity Period Length (5 yr adult / 3 yr minor) | 🟡 Medium | warning |
| 12 | Non-Standard Validity Period (not 1/2/3/5/10 yr) | 🟡 Medium | warning |
| 13 | Nationality vs Issuing Country mismatch | 🟡 Medium | warning |
| 14 | Minor Holding Independent Passport (age < 16) | 🔵 Low | info |
| 15 | Passport Overdue for Renewal (> 9 years since issue) | 🔵 Low | info |

`is_valid = True` when **no error-level rule fires** — warnings and info do not block.

---

## How to Add a New Rule

1. Open `passport_validator_greece.py`
2. Add a private method `_check_<name>(self, data, today) -> RuleResult`
3. Call it in `validate()` and append to `results`
4. Add the rule name string to `ALL_RULES` in `evaluate.py`
5. Add a labelled case to `tests/ground_truth.csv`

---

## How to Run an Evaluation

```bash
# Scan mode — no labels, just see what fires
python evaluate.py --scan --exp-name "sprint_3_scan"

# Evaluate mode — compare against ground truth labels
python evaluate.py --gt tests/ground_truth_real.csv --exp-name "real_v2"

# Baselines only (no API, instant)
python evaluate.py --baselines-only --gt tests/ground_truth_real.csv
```

Results land in `experiments/exp_NNN_<name>_<timestamp>/`:

```
plan.md        # what this experiment tests and why
report.txt     # full terminal transcript
results.csv    # per-image comparison table
summary.json   # raw metrics dict
summary.md     # ★ stakeholder-facing report (share this)
```

---

## Porting to Another AI API

All Anthropic-specific code is in **`passport_ocr_greece.py`** only.  
Look for the 6 `# [Migration N/6]` comments — they mark exactly what to swap.

| Tag | What to change |
|-----|---------------|
| `[Migration 1/6]` | `import anthropic` → target SDK |
| `[Migration 2/6]` | `anthropic.Anthropic(api_key=…)` → target client init |
| `[Migration 3/6]` | `"claude-opus-4-7"` → target vision model name |
| `[Migration 4/6]` | Entire `_call_vision_api` method body |
| `[Migration 5/6]` | Delete `"cache_control"` field (Anthropic-specific) |
| `[Migration 6/6]` | Response text extraction (`message.content`) |

---

## Project Structure

```
passport-validator/
│
├── passport_ocr_greece.py       # OCR module — Claude Vision API wrapper
├── passport_validator_greece.py # Validator — 15 rules, pure Python
├── pipeline.py                  # CLI: OCR + validate → CSV / JSON / report
├── evaluate.py                  # Evaluation & experiment manager
│
├── tests/
│   ├── images/                  # Test passport images
│   ├── ground_truth.csv         # 22-case Photoshop test set (in progress)
│   └── ground_truth_real.csv    # 5-case real-image labels (active)
│
├── experiments/                 # One folder per evaluation run (auto-created)
│   └── exp_001_real_images_v1_.../
│       ├── plan.md
│       ├── ground_truth.csv
│       ├── report.txt
│       ├── results.csv
│       ├── summary.json
│       └── summary.md           # ★ Stakeholder-facing report
│
├── images.txt                   # Image list for pipeline.py batch mode
├── requirements.txt
└── .env                         # ANTHROPIC_API_KEY (never commit this)
```

---

## Known Limitations

| Issue | Impact | Planned Fix |
|-------|--------|-------------|
| **OCR non-determinism** — Claude Vision reads the same MRZ slightly differently between runs | Check-digit rules most affected; same image may pass or fail | Majority-vote sampling (run OCR 2–3×, pick most common per character) |
| **Two-digit year ambiguity** — MRZ `33` parsed as 1933 instead of 2033 | Triggers false Date Ordering failures | Add year-range constraint to OCR prompt |
| **Image quality sensitivity** — cropped / low-res images cause incomplete MRZ reads | Cascading rule failures | Document minimum image quality requirements |
| **Greek passports only** — thresholds and country codes are hardcoded for Greece | Cannot validate other nationalities as-is | Abstract country-specific config into a separate spec file |

---

## Progress

### ✅ Done

- OCR module with Claude Vision; handles Greek months, comma decimals, bilingual names, MRZ
- Validator with 15 rules, ICAO 9303 check-digit algorithm, three risk levels
- Pipeline CLI (single image / batch / CSV / JSON / human report)
- Evaluation framework with scan mode, ground-truth eval mode, experiment folders, `summary.md`
- First experiment (exp_001): 5 real images, 100% accuracy on valid/invalid classification

### 🔄 In Progress

- **Photoshop test set** — 22 planned cases (see `tests/ground_truth.csv`); one manipulated image per rule

### 📋 Planned

| Priority | Item |
|:--------:|------|
| 🔴 | Complete 22-image Photoshop test set for per-rule sensitivity measurement |
| 🔴 | MRZ multi-sample voting to reduce OCR non-determinism |
| 🟡 | OCR prompt constraint: expiry year must be 2000–2099 |
| 🟡 | Face age estimation rule (requires a separate Vision call) |
| 🟡 | Expand to other passport nationalities |
| 🔵 | HTML/PDF export for `summary.md` |
| 🔵 | Confidence scores per rule (currently binary pass/fail) |

---

## Experiment Log

| ID | Name | Date | Images | Accuracy | F1 | Notes |
|----|------|------|:------:|:--------:|:--:|-------|
| exp_001 | real_images_v1 | 2026-05-27 | 5 | 100% | 100% | Assumed ground truth; `images.jpeg` triggered MRZ check-digit instead of line-length rule |

*Add a row whenever a new experiment is run.*
