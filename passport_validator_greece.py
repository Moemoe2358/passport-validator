"""
passport_validator_greece.py
============================
**Role**: Step 2 of 2 in the pipeline.
Pure Python — no API calls.  Receives a `GreekPassportData` dataclass
(produced by passport_ocr_greece.py) and runs 15 fraud-detection rules.

Public API
----------
    from passport_ocr_greece import GreekPassportData
    validator = GreekPassportValidator()
    report: PassportValidationReport = validator.validate(data)

    report.is_valid          # True  → no error-level rule fired
    report.errors            # list[RuleResult] — high risk
    report.warnings          # list[RuleResult] — medium risk
    report.infos             # list[RuleResult] — low risk / audit
    report.summary()         # human-readable string

    # Each RuleResult has:
    #   .check_name : str   (e.g. "MRZ Line Length")
    #   .passed     : bool
    #   .severity   : "error" | "warning" | "info"
    #   .message    : str   (explanation)

Risk levels
-----------
  High   (error)   — directly suspicious; is_valid = False if any error fires
  Medium (warning) — flagged for review; does NOT affect is_valid
  Low    (info)    — recorded for audit purposes only

Adding a new rule
-----------------
1. Add a private method  _check_<name>(self, data, today) -> RuleResult
2. Append its call to the `results` list in validate()
3. Register the rule name in ALL_RULES inside evaluate.py

Validation rules (execution order)
-----------------------------------
[MRZ checks — High risk]
 1.  MRZ Line Length            : both lines must be exactly 44 characters
 2.  MRZ Line 1 Prefix          : must start with "P<GRC"
 3.  MRZ Passport No. Check Digit  (ICAO 9303 weighted algorithm)
 4.  MRZ Date of Birth Check Digit
 5.  MRZ Expiry Date Check Digit

[Document number — High risk]
 6.  Passport Number Format      : 2 uppercase letters + 7 digits
 7.  Passport Number Consistency : data page must match MRZ

[Core fields — High risk]
 8.  Sex Field                   : must be M, F, or X
 9.  Date Ordering               : DOB < issue date < expiry date
10.  Height Anomaly              : < 0.50 m or > 2.30 m is unreasonable

[Validity & nationality — Medium risk]
11.  Validity Period Length       : adult (age ≥ 14) 5 yr; minor (< 14) 3 yr
12.  Non-Standard Validity Period : not one of {1, 2, 3, 5, 10} years
13.  Nationality vs Issuing Country: nationality field must reference Greece

[Low risk — audit log]
14.  Minor Independent Passport  : age < 16 at date of issue
15.  Passport Overdue for Renewal: issued more than 9 years ago
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import List, Optional

from passport_ocr_greece import GreekPassportData


# ──────────────────────────────────────────────────────────────────────────────
# ICAO 9303 MRZ check digit
# ──────────────────────────────────────────────────────────────────────────────

_ICAO_WEIGHTS = [7, 3, 1]

_CHAR_VALUE: dict[str, int] = {"<": 0}
_CHAR_VALUE.update({str(d): d for d in range(10)})
_CHAR_VALUE.update({chr(ord("A") + i): 10 + i for i in range(26)})


def compute_mrz_check_digit(data: str) -> int:
    """
    Compute an MRZ check digit using the ICAO 9303 algorithm.

    Weights [7, 3, 1] are applied cyclically. Character values:
      '<' -> 0, '0'-'9' -> 0-9, 'A'-'Z' -> 10-35

    Returns:
        Check digit (0–9).
    """
    total = 0
    for i, ch in enumerate(data.upper()):
        val = _CHAR_VALUE.get(ch, 0)
        total += val * _ICAO_WEIGHTS[i % 3]
    return total % 10


# ──────────────────────────────────────────────────────────────────────────────
# Date parsing
# ──────────────────────────────────────────────────────────────────────────────

_MONTH_MAP: dict[str, int] = {
    "JAN": 1, "FEB": 2, "MAR": 3, "APR": 4,
    "MAY": 5, "JUN": 6, "JUL": 7, "AUG": 8,
    "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12,
    # Greek month abbreviations (fallback if OCR did not convert them)
    "ΙΑΝ": 1, "ΦΕΒ": 2, "ΜΑΡ": 3, "ΑΠΡ": 4,
    "ΜΑΙ": 5, "ΙΟΥΝ": 6, "ΙΟΥΛ": 7, "ΑΥΓ": 8,
    "ΣΕΠ": 9, "ΟΚΤ": 10, "ΝΟΕ": 11, "ΔΕΚ": 12,
}

_DATE_RE = re.compile(
    r"^(\d{1,2})\s+([A-ZΆΈΉΊΌΎΏΑ-Ω]{2,4})\s+(\d{2})$",
    re.UNICODE,
)


def parse_greek_date(date_str: str | None) -> Optional[date]:
    """
    Parse a Greek passport date string (DD MMM YY format).

    Two-digit year: 00–30 -> 2000–2030; 31–99 -> 1931–1999.

    Returns:
        A date object, or None if parsing fails.
    """
    if not date_str:
        return None
    m = _DATE_RE.match(date_str.strip())
    if not m:
        return None
    day = int(m.group(1))
    month_abbr = m.group(2).upper()
    yy = int(m.group(3))
    month = _MONTH_MAP.get(month_abbr)
    if month is None:
        return None
    year = (2000 + yy) if yy <= 30 else (1900 + yy)
    try:
        return date(year, month, day)
    except ValueError:
        return None


def parse_mrz_date(yymmdd: str) -> Optional[date]:
    """
    Parse a 6-digit MRZ date (YYMMDD).

    Two-digit year: 00–30 -> 2000–2030; 31–99 -> 1931–1999.
    """
    if not yymmdd or len(yymmdd) != 6 or not yymmdd.isdigit():
        return None
    yy = int(yymmdd[:2])
    mm = int(yymmdd[2:4])
    dd = int(yymmdd[4:6])
    year = (2000 + yy) if yy <= 30 else (1900 + yy)
    try:
        return date(year, mm, dd)
    except ValueError:
        return None


# ──────────────────────────────────────────────────────────────────────────────
# Result data structures
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class ValidationResult:
    """Result of a single validation check."""

    check_name: str          # rule name
    passed: bool             # whether the check passed
    message: str             # human-readable description
    severity: str = "error"  # "error" | "warning" | "info"

    def __str__(self) -> str:
        if self.passed:
            icon = "✅"
        elif self.severity == "error":
            icon = "❌"
        elif self.severity == "warning":
            icon = "⚠️"
        else:  # info / low risk
            icon = "ℹ️"
        return f"{icon} [{self.check_name}] {self.message}"


@dataclass
class PassportValidationReport:
    """Full validation report aggregating all check results."""

    results: List[ValidationResult] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        """True when all error-level checks pass (warnings and info do not block)."""
        return all(r.passed for r in self.results if r.severity == "error")

    @property
    def errors(self) -> List[ValidationResult]:
        return [r for r in self.results if not r.passed and r.severity == "error"]

    @property
    def warnings(self) -> List[ValidationResult]:
        return [r for r in self.results if not r.passed and r.severity == "warning"]

    @property
    def infos(self) -> List[ValidationResult]:
        """Low-risk audit records (do not affect is_valid)."""
        return [r for r in self.results if not r.passed and r.severity == "info"]

    @property
    def passed_checks(self) -> List[ValidationResult]:
        return [r for r in self.results if r.passed]

    def summary(self) -> str:
        """Generate a human-readable summary report."""
        lines = [
            "=" * 60,
            "Greek Passport Validation Report",
            f"Overall: {'✅ PASS' if self.is_valid else '❌ FAIL'}",
            f"Checks: {len(self.results)} total  "
            f"(passed {len(self.passed_checks)} / errors {len(self.errors)} / "
            f"warnings {len(self.warnings)} / info {len(self.infos)})",
            "=" * 60,
        ]
        if self.errors:
            lines.append("\n[High Risk — Errors]")
            lines.extend(f"  {r}" for r in self.errors)
        if self.warnings:
            lines.append("\n[Medium Risk — Warnings]")
            lines.extend(f"  {r}" for r in self.warnings)
        if self.infos:
            lines.append("\n[Low Risk — Audit Log]")
            lines.extend(f"  {r}" for r in self.infos)
        if self.passed_checks:
            lines.append("\n[Passed]")
            lines.extend(f"  {r}" for r in self.passed_checks)
        lines.append("=" * 60)
        return "\n".join(lines)


# ──────────────────────────────────────────────────────────────────────────────
# Validator
# ──────────────────────────────────────────────────────────────────────────────

# Passport number regex: 2 uppercase Latin letters + 7 digits
_PASSPORT_NO_RE = re.compile(r"^[A-Z]{2}\d{7}$")

# Expected MRZ line length
_MRZ_LINE_LEN = 44

# Height anomaly thresholds (metres) — outside range is high risk
_HEIGHT_MIN_M = 0.50
_HEIGHT_MAX_M = 2.30

# Age threshold for minor validity period check
_MINOR_AGE_THRESHOLD = 14

# Validity period for adults (years)
_ADULT_VALIDITY_YEARS = 5

# Validity period for minors (years)
_MINOR_VALIDITY_YEARS = 3

# Standard passport validity periods (years) — used for medium-risk anomaly check
_STANDARD_VALIDITY_YEARS: set[int] = {1, 2, 3, 5, 10}

# Age threshold for minor independent passport (low risk)
_MINOR_INDEPENDENT_AGE = 16

# Years since issue before passport is considered overdue for renewal (low risk)
_PASSPORT_OLD_YEARS = 9

# Greek nationality keywords for issuing country consistency check
_GREEK_NATIONALITY_KEYWORDS = {"HELLENIC", "GRC", "GRE", "GREEK", "ΕΛΛΗΝΙΚΗ", "ΕΛΛΗΝΙΚΌΣ"}


class GreekPassportValidator:
    """
    Runs a series of hard-coded validation rules against GreekPassportData.

    Usage::

        validator = GreekPassportValidator()
        report = validator.validate(passport_data)
        print(report.summary())
    """

    def validate(self, data: GreekPassportData) -> PassportValidationReport:
        """
        Run all validation checks and return a PassportValidationReport.

        Args:
            data: Passport data extracted by OCR.

        Returns:
            Report containing results for all checks.
        """
        report = PassportValidationReport()
        checks = [
            # ── MRZ checks (high risk, run first) ────────────────────────────
            self._check_mrz_line_lengths,
            self._check_mrz_line1_prefix,
            self._check_mrz_passport_number_check_digit,
            self._check_mrz_dob_check_digit,
            self._check_mrz_expiry_check_digit,
            # ── Document number (high risk) ───────────────────────────────────
            self._check_passport_number_format,
            self._check_passport_number_consistency,
            # ── Core fields (high risk) ───────────────────────────────────────
            self._check_sex_field,
            self._check_date_ordering,
            self._check_height_range,
            # ── Validity & nationality (medium risk) ──────────────────────────
            self._check_passport_validity_period,
            self._check_validity_period_standard,
            self._check_nationality_vs_issuing_country,
            # ── Low risk audit log ────────────────────────────────────────────
            self._check_minor_independent_passport,
            self._check_passport_age,
        ]
        for check in checks:
            result = check(data)
            if result is not None:
                report.results.append(result)
        return report

    # ── Individual check methods ──────────────────────────────────────────────

    def _check_passport_number_format(
        self, data: GreekPassportData
    ) -> ValidationResult:
        """Rule 6: Passport number must be 2 uppercase letters + 7 digits."""
        name = "Passport Number Format"
        pno = data.passport_number
        if not pno:
            return ValidationResult(name, False, "Passport number missing.")
        pno_clean = pno.strip().upper()
        if _PASSPORT_NO_RE.match(pno_clean):
            return ValidationResult(name, True, f"Format correct: {pno_clean}")
        return ValidationResult(
            name, False,
            f"Passport number '{pno}' does not match format "
            f"(2 uppercase letters + 7 digits, e.g. AB1234567)."
        )

    def _check_mrz_line1_prefix(
        self, data: GreekPassportData
    ) -> ValidationResult:
        """Rule 2: MRZ line 1 must start with P<GRC."""
        name = "MRZ Line 1 Prefix"
        mrz1 = data.mrz_line1
        if not mrz1:
            return ValidationResult(name, False, "MRZ line 1 missing.")
        if mrz1.startswith("P<GRC"):
            return ValidationResult(name, True, "MRZ line 1 starts with P<GRC.")
        return ValidationResult(
            name, False,
            f"MRZ line 1 does not start with P<GRC. Actual: '{mrz1[:10]}...'"
        )

    def _check_mrz_passport_number_check_digit(
        self, data: GreekPassportData
    ) -> ValidationResult:
        """Rule 3: Validate ICAO check digit for MRZ line 2 passport number (pos 0–8, check at pos 9)."""
        name = "MRZ Passport No. Check Digit"
        mrz2 = data.mrz_line2
        if not mrz2 or len(mrz2) < 10:
            return ValidationResult(name, False, "MRZ line 2 missing or too short to verify check digit.")
        passport_field = mrz2[:9]
        check_char = mrz2[9]
        if not check_char.isdigit():
            return ValidationResult(
                name, False,
                f"MRZ line 2 position 9 (check digit) is not a digit: '{check_char}'."
            )
        expected = compute_mrz_check_digit(passport_field)
        actual = int(check_char)
        if expected == actual:
            return ValidationResult(
                name, True,
                f"MRZ passport number '{passport_field}' check digit correct ({actual})."
            )
        return ValidationResult(
            name, False,
            f"MRZ passport number '{passport_field}' check digit mismatch: "
            f"expected {expected}, got {actual}."
        )

    def _check_passport_number_consistency(
        self, data: GreekPassportData
    ) -> ValidationResult:
        """Rule 7: Data page passport number must match MRZ line 2 characters 0–8."""
        name = "Passport Number Consistency"
        pno = data.passport_number
        mrz2 = data.mrz_line2
        if not pno:
            return ValidationResult(name, False, "Data page passport number missing; cannot compare.")
        if not mrz2 or len(mrz2) < 9:
            return ValidationResult(name, False, "MRZ line 2 missing or too short; cannot compare.")
        pno_clean = pno.strip().upper().replace(" ", "")
        mrz_pno = mrz2[:9].replace("<", "").strip()
        pno_padded = pno_clean.ljust(9, "<")[:9]
        if pno_padded == mrz2[:9]:
            return ValidationResult(
                name, True,
                f"Passport number consistent: data page '{pno_clean}' matches MRZ '{mrz_pno}'."
            )
        return ValidationResult(
            name, False,
            f"Passport number mismatch: data page '{pno_clean}', MRZ '{mrz_pno}'."
        )

    def _check_sex_field(self, data: GreekPassportData) -> ValidationResult:
        """Rule 8: Sex field must be M, F, or X."""
        name = "Sex Field"
        sex = data.sex
        if not sex:
            return ValidationResult(name, False, "Sex field missing.")
        sex_upper = sex.strip().upper()
        if sex_upper in {"M", "F", "X"}:
            return ValidationResult(name, True, f"Sex field valid: '{sex_upper}'.")
        return ValidationResult(
            name, False,
            f"Sex field '{sex}' is invalid (only M, F, or X are allowed)."
        )

    def _check_date_ordering(self, data: GreekPassportData) -> ValidationResult:
        """
        Rule 9: Date logic checks.
        - Date of birth < date of issue
        - Date of issue < date of expiry
        """
        name = "Date Ordering"
        dob = parse_greek_date(data.date_of_birth)
        doi = parse_greek_date(data.date_of_issue)
        doe = parse_greek_date(data.date_of_expiry)

        missing = []
        if dob is None:
            missing.append("date of birth missing or invalid format")
        if doi is None:
            missing.append("date of issue missing or invalid format")
        if doe is None:
            missing.append("date of expiry missing or invalid format")

        if missing:
            return ValidationResult(
                name, False,
                "; ".join(missing) + " — date ordering check skipped."
            )

        issues = []
        if dob >= doi:
            issues.append(f"date of birth ({dob}) is not before date of issue ({doi})")
        if doi >= doe:
            issues.append(f"date of issue ({doi}) is not before date of expiry ({doe})")
        if not issues:
            return ValidationResult(
                name, True,
                f"Date ordering correct: DOB {dob} < issue {doi} < expiry {doe}."
            )
        return ValidationResult(name, False, "; ".join(issues) + ".")

    def _check_passport_validity_period(
        self, data: GreekPassportData
    ) -> ValidationResult:
        """
        Rule 11: Validity period length check.
        - Age at issue < 14  -> 3 years
        - Age at issue >= 14 -> 5 years
        Tolerance: ±1 day (to accommodate month-length differences).
        """
        name = "Validity Period Length"
        dob = parse_greek_date(data.date_of_birth)
        doi = parse_greek_date(data.date_of_issue)
        doe = parse_greek_date(data.date_of_expiry)

        if dob is None or doi is None or doe is None:
            return ValidationResult(
                name, False,
                "Date of birth / issue / expiry missing — cannot verify validity period.",
                severity="warning",
            )

        age_at_issue = (
            doi.year - dob.year
            - ((doi.month, doi.day) < (dob.month, dob.day))
        )
        expected_years = (
            _MINOR_VALIDITY_YEARS
            if age_at_issue < _MINOR_AGE_THRESHOLD
            else _ADULT_VALIDITY_YEARS
        )

        try:
            exp_month = doi.month
            exp_day   = doi.day
            exp_year  = doi.year + expected_years
            import calendar
            max_day = calendar.monthrange(exp_year, exp_month)[1]
            exp_day = min(exp_day, max_day)
            expected_date = date(exp_year, exp_month, exp_day)
        except ValueError:
            expected_date = None

        label = "Minor" if age_at_issue < _MINOR_AGE_THRESHOLD else "Adult"
        if expected_date is not None:
            diff = abs((doe - expected_date).days)
            if diff <= 1:
                return ValidationResult(
                    name, True,
                    f"{label} passport (age {age_at_issue} at issue), "
                    f"validity {expected_years} yr — expiry date correct ({doe})."
                )
            return ValidationResult(
                name, False,
                f"{label} passport (age {age_at_issue} at issue) should be valid "
                f"{expected_years} yr. Expected expiry ~{expected_date}, "
                f"actual {doe} (off by {diff} days)."
            )
        return ValidationResult(
            name, False,
            f"Cannot compute expected expiry date ({doi} + {expected_years} yr).",
            severity="warning",
        )

    def _check_height_range(self, data: GreekPassportData) -> ValidationResult:
        """
        Rule 10 (High risk): Height < 0.50 m or > 2.30 m is unreasonable.

        Height field uses a comma decimal separator (e.g. '1,82' means 1.82 m).
        """
        name = "Height Anomaly"
        height_str = data.height
        if not height_str:
            return ValidationResult(name, False, "Height field missing.", severity="warning")
        normalized = height_str.strip().replace(",", ".")
        try:
            height_m = float(normalized)
        except ValueError:
            return ValidationResult(
                name, False,
                f"Height '{height_str}' cannot be parsed as a number.",
                severity="warning",
            )
        if _HEIGHT_MIN_M <= height_m <= _HEIGHT_MAX_M:
            return ValidationResult(
                name, True,
                f"Height {height_m:.2f} m is within acceptable range "
                f"({_HEIGHT_MIN_M}–{_HEIGHT_MAX_M} m)."
            )
        return ValidationResult(
            name, False,
            f"Height {height_m:.2f} m is outside acceptable range "
            f"(< {_HEIGHT_MIN_M} m or > {_HEIGHT_MAX_M} m) — flagged as anomalous.",
            severity="error",
        )

    def _check_mrz_dob_check_digit(
        self, data: GreekPassportData
    ) -> ValidationResult:
        """Rule 4: Validate ICAO check digit for MRZ date of birth (pos 13–18, check at pos 19)."""
        name = "MRZ Date of Birth Check Digit"
        mrz2 = data.mrz_line2
        if not mrz2 or len(mrz2) < 20:
            return ValidationResult(name, False, "MRZ line 2 missing or too short.")
        dob_field  = mrz2[13:19]
        check_char = mrz2[19]
        if not check_char.isdigit():
            return ValidationResult(
                name, False,
                f"MRZ date of birth check digit (pos 19) is not a digit: '{check_char}'."
            )
        expected = compute_mrz_check_digit(dob_field)
        actual   = int(check_char)
        if expected == actual:
            return ValidationResult(
                name, True,
                f"MRZ date of birth '{dob_field}' check digit correct ({actual})."
            )
        return ValidationResult(
            name, False,
            f"MRZ date of birth '{dob_field}' check digit mismatch: "
            f"expected {expected}, got {actual}."
        )

    def _check_mrz_expiry_check_digit(
        self, data: GreekPassportData
    ) -> ValidationResult:
        """Rule 5: Validate ICAO check digit for MRZ expiry date (pos 21–26, check at pos 27)."""
        name = "MRZ Expiry Date Check Digit"
        mrz2 = data.mrz_line2
        if not mrz2 or len(mrz2) < 28:
            return ValidationResult(name, False, "MRZ line 2 missing or too short.")
        expiry_field = mrz2[21:27]
        check_char   = mrz2[27]
        if not check_char.isdigit():
            return ValidationResult(
                name, False,
                f"MRZ expiry date check digit (pos 27) is not a digit: '{check_char}'."
            )
        expected = compute_mrz_check_digit(expiry_field)
        actual   = int(check_char)
        if expected == actual:
            return ValidationResult(
                name, True,
                f"MRZ expiry date '{expiry_field}' check digit correct ({actual})."
            )
        return ValidationResult(
            name, False,
            f"MRZ expiry date '{expiry_field}' check digit mismatch: "
            f"expected {expected}, got {actual}."
        )

    def _check_mrz_line_lengths(
        self, data: GreekPassportData
    ) -> ValidationResult:
        """Rule 1: Both MRZ lines must be exactly 44 characters."""
        name = "MRZ Line Length"
        mrz1 = data.mrz_line1
        mrz2 = data.mrz_line2
        issues = []
        if mrz1 is None:
            issues.append("MRZ line 1 missing")
        elif len(mrz1) != _MRZ_LINE_LEN:
            issues.append(f"MRZ line 1 length {len(mrz1)} (expected {_MRZ_LINE_LEN})")
        if mrz2 is None:
            issues.append("MRZ line 2 missing")
        elif len(mrz2) != _MRZ_LINE_LEN:
            issues.append(f"MRZ line 2 length {len(mrz2)} (expected {_MRZ_LINE_LEN})")
        if issues:
            return ValidationResult(name, False, "; ".join(issues) + ".")
        return ValidationResult(
            name, True,
            f"Both MRZ lines are {_MRZ_LINE_LEN} characters."
        )

    # ── Medium risk rules ─────────────────────────────────────────────────────

    def _check_validity_period_standard(
        self, data: GreekPassportData
    ) -> ValidationResult:
        """
        Rule 12 (Medium risk): Validity period should be a standard number of years
        (1 / 2 / 3 / 5 / 10).

        A non-standard period may indicate a data entry error or forgery and
        should be flagged for manual review.
        """
        name = "Non-Standard Validity Period"
        doi = parse_greek_date(data.date_of_issue)
        doe = parse_greek_date(data.date_of_expiry)
        if doi is None or doe is None:
            return ValidationResult(
                name, False,
                "Date of issue / expiry missing — cannot assess validity period.",
                severity="warning",
            )
        total_days = (doe - doi).days
        if total_days <= 0:
            # Date ordering error already reported by _check_date_ordering
            return ValidationResult(
                name, True,
                "Negative validity period — date ordering error reported separately."
            )
        approx_years = round(total_days / 365.25)
        if approx_years in _STANDARD_VALIDITY_YEARS:
            return ValidationResult(
                name, True,
                f"Validity period ~{approx_years} yr ({total_days} days) is standard."
            )
        return ValidationResult(
            name, False,
            f"Validity period ~{approx_years} yr ({total_days} days) is non-standard "
            f"(expected one of {sorted(_STANDARD_VALIDITY_YEARS)}) — manual review recommended.",
            severity="warning",
        )

    def _check_nationality_vs_issuing_country(
        self, data: GreekPassportData
    ) -> ValidationResult:
        """
        Rule 13 (Medium risk): Nationality field must match MRZ issuing country code.

        MRZ line 2 positions 10–12 hold the 3-letter country code (GRC for Greece).
        The data page nationality field should correspond (HELLENIC / ΕΛΛΗΝΙΚΗ etc.).
        """
        name = "Nationality vs Issuing Country"
        nationality = data.nationality
        mrz2 = data.mrz_line2

        mrz_country: Optional[str] = None
        if mrz2 and len(mrz2) >= 13:
            mrz_country = mrz2[10:13].replace("<", "").strip()

        if not nationality and not mrz_country:
            return ValidationResult(
                name, False,
                "Both nationality field and MRZ country code are missing — cannot compare.",
                severity="warning",
            )

        if mrz_country and nationality:
            nat_upper    = nationality.strip().upper()
            is_greek_mrz = (mrz_country == "GRC")
            nat_is_greek = any(kw in nat_upper for kw in _GREEK_NATIONALITY_KEYWORDS)
            if is_greek_mrz and nat_is_greek:
                return ValidationResult(
                    name, True,
                    f"Nationality ({nationality}) matches MRZ country code ({mrz_country})."
                )
            if is_greek_mrz and not nat_is_greek:
                return ValidationResult(
                    name, False,
                    f"MRZ country code is {mrz_country} but nationality field is '{nationality}' "
                    f"which does not contain an expected Greek keyword — manual review recommended.",
                    severity="warning",
                )
            return ValidationResult(
                name, False,
                f"MRZ country code '{mrz_country}' does not match expected Greek code (GRC); "
                f"data page nationality: '{nationality}'.",
                severity="warning",
            )

        if not mrz_country:
            return ValidationResult(
                name, False,
                f"MRZ country code missing — cannot compare with data page nationality ({nationality}).",
                severity="warning",
            )
        return ValidationResult(
            name, False,
            f"Data page nationality missing — cannot compare with MRZ country code ({mrz_country}).",
            severity="warning",
        )

    # ── Low risk rules (audit log) ────────────────────────────────────────────

    def _check_minor_independent_passport(
        self, data: GreekPassportData
    ) -> ValidationResult:
        """
        Rule 14 (Low risk): Age < 16 at issue with an independent passport (recorded only).

        Greece permits minors to hold their own passport; this rule logs the fact
        for audit purposes without affecting the overall verdict.
        """
        name = "Minor Independent Passport"
        dob = parse_greek_date(data.date_of_birth)
        doi = parse_greek_date(data.date_of_issue)
        if dob is None or doi is None:
            return ValidationResult(
                name, False,
                "Date of birth / issue missing — cannot determine age at issue.",
                severity="info",
            )
        age_at_issue = (
            doi.year - dob.year
            - ((doi.month, doi.day) < (dob.month, dob.day))
        )
        if age_at_issue < _MINOR_INDEPENDENT_AGE:
            return ValidationResult(
                name, False,
                f"Holder was {age_at_issue} years old at issue "
                f"(< {_MINOR_INDEPENDENT_AGE}) — minor independent passport, logged for audit.",
                severity="info",
            )
        return ValidationResult(
            name, True,
            f"Holder was {age_at_issue} years old at issue — meets adult passport age requirement."
        )

    def _check_passport_age(
        self, data: GreekPassportData
    ) -> ValidationResult:
        """
        Rule 15 (Low risk): Passport issued more than 9 years ago is approaching or
        past the typical 10-year validity limit (recorded only).
        """
        name = "Passport Overdue for Renewal"
        doi = parse_greek_date(data.date_of_issue)
        if doi is None:
            return ValidationResult(
                name, False,
                "Date of issue missing — cannot assess passport age.",
                severity="info",
            )
        today = date.today()
        years_since_issue = (today - doi).days / 365.25
        if years_since_issue > _PASSPORT_OLD_YEARS:
            return ValidationResult(
                name, False,
                f"Passport issued {doi}, {years_since_issue:.1f} years ago "
                f"(> {_PASSPORT_OLD_YEARS} yr) — approaching / past typical 10-year limit, "
                f"logged for audit.",
                severity="info",
            )
        return ValidationResult(
            name, True,
            f"Passport issued {doi}, {years_since_issue:.1f} years ago — within normal age range."
        )
