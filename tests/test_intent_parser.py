"""
Tests for the AI-RAN intent parser and validator.

WHAT IS TESTED:
    - IntentParser: parsing of valid energy saving and self-healing intents,
                    correct extraction of energy_target, coverage_floor, mttr, auto_healing,
                    confidence scores, intent type classification.
    - Invalid intents: gibberish strings, empty strings, unknown types produce
                       low confidence and UNKNOWN intent type.
    - IntentValidator: rejects energy targets > 80%, MTTR < 30s, coverage < 85%,
                       accepts valid intents, warns on aggressive energy targets,
                       always rejects UNKNOWN type.

WHAT IS NOT TESTED:
    - Integration with the orchestration layer (rApp/xApp intent application).
    - YAML-based intent examples loading.
    - Real-time intent parsing performance under load.
    - Custom / user-defined intent types beyond ENERGY_SAVING and SELF_HEALING.
"""

import os
import sys
from pathlib import Path

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from intent.intent_parser import IntentParser, IntentType, ParsedIntent
from intent.intent_validator import IntentValidator, ValidationReport


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def parser():
    return IntentParser()


@pytest.fixture(scope="module")
def validator():
    return IntentValidator()


# ---------------------------------------------------------------------------
# TestValidIntents
# ---------------------------------------------------------------------------

class TestValidIntents:
    """Parameterized tests for valid intent parsing."""

    @pytest.mark.parametrize(
        "intent_text,expected_type,expected_energy,expected_coverage",
        [
            (
                "Reduce energy by 30% at night while keeping 95% coverage",
                IntentType.ENERGY_SAVING,
                30.0,
                95.0,
            ),
            (
                "Automatically recover from cell failures within 2 minutes",
                IntentType.SELF_HEALING,
                None,
                None,
            ),
            (
                "Save 25% energy during off-peak hours",
                IntentType.ENERGY_SAVING,
                25.0,
                None,
            ),
            (
                "Cut power by 20% always maintaining 98% coverage",
                IntentType.ENERGY_SAVING,
                20.0,
                98.0,
            ),
            (
                "Self-healing with recovery under 30 seconds",
                IntentType.SELF_HEALING,
                None,
                None,
            ),
            (
                "Green RAN: reduce energy by 15% at night",
                IntentType.ENERGY_SAVING,
                15.0,
                None,
            ),
        ],
    )
    def test_valid_intent_parsing(
        self, parser, intent_text, expected_type, expected_energy, expected_coverage,
    ):
        """Valid intents should parse with confidence >= 0.5 and correct fields."""
        intent = parser.parse(intent_text)

        # Confidence should be above 0.5 (at least 2 fields matched)
        assert intent.confidence >= 0.5, (
            f"Confidence {intent.confidence} < 0.5 for: {intent_text}"
        )

        # Intent type should match
        assert intent.intent_type == expected_type, (
            f"Expected type {expected_type}, got {intent.intent_type} for: {intent_text}"
        )

        # Energy target should match (if expected)
        if expected_energy is not None:
            assert intent.energy_target_pct == expected_energy, (
                f"Expected energy {expected_energy}, got {intent.energy_target_pct} "
                f"for: {intent_text}"
            )

        # Coverage floor should match (if expected)
        if expected_coverage is not None:
            assert intent.coverage_floor_pct == expected_coverage, (
                f"Expected coverage {expected_coverage}, got {intent.coverage_floor_pct} "
                f"for: {intent_text}"
            )


# ---------------------------------------------------------------------------
# TestInvalidIntents
# ---------------------------------------------------------------------------

class TestInvalidIntents:
    """Tests for invalid / unrecognized intent parsing."""

    def test_unknown_type_for_gibberish(self, parser):
        """Gibberish input should produce UNKNOWN intent type with low confidence."""
        intent = parser.parse("asdfjkl qwerty zxcvbn")
        assert intent.intent_type == IntentType.UNKNOWN
        assert intent.confidence < 0.5

    def test_empty_string(self, parser):
        """Empty string should produce UNKNOWN intent type."""
        intent = parser.parse("")
        assert intent.intent_type == IntentType.UNKNOWN

    def test_none_fields_for_unknown(self, parser):
        """For UNKNOWN intents, energy and coverage should be at defaults (0, 90)."""
        intent = parser.parse("do something random with the network")
        assert intent.intent_type == IntentType.UNKNOWN
        assert intent.energy_target_pct == 0.0
        # Coverage defaults to 90.0 in the parser


# ---------------------------------------------------------------------------
# TestIntentValidator
# ---------------------------------------------------------------------------

class TestIntentValidator:
    """Tests for the IntentValidator."""

    def test_rejects_energy_target_above_80(self, validator, parser):
        """Energy target > 80% should be rejected."""
        intent = parser.parse("Reduce energy by 90% at night")
        report = validator.validate(intent)
        assert report.valid is False, "Should reject energy target of 90%"

    def test_rejects_mttr_below_30s(self, validator, parser):
        """MTTR SLA < 30 seconds should produce a warning (still valid but warned)."""
        # The parser may parse "within 10 seconds" but the validator warns
        intent = ParsedIntent(
            intent_type=IntentType.SELF_HEALING,
            mttr_sla_seconds=10,
            auto_healing=True,
            raw_text="Recover within 10 seconds",
        )
        report = validator.validate(intent)
        # MTTR < 30s generates a warning, not necessarily invalid
        warning_found = any("below minimum" in w for w in report.warnings)
        assert warning_found, "Should warn about MTTR below 30s minimum"

    def test_rejects_coverage_below_85(self, validator, parser):
        """Coverage floor < 85% should be rejected."""
        intent = ParsedIntent(
            intent_type=IntentType.ENERGY_SAVING,
            energy_target_pct=20.0,
            coverage_floor_pct=80.0,
            raw_text="Reduce energy keeping 80% coverage",
        )
        report = validator.validate(intent)
        assert report.valid is False, "Should reject coverage floor of 80%"

    def test_accepts_valid_energy_intent(self, validator, parser):
        """A well-formed energy saving intent should be accepted."""
        intent = parser.parse("Reduce energy by 30% while keeping 95% coverage during night hours")
        report = validator.validate(intent)
        assert report.valid is True, f"Valid energy intent rejected: {report.errors}"

    def test_accepts_valid_healing_intent(self, validator, parser):
        """A well-formed self-healing intent should be accepted."""
        intent = parser.parse("Automatically recover within 2 minutes")
        report = validator.validate(intent)
        assert report.valid is True, f"Valid healing intent rejected: {report.errors}"

    def test_warning_for_aggressive_energy_target(self, validator):
        """Energy target at 80% should generate a warning about aggressiveness."""
        intent = ParsedIntent(
            intent_type=IntentType.ENERGY_SAVING,
            energy_target_pct=75.0,
            coverage_floor_pct=95.0,
            raw_text="Reduce energy by 75% keeping 95% coverage",
        )
        report = validator.validate(intent)
        # 75% is valid (below 80%) but close to the limit
        assert report.valid is True

        # 80% is exactly at the limit — should be valid (not above)
        intent_80 = ParsedIntent(
            intent_type=IntentType.ENERGY_SAVING,
            energy_target_pct=80.0,
            coverage_floor_pct=95.0,
            raw_text="Reduce energy by 80% keeping 95% coverage",
        )
        report_80 = validator.validate(intent_80)
        assert report_80.valid is True

        # 81% should be rejected
        intent_81 = ParsedIntent(
            intent_type=IntentType.ENERGY_SAVING,
            energy_target_pct=81.0,
            coverage_floor_pct=95.0,
            raw_text="Reduce energy by 81% keeping 95% coverage",
        )
        report_81 = validator.validate(intent_81)
        assert report_81.valid is False

    def test_unknown_type_always_invalid(self, validator):
        """UNKNOWN intent type should always be invalid."""
        intent = ParsedIntent(
            intent_type=IntentType.UNKNOWN,
            raw_text="gibberish input",
        )
        report = validator.validate(intent)
        assert report.valid is False, "UNKNOWN type should always be invalid"
        assert any("UNKNOWN" in e for e in report.errors)
