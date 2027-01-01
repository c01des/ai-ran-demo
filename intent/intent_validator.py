"""
5G Intent Validator for AI RAN.

Validates ParsedIntent objects against configurable thresholds to ensure
that only sane, actionable intents reach the orchestration layer for 5G
gNB management (energy saving via gNB cell shutdown, self-healing via
gNB recovery).

Checks performed:
    - Intent type is not UNKNOWN
    - Energy target percentage is within [0, 80] (gNB cell shutdown aggressiveness)
    - SS-RSRP floor percentage is within [85, 100]
    - MTTR SLA is within [30s, 3600s] (gNB recovery time)
    - Required fields present for each intent type
    - Active hours list is non-empty and valid
"""

from dataclasses import dataclass, field
from typing import Any

from intent.intent_parser import IntentType, ParsedIntent


@dataclass
class ValidationReport:
    valid: bool = True
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def add_error(self, message: str) -> None:
        self.errors.append(message)
        self.valid = False

    def add_warning(self, message: str) -> None:
        self.warnings.append(message)

    def to_dict(self) -> dict:
        return {
            "valid": self.valid,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
        }


class IntentValidator:
    """Validates ParsedIntent objects against configured thresholds for 5G gNB management."""

    # Configurable thresholds
    MIN_ENERGY_TARGET_PCT = 0
    MAX_ENERGY_TARGET_PCT = 80
    MIN_COVERAGE_FLOOR_PCT = 85
    MAX_COVERAGE_FLOOR_PCT = 100
    MIN_MTTR_SLA_SECONDS = 30
    MAX_MTTR_SLA_SECONDS = 3600

    def __init__(self, config: dict | None = None):
        """Initialize with optional config overrides for 5G thresholds.

        Args:
            config: Optional dict with keys like 'max_energy_target_pct', etc.
        """
        if config:
            self.MIN_ENERGY_TARGET_PCT = config.get("min_energy_target_pct", self.MIN_ENERGY_TARGET_PCT)
            self.MAX_ENERGY_TARGET_PCT = config.get("max_energy_target_pct", self.MAX_ENERGY_TARGET_PCT)
            self.MIN_COVERAGE_FLOOR_PCT = config.get("min_coverage_floor_pct", self.MIN_COVERAGE_FLOOR_PCT)
            self.MAX_COVERAGE_FLOOR_PCT = config.get("max_coverage_floor_pct", self.MAX_COVERAGE_FLOOR_PCT)
            self.MIN_MTTR_SLA_SECONDS = config.get("min_mttr_sla_seconds", self.MIN_MTTR_SLA_SECONDS)
            self.MAX_MTTR_SLA_SECONDS = config.get("max_mttr_sla_seconds", self.MAX_MTTR_SLA_SECONDS)

    def validate(self, intent: ParsedIntent, current_state: dict | None = None) -> ValidationReport:
        """Validate a parsed 5G intent against all rules.

        Args:
            intent: The ParsedIntent to validate.
            current_state: Optional current 5G RAN state (for contextual checks).

        Returns:
            ValidationReport with any errors or warnings.
        """
        report = ValidationReport()

        # Check intent type
        if intent.intent_type == IntentType.UNKNOWN:
            report.add_error("Intent type is UNKNOWN — cannot translate to policy")

        # Field validators
        self._validate_energy_target(intent, report)
        self._validate_coverage_floor(intent, report)
        self._validate_mttr_sla(intent, report)
        self._validate_auto_healing(intent, report)
        self._validate_active_hours(intent, report)

        # Required field checks per intent type
        self._validate_required_fields(intent, report)

        return report

    def _validate_energy_target(self, intent: ParsedIntent, report: ValidationReport) -> None:
        """Validate energy target percentage (gNB cell shutdown aggressiveness) is within bounds."""
        if intent.intent_type == IntentType.SELF_HEALING:
            return  # Not required for healing

        value = intent.energy_target_pct
        if value < self.MIN_ENERGY_TARGET_PCT:
            report.add_error(
                f"Energy target {value}% is below minimum {self.MIN_ENERGY_TARGET_PCT}%"
            )
        elif value > self.MAX_ENERGY_TARGET_PCT:
            report.add_error(
                f"Energy target {value}% exceeds maximum {self.MAX_ENERGY_TARGET_PCT}% — too aggressive"
            )
        elif value == 0 and intent.intent_type == IntentType.ENERGY_SAVING:
            report.add_warning("Energy target is 0% — policy will have no effect")

    def _validate_coverage_floor(self, intent: ParsedIntent, report: ValidationReport) -> None:
        """Validate SS-RSRP floor percentage is within bounds."""
        value = intent.coverage_floor_pct
        if value < self.MIN_COVERAGE_FLOOR_PCT:
            report.add_error(
                f"Coverage floor {value}% is below minimum {self.MIN_COVERAGE_FLOOR_PCT}% — risk of poor service"
            )
        elif value > self.MAX_COVERAGE_FLOOR_PCT:
            report.add_error(
                f"Coverage floor {value}% exceeds maximum {self.MAX_COVERAGE_FLOOR_PCT}%"
            )

    def _validate_mttr_sla(self, intent: ParsedIntent, report: ValidationReport) -> None:
        """Validate MTTR SLA (gNB recovery time) is within bounds."""
        if intent.intent_type == IntentType.ENERGY_SAVING and not intent.auto_healing:
            return  # Not strictly required for pure energy saving

        value = intent.mttr_sla_seconds
        if value < self.MIN_MTTR_SLA_SECONDS:
            report.add_warning(
                f"MTTR SLA {value}s is below minimum {self.MIN_MTTR_SLA_SECONDS}s — may be unrealistic"
            )
        elif value > self.MAX_MTTR_SLA_SECONDS:
            report.add_error(
                f"MTTR SLA {value}s exceeds maximum {self.MAX_MTTR_SLA_SECONDS}s — too lenient"
            )

    def _validate_auto_healing(self, intent: ParsedIntent, report: ValidationReport) -> None:
        """Validate auto-healing flag consistency for 5G gNB recovery."""
        if intent.auto_healing and intent.mttr_sla_seconds <= 0:
            report.add_warning("Auto-healing enabled but MTTR SLA is not set")

    def _validate_active_hours(self, intent: ParsedIntent, report: ValidationReport) -> None:
        """Validate active hours list (gNB scheduling window) is non-empty and contains valid hours."""
        if not intent.active_hours:
            report.add_error("Active hours list is empty — policy will never execute")
            return

        invalid_hours = [h for h in intent.active_hours if h < 0 or h > 23]
        if invalid_hours:
            report.add_error(f"Active hours contain invalid values: {invalid_hours}")

        if len(intent.active_hours) == 24:
            report.add_warning("Active hours cover all 24 hours — policy is always active")

    def _validate_required_fields(self, intent: ParsedIntent, report: ValidationReport) -> None:
        """Check that required fields are set for the 5G intent type."""
        if intent.intent_type == IntentType.ENERGY_SAVING:
            if intent.energy_target_pct <= 0:
                report.add_error("ENERGY_SAVING intent requires energy_target_pct > 0")

        elif intent.intent_type == IntentType.SELF_HEALING:
            if intent.mttr_sla_seconds <= 0:
                report.add_error("SELF_HEALING intent requires mttr_sla_seconds > 0")


# =============================================================================
# Test snippet
# =============================================================================
if __name__ == "__main__":
    from intent.intent_parser import IntentParser

    validator = IntentValidator()
    parser = IntentParser()

    # Test 1: Valid 5G energy saving intent
    text1 = "Reduce energy by 30% while keeping 95% SS-RSRP during night hours"
    intent1 = parser.parse(text1)
    report1 = validator.validate(intent1)
    print(f"\nTest 1 (valid energy): \"{text1}\"")
    print(f"  valid={report1.valid}, errors={report1.errors}, warnings={report1.warnings}")

    # Test 2: Invalid — energy target too high (gNB cell shutdown too aggressive)
    text2 = "Reduce energy by 90% keeping 95% SS-RSRP during night"
    intent2 = parser.parse(text2)
    report2 = validator.validate(intent2)
    print(f"\nTest 2 (energy too high): \"{text2}\"")
    print(f"  valid={report2.valid}, errors={report2.errors}, warnings={report2.warnings}")

    # Test 3: Valid self-healing intent (gNB recovery)
    text3 = "Automatically recover gNB within 2 minutes"
    intent3 = parser.parse(text3)
    report3 = validator.validate(intent3)
    print(f"\nTest 3 (valid healing): \"{text3}\"")
    print(f"  valid={report3.valid}, errors={report3.errors}, warnings={report3.warnings}")

    # Test 4: SS-RSRP floor too low
    text4 = "Reduce energy by 30% keeping 80% SS-RSRP during night"
    intent4 = parser.parse(text4)
    report4 = validator.validate(intent4)
    print(f"\nTest 4 (coverage too low): \"{text4}\"")
    print(f"  valid={report4.valid}, errors={report4.errors}, warnings={report4.warnings}")

    # Test 5: Unknown intent type
    text5 = "Just do something"
    intent5 = parser.parse(text5)
    report5 = validator.validate(intent5)
    print(f"\nTest 5 (unknown intent): \"{text5}\"")
    print(f"  valid={report5.valid}, errors={report5.errors}, warnings={report5.warnings}")

    # Test 6: MTTR too lenient (gNB recovery time)
    text6 = "Automatically recover gNB within 2 hours"
    intent6 = parser.parse(text6)
    report6 = validator.validate(intent6)
    print(f"\nTest 6 (MTTR too lenient): \"{text6}\"")
    print(f"  valid={report6.valid}, errors={report6.errors}, warnings={report6.warnings}")

    # Report dict output
    print(f"\nReport 1 to_dict: {report1.to_dict()}")
