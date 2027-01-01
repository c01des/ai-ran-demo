"""
5G Intent Parser for AI RAN.

Parses natural language intent strings into structured ParsedIntent objects
that the orchestration layer can translate into A1 policies for 5G gNB
management (e.g. gNB cell shutdown for energy saving, gNB recovery for
self-healing).

EXAMPLES:
    "Reduce energy by 30% while keeping 95% SS-RSRP during night hours"
        -> IntentType.ENERGY_SAVING, energy_target=30, coverage_floor=95,
           active_hours=[0..7], confidence=1.0

    "Save 25% energy maintaining 98% SS-RSRP during off-peak hours,
     automatically recover gNB within 2 minutes"
        -> IntentType.ENERGY_SAVING + SELF_HEALING keywords, energy_target=25,
           coverage_floor=98, active_hours=[0..6,22..23], auto_heal=True,
           mttr_sla=120s, confidence=1.0

    "Always keep 90% SS-RSRP with auto-heal under 1 hour"
        -> IntentType.SELF_HEALING, coverage_floor=90, active_hours=[0..23],
           auto_heal=True, mttr_sla=3600s, confidence=1.0
"""

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class IntentType(Enum):
    ENERGY_SAVING = "energy_saving"
    SELF_HEALING = "self_healing"
    UNKNOWN = "unknown"


# Predefined active hour ranges
NIGHT_HOURS = list(range(0, 8))           # 0-7
OFF_PEAK_HOURS = list(range(0, 7)) + list(range(22, 24))  # 0-6, 22-23
PEAK_HOURS = list(range(8, 22))          # 8-21
ALWAYS_HOURS = list(range(0, 24))        # 0-23


@dataclass
class ParsedIntent:
    intent_type: IntentType
    energy_target_pct: float = 0.0
    coverage_floor_pct: float = 90.0
    active_hours: list[int] = field(default_factory=lambda: list(range(0, 24)))
    mttr_sla_seconds: int = 300
    auto_healing: bool = False
    raw_text: str = ""
    confidence: float = 0.0
    fields_in_text: list[str] = field(default_factory=list)  # the others are default values

    def floor_or(self, configured_floor_pct: float) -> float:
        """Coverage floor of the text, or the configured one if the text has none."""
        if "coverage_floor_pct" in self.fields_in_text:
            return self.coverage_floor_pct
        return configured_floor_pct

    def to_dict(self) -> dict:
        return {
            "intent_type": self.intent_type.value,
            "energy_target_pct": self.energy_target_pct,
            "coverage_floor_pct": self.coverage_floor_pct,
            "active_hours": self.active_hours,
            "mttr_sla_seconds": self.mttr_sla_seconds,
            "auto_healing": self.auto_healing,
            "raw_text": self.raw_text,
            "confidence": self.confidence,
        }


class IntentParser:
    """Parses natural language 5G RAN intent into structured ParsedIntent objects (gNB energy/shutdown/recovery)."""

    # Regex patterns
    _ENERGY_PCT_PATTERN = re.compile(
        r"(?:reduce|cut|save|lower|decrease)\s+(?:energy|power)\s+by\s+(\d+)%|"
        r"save\s+(\d+)%\s+energy",
        re.IGNORECASE,
    )

    _COVERAGE_PATTERN = re.compile(
        r"(?:keep|keeping|maintain|maintaining|preserve|preserving|at\s+least|above|minimum)"
        r"\s+(\d+)%\s+(?:coverage|SS-RSRP)|"
        r"(?:coverage|SS-RSRP)\s+(?:above|over|(?:of\s+)?at\s+least)\s+(\d+)%",
        re.IGNORECASE,
    )

    _NIGHT_PATTERN = re.compile(r"\b(night|nighttime|night\s*hours)\b", re.IGNORECASE)
    _OFF_PEAK_PATTERN = re.compile(r"\b(off-?peak|off\s*peak)\b", re.IGNORECASE)
    _PEAK_PATTERN = re.compile(r"\b(peak|peak\s*hours)\b", re.IGNORECASE)
    _ALWAYS_PATTERN = re.compile(r"\b(always|24[/\s]*7|all\s*day|continuously)\b", re.IGNORECASE)

    _MTTR_PATTERN = re.compile(
        r"(?:within|in|under|less\s*than|at\s*most|maximum)\s+"
        r"(\d+)\s*(seconds?|secs?|s|minutes?|mins?|m|hours?|hrs?|h)",
        re.IGNORECASE,
    )

    _AUTO_HEAL_PATTERN = re.compile(
        r"(?:automatically\s+recover|auto-?heal|self-?healing|auto\s*recovery|self\s*heal)",
        re.IGNORECASE,
    )

    # Keyword sets for classification fallback
    _ENERGY_KEYWORDS = {"energy", "power", "save", "reduce", "consumption", "watts", "efficiency"}
    _HEALING_KEYWORDS = {"recover", "heal", "healing", "restore", "failover", "fail", "outage", "self-heal"}

    def parse(self, text: str) -> ParsedIntent:
        """Parse a 5G intent string into a ParsedIntent object.

        Args:
            text: Natural language intent string (e.g. "Reduce gNB energy by 20% keeping 95% SS-RSRP").

        Returns:
            ParsedIntent with extracted fields and confidence score.
        """
        energy_target = 0.0
        coverage_floor = 90.0
        active_hours = list(range(0, 24))
        mttr_sla = 300
        auto_healing = False
        found: list[str] = []
        total_fields = 5  # energy, coverage, active_hours, mttr, auto_heal

        # Extract energy target percentage
        energy_match = self._ENERGY_PCT_PATTERN.search(text)
        if energy_match:
            energy_target = float(energy_match.group(1) or energy_match.group(2))
            found.append("energy_target_pct")

        # Extract coverage floor percentage (SS-RSRP threshold)
        coverage_match = self._COVERAGE_PATTERN.search(text)
        if coverage_match:
            coverage_floor = float(coverage_match.group(1) or coverage_match.group(2))
            found.append("coverage_floor_pct")

        # Extract active hours
        if self._NIGHT_PATTERN.search(text):
            active_hours = NIGHT_HOURS
            found.append("active_hours")
        elif self._OFF_PEAK_PATTERN.search(text):
            active_hours = OFF_PEAK_HOURS
            found.append("active_hours")
        elif self._PEAK_PATTERN.search(text):
            active_hours = PEAK_HOURS
            found.append("active_hours")
        elif self._ALWAYS_PATTERN.search(text):
            active_hours = ALWAYS_HOURS
            found.append("active_hours")

        # Extract MTTR SLA
        mttr_match = self._MTTR_PATTERN.search(text)
        if mttr_match:
            value = int(mttr_match.group(1))
            unit = mttr_match.group(2).lower()
            mttr_sla = value * {"s": 1, "m": 60, "h": 3600}[unit[0]]
            found.append("mttr_sla_seconds")

        # Extract auto-healing flag
        if self._AUTO_HEAL_PATTERN.search(text):
            auto_healing = True
            found.append("auto_healing")

        # Classify intent type
        intent_type = self._classify_intent(text, energy_target, auto_healing)

        # Compute confidence (5G-specific: how well the intent matches RAN domain)
        confidence = self._compute_confidence(len(found), total_fields)

        return ParsedIntent(
            intent_type=intent_type,
            energy_target_pct=energy_target,
            coverage_floor_pct=coverage_floor,
            active_hours=active_hours,
            mttr_sla_seconds=mttr_sla,
            auto_healing=auto_healing,
            raw_text=text,
            confidence=confidence,
            fields_in_text=found,
        )

    def _classify_intent(self, text: str, energy_target: float, auto_healing: bool) -> IntentType:
        """Classify the 5G intent type based on extracted fields and keywords (gNB energy/recovery)."""
        text_lower = text.lower()
        words = set(re.findall(r"\w+", text_lower))

        has_energy = energy_target > 0 or bool(words & self._ENERGY_KEYWORDS)
        has_healing = auto_healing or bool(words & self._HEALING_KEYWORDS)

        if has_energy and has_healing:
            return IntentType.ENERGY_SAVING  # Default to energy when both present
        elif has_energy:
            return IntentType.ENERGY_SAVING
        elif has_healing:
            return IntentType.SELF_HEALING
        else:
            return IntentType.UNKNOWN

    def _compute_confidence(self, matched_fields: int, total_fields: int) -> float:
        """Compute 5G intent confidence as matched_fields / total_fields, with bonus."""
        if total_fields == 0:
            return 0.0
        base = matched_fields / total_fields
        # Bonus for having 2+ fields matched
        if matched_fields >= 2:
            base = min(1.0, base + 0.1)
        return round(base, 2)


# =============================================================================
# Test snippet
# =============================================================================
if __name__ == "__main__":
    parser = IntentParser()

    test_cases = [
        # 1: Energy saving with SS-RSRP and night hours
        "Reduce energy by 30% while keeping 95% SS-RSRP during night hours",
        # 2: Save energy with off-peak and auto-heal
        "Save 25% energy maintaining 98% SS-RSRP during off-peak, auto-heal within 2 minutes",
        # 3: Always-on SS-RSRP with self-healing
        "Always keep 90% SS-RSRP with self-healing under 1 hour",
        # 4: Peak hours energy reduction
        "Cut energy by 20% preserving 92% SS-RSRP during peak hours",
        # 5: Simple energy save
        "Reduce energy by 15%",
        # 6: Auto-heal only
        "Automatically recover gNB within 30 seconds",
        # 7: 24/7 SS-RSRP with auto-heal
        "Maintaining 97% SS-RSRP 24/7 with auto-heal in 5 minutes",
    ]

    for i, text in enumerate(test_cases, 1):
        intent = parser.parse(text)
        d = intent.to_dict()
        print(f"\nTest {i}: \"{text}\"")
        print(f"  type={d['intent_type']}, energy={d['energy_target_pct']}%, "
              f"coverage={d['coverage_floor_pct']}%, "
              f"active_hours={d['active_hours']}, "
              f"mttr={d['mttr_sla_seconds']}s, "
              f"auto_heal={d['auto_healing']}, "
              f"confidence={d['confidence']}")
