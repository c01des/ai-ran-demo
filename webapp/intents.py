"""
The two intents of the operator and their comparison with the result.

The text is parsed at once and never kept. An intent is not a command: the coverage
floor and the hours become limits of the Safety Guard, the energy target and the
recovery time are only compared with what was measured.
"""

from typing import Optional

from intent.intent_parser import IntentParser, ParsedIntent
from intent.intent_validator import IntentValidator
from webapp.recorder import share


class EnergyIntent:
    """Energy target, coverage floor and hours, compared with the day."""

    def __init__(self, tick: int, intent: ParsedIntent, floor_pct: float) -> None:
        self.tick = tick
        self._target_pct = intent.energy_target_pct
        self._floor_pct = floor_pct
        self._hours = intent.active_hours
        self._used = self._all_active = 0.0
        self._lowest_coverage: Optional[float] = None

    def add_tick(self, state, hour: int) -> None:
        if hour in self._hours:
            self._used += state.total_energy_watts
            self._all_active += state.all_active_watts
        coverage = 100 * state.coverage_pct
        self._lowest_coverage = min(coverage, self._lowest_coverage or coverage)

    def status(self) -> dict:
        saved = share(self._all_active - self._used, self._all_active)
        lowest = None if self._lowest_coverage is None else round(self._lowest_coverage, 2)
        return {
            "accepted_tick": self.tick,
            "energy_target_pct": self._target_pct,
            "coverage_floor_pct": self._floor_pct,
            "active_hours": self._hours,
            "saved_pct": saved,
            "energy_met": None if saved is None else saved >= self._target_pct,
            "lowest_coverage_pct": lowest,
            "coverage_met": None if lowest is None else lowest >= self._floor_pct,
        }


class HealingIntent:
    """Longest outage that the operator accepts, compared with the finished outages."""

    def __init__(self, tick: int, intent: ParsedIntent) -> None:
        self.tick = tick
        self._limit_s = intent.mttr_sla_seconds

    def status(self, outages: list) -> dict:
        durations = [
            o["duration_s"] for o in outages
            if o["kind"] == "failure" and o["start_tick"] > self.tick and o["duration_s"] is not None
        ]
        return {
            "accepted_tick": self.tick,
            "recovery_limit_s": self._limit_s,
            "outages": len(durations),
            "outages_within_limit": sum(d <= self._limit_s for d in durations),
            "longest_outage_s": max(durations, default=None),
            "met": max(durations) <= self._limit_s if durations else None,
        }


class IntentDesk:
    """Receives the text of the operator and applies it to the engine."""

    def __init__(self, engine, config: dict) -> None:
        self._engine = engine
        self._parser, self._validator = IntentParser(), IntentValidator(config)
        self.energy: Optional[EnergyIntent] = None
        self.healing: Optional[HealingIntent] = None

    def submit(self, text: str, tick: int) -> dict:
        """Parse, validate and apply, as apply_intent() of closed_loop_runner.py."""
        intent = self._parser.parse(text)
        report = self._validator.validate(intent)
        guard = self._engine.safety_guard
        floor = intent.floor_or(guard.configured_floor_pct)
        kind = intent.intent_type.value
        notes = list(report.warnings)
        if kind == "energy_saving" and intent.auto_healing:
            notes.append("One text gives one intent. The healing part is not applied.")

        if report.valid and kind == "energy_saving":
            self._engine.energy_rapp.set_intent({
                "target_energy_reduction_pct": intent.energy_target_pct,
                "min_coverage_pct": floor / 100,
            })
            guard.set_intent_constraints(floor, intent.active_hours)
            self.energy = EnergyIntent(tick, intent, floor)
        elif report.valid and kind == "self_healing":
            self._engine.healing_rapp.set_intent({
                "mttr_sla_seconds": intent.mttr_sla_seconds,
                "auto_healing": intent.auto_healing,
            })
            self.healing = HealingIntent(tick, intent)
        return {
            "accepted": report.valid,
            "type": kind,
            "fields": {
                "energy_target_pct": intent.energy_target_pct,
                "coverage_floor_pct": floor,
                "active_hours": intent.active_hours,
                "mttr_sla_seconds": intent.mttr_sla_seconds,
                "auto_healing": intent.auto_healing,
            },
            "fields_in_text": intent.fields_in_text,
            "errors": report.errors,
            "notes": notes,
        }

    def remove(self) -> None:
        """Go back to the limits of the configuration."""
        self._engine.safety_guard.remove_intent_constraints()
        self._engine.energy_rapp.set_intent({})
        self._engine.healing_rapp.set_intent({})
        self.energy = self.healing = None

    def status(self, outages: list) -> dict:
        return {
            "energy_saving": self.energy and self.energy.status(),
            "self_healing": self.healing and self.healing.status(outages),
        }
