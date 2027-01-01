"""
Every A1 policy of the day with its complete chain:
source -> A1 policy -> verdicts of the Safety Guard -> E2 actions.

The chain is read from the logs of the engine after each tick.
"""

from ric.near_rt_ric.e2_client import gnb_number

SOURCES = {"energy": "energy_rapp", "healing": "healing_rapp", "operator": "operator"}
ROW_FIELDS = (
    "index", "tick", "policy_id", "type", "source", "gnbs", "approved", "blocked",
    "risk", "predicted_coverage_pct", "e2_sent", "e2_failed",
)


class PolicyLog:
    """Policies of one day, oldest first."""

    def __init__(self, engine) -> None:
        self._engine = engine
        self.policies: list[dict] = []
        self._seen_checks = self._seen_actions = 0

    def read_new(self, tick: int) -> tuple[list[dict], list[dict]]:
        """Read what the RIC did since the last call.

        Returns:
            The new policies, and the E2 actions that belong to no policy: wake-ups
            by the guard and the end of a power boost.
        """
        engine = self._engine
        checks = engine.safety_guard.get_status()["validation_count"]
        actions = engine.e2_client.action_count
        if (checks, actions) == (self._seen_checks, self._seen_actions):
            return [], []
        new_checks = engine.safety_guard.get_validation_log(checks - self._seen_checks) \
            if checks > self._seen_checks else []
        new_actions = engine.e2_client.get_action_log(actions - self._seen_actions) \
            if actions > self._seen_actions else []
        self._seen_checks, self._seen_actions = checks, actions

        policies = []
        for policy in engine.a1_client.get_tracked_policies(start=len(self.policies)):
            own_checks = [c for c in new_checks if c["policy_id"] == policy.policy_id]
            own_actions = [a for a in new_actions if a["action_id"].startswith(policy.policy_id + "-")]
            new_actions = [a for a in new_actions if a not in own_actions]
            policies.append(self._describe(tick, policy, own_checks, own_actions))
            self.policies.append(policies[-1])
        return policies, new_actions

    def _describe(self, tick: int, policy, checks: list, actions: list) -> dict:
        checks = [
            {
                "gnbs": [gnb_number(c) for c in check["cells"]],
                "request": list(check["cells"].values()),
                "approved": check["approved"],
                "reason": check["reason"].split(": ", 1)[1],
                "risk": check["risk_score"],
                "predicted_coverage_pct": round(check["predicted_coverage_pct"], 2),
                "predicted_power_w": round(check["predicted_energy_watts"]),
            }
            for check in checks
        ]
        parameters = policy.parameters
        return {
            "index": len(self.policies),
            "tick": tick,
            "policy_id": policy.policy_id,
            "type": policy.policy_type.value,
            "source": SOURCES[policy.policy_id.split("-")[0]],
            "gnbs": sorted(policy.target_cell_ids),
            "approved": sum(c["approved"] for c in checks),
            "blocked": sum(not c["approved"] for c in checks),
            "risk": max((c["risk"] for c in checks), default=None),
            "predicted_coverage_pct": min((c["predicted_coverage_pct"] for c in checks), default=None),
            "e2_sent": len(actions),
            "e2_failed": sum(not a["success"] for a in actions),
            # Only in the detail
            "confidence_pct": round(100 * parameters["confidence"], 1) if "confidence" in parameters else None,
            "failed_gnbs": [gnb_number(c) for c in policy.scope.get("failed_cells", {})],
            "anomaly_scores": {
                str(gnb_number(c)): score for c, score in parameters.get("anomaly_scores", {}).items()
            },
            "checks": checks,
            "actions": [
                {
                    "gnb": gnb_number(a["cell_id"]),
                    "parameters": a["parameters"],
                    "success": a["success"],
                    "error": a["error_msg"],
                }
                for a in actions
            ],
        }

    def rows(self, start: int) -> list[dict]:
        """Return the table lines of the policies from a number on."""
        return [{name: p[name] for name in ROW_FIELDS} for p in self.policies[start:]]
