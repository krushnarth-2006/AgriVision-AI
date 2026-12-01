"""Compatibility entry point for the retired, unsafe legacy trainer.

The former implementation could train and register a model without the
current evidence and authorization gates. Keep this module path available for
old callers, but make it read-only and direct all decisions through the
current retraining safety plan.
"""

import json
from pathlib import Path

from mlops.retraining.workflow import dry_run as _safety_plan


ROOT = Path(__file__).resolve().parents[2]


def run_retraining(dry_run: bool = False, epochs_override: int | None = None) -> dict:
    """Return the gate decision; this compatibility function never trains."""
    result = _safety_plan()
    result.update({"training_performed": False, "registry_changed": False})
    return result


if __name__ == "__main__":
    result = run_retraining()
    plan_path = ROOT / "mlops/retraining/retraining_plan.json"
    plan_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
