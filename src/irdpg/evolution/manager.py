from dataclasses import dataclass, asdict
import json
from pathlib import Path


@dataclass
class Evaluation:
    model_id: str
    total_return: float
    max_drawdown: float
    sharpe: float
    turnover: float
    passed_stress: bool


class EvolutionManager:
    """Conservative promotion gate; never deploys a model to a live broker."""

    def __init__(self, registry_path="artifacts/model_registry.json",
                 max_drawdown=-0.15, min_sharpe=0.0):
        self.path = Path(registry_path)
        self.max_drawdown = float(max_drawdown)
        self.min_sharpe = float(min_sharpe)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            self.state = json.loads(self.path.read_text(encoding="utf-8"))
        else:
            self.state = {"champion": None, "candidates": []}

    def evaluate(self, result: Evaluation):
        passed = (
            result.passed_stress
            and result.max_drawdown >= self.max_drawdown
            and result.sharpe >= self.min_sharpe
        )
        record = asdict(result)
        record["passed_gate"] = bool(passed)
        self.state["candidates"].append(record)
        champion = self.state.get("champion")
        if passed and (champion is None or
                       result.sharpe > champion.get("sharpe", float("-inf"))):
            self.state["champion"] = record
            record["promoted"] = True
        else:
            record["promoted"] = False
        self._save()
        return record

    def _save(self):
        temp = self.path.with_suffix(".tmp")
        temp.write_text(json.dumps(self.state, ensure_ascii=False, indent=2), encoding="utf-8")
        temp.replace(self.path)

    def rollback_target(self):
        """Return the last champion metadata; deployment remains an external approval."""
        return self.state.get("champion")
