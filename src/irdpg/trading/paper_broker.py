from dataclasses import dataclass, asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import uuid


@dataclass
class PaperOrder:
    order_id: str
    symbol: str
    side: str
    quantity: int
    reference_price: float
    status: str
    created_at: str


class PaperBroker:
    """Local paper broker. It never sends orders to an exchange or brokerage."""

    def __init__(self, ledger_path="artifacts/paper_orders.jsonl"):
        self.path = Path(ledger_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def submit(self, symbol, side, quantity, reference_price):
        side = str(side).upper()
        quantity = int(quantity)
        price = float(reference_price)
        if side not in {"BUY", "SELL"}:
            raise ValueError("side 只能是 BUY 或 SELL")
        if quantity <= 0 or price <= 0:
            raise ValueError("数量和参考价格必须大于 0")
        order = PaperOrder(
            order_id=str(uuid.uuid4()), symbol=str(symbol), side=side,
            quantity=quantity, reference_price=price, status="PAPER_ACCEPTED",
            created_at=datetime.now(timezone.utc).isoformat()
        )
        with self.path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(asdict(order), ensure_ascii=False) + "\n")
        return order

    def list_orders(self):
        if not self.path.exists():
            return []
        return [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines()
                if line.strip()]
