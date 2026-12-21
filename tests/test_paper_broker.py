from src.irdpg.trading.paper_broker import PaperBroker


def test_paper_broker_writes_local_order(tmp_path):
    broker = PaperBroker(tmp_path / "orders.jsonl")
    order = broker.submit("000001.SZ", "BUY", 100, 12.34)
    assert order.status == "PAPER_ACCEPTED"
    assert len(broker.list_orders()) == 1
