#!/usr/bin/env python3
"""Export the completed shared 4-layer single-stock GRU checkpoint to Android ONNX."""
import argparse, json
from pathlib import Path
import torch
from torch import nn

class SharedGRU(nn.Module):
    def __init__(self, feature_dim, hidden, layers):
        super().__init__()
        self.gru = nn.GRU(feature_dim, hidden, layers, batch_first=True,
                          dropout=0.15 if layers > 1 else 0)
        self.trunk = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 128),
                                   nn.GELU(), nn.Dropout(0.15))
        self.buy = nn.Linear(128, 1)
        self.hold = nn.Linear(128, 1)
        self.sell = nn.Linear(128, 1)
        self.horizon = nn.Linear(128, 4)
        self.ret = nn.Linear(128, 1)

    def forward(self, x):
        z, _ = self.gru(x)
        z = self.trunk(z[:, -1])
        return self.buy(z), self.hold(z), self.sell(z), self.horizon(z), self.ret(z)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--manifest", required=True)
    a = p.parse_args()
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    model = SharedGRU(int(ck["feature_dim"]), int(ck["hidden"]), int(ck["layers"]))
    model.load_state_dict(ck["state_dict"])
    model.eval()
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(1, int(ck["seq_len"]), int(ck["feature_dim"]), dtype=torch.float32)
    torch.onnx.export(model, dummy, str(out), input_names=["features"],
                      output_names=["buy_logit", "hold_logit", "sell_logit",
                                    "horizon_logits", "expected_return"],
                      dynamic_axes={"features": {0: "batch"},
                                    "buy_logit": {0: "batch"},
                                    "hold_logit": {0: "batch"},
                                    "sell_logit": {0: "batch"},
                                    "horizon_logits": {0: "batch"},
                                    "expected_return": {0: "batch"}},
                      opset_version=17, do_constant_folding=True)
    manifest = {
        "version": "run2-supervised-gru4-h256",
        "source_run_id": 52156353618,
        "feature_dim": int(ck["feature_dim"]),
        "hidden_dim": int(ck["hidden"]),
        "num_layers": int(ck["layers"]),
        "sequence_length": int(ck["seq_len"]),
        "horizons": [int(x) for x in ck["horizons"]],
        "feature_columns": ["ret1", "ret5", "intraday", "range",
                            "ma5_gap", "ma20_gap", "relative_volume", "turnover_pct"],
        "mean": [float(x) for x in ck["feature_mean"]],
        "scale": [float(x) for x in ck["feature_std"]],
        "symbols": [str(x) for x in ck["symbols"]],
        "warning": "Supervised forward-label model; not policy-gradient iRDPG and not validated for live trading."
    }
    Path(a.manifest).write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(json.dumps({"onnx": str(out), "bytes": out.stat().st_size,
                      "layers": manifest["num_layers"], "hidden": manifest["hidden_dim"],
                      "seq_len": manifest["sequence_length"], "features": manifest["feature_dim"]}))
if __name__ == "__main__":
    main()
