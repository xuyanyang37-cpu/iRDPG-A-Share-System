#!/usr/bin/env python3
"""Export the selected 4-layer multi-stock iRDPG checkpoint for Android ONNX Runtime."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
import onnx
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.irdpg.rl.irdpg_agent import IRDPGAgent, IRDPGConfig


class AndroidActor(torch.nn.Module):
    def __init__(self, agent):
        super().__init__()
        self.rnn = agent.rnn
        self.actor = agent.actor

    def forward(self, observation, hidden_in):
        _, hidden_out = self.rnn(observation, hidden_in)
        actions = self.actor(hidden_out[-1])
        return actions, hidden_out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--report", required=True)
    p.add_argument("--normalization", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--checkpoint-label", default="fold3_seed42")
    a = p.parse_args()

    checkpoint = Path(a.checkpoint)
    report_path = Path(a.report)
    norm_path = Path(a.normalization)
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg_data = dict(state["config"])
    cfg_data["device"] = "cpu"
    cfg = IRDPGConfig(**cfg_data)
    agent = IRDPGAgent(cfg)
    agent.load(str(checkpoint))
    agent.eval()

    report = json.loads(report_path.read_text(encoding="utf-8"))
    norm = np.load(norm_path, allow_pickle=False)
    mean = np.asarray(norm["mean"], dtype=np.float32)
    scale = np.asarray(norm["scale"], dtype=np.float32)
    symbols = [str(x) for x in report["symbols"]]

    if cfg.num_layers != 4 or cfg.hidden_dim != 512:
        raise RuntimeError(f"Expected 4-layer GRU/512 hidden, got {cfg.num_layers}/{cfg.hidden_dim}")
    if cfg.action_dim != len(symbols) + 1:
        raise RuntimeError(f"Actor action_dim {cfg.action_dim} != symbols+cash {len(symbols)+1}")
    if cfg.obs_dim != len(symbols) * (len(mean) + 1) + 3:
        raise RuntimeError(
            f"Unexpected observation layout: obs_dim={cfg.obs_dim}, "
            f"assets={len(symbols)}, features={len(mean)}"
        )
    if len(scale) != len(mean) or not np.isfinite(mean).all() or not np.isfinite(scale).all():
        raise RuntimeError("Invalid normalization arrays")
    if (scale <= 0).any():
        raise RuntimeError("Normalization scale must be positive")

    wrapper = AndroidActor(agent).eval()
    observation = torch.zeros((1, 1, cfg.obs_dim), dtype=torch.float32)
    hidden = torch.zeros((cfg.num_layers, 1, cfg.hidden_dim), dtype=torch.float32)
    onnx_path = out / "irdpg_actor.onnx"
    with torch.no_grad():
        expected_actions, expected_hidden = wrapper(observation, hidden)
        torch.onnx.export(
            wrapper, (observation, hidden), str(onnx_path),
            input_names=["observation", "hidden_in"],
            output_names=["actions", "hidden_out"],
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )

    model = onnx.load(str(onnx_path))
    onnx.checker.check_model(model)
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    actual_actions, actual_hidden = session.run(
        ["actions", "hidden_out"],
        {"observation": observation.numpy(), "hidden_in": hidden.numpy()},
    )
    action_error = float(np.max(np.abs(actual_actions - expected_actions.numpy())))
    hidden_error = float(np.max(np.abs(actual_hidden - expected_hidden.numpy())))
    if action_error > 1e-4 or hidden_error > 1e-4:
        raise RuntimeError(f"PyTorch/ONNX parity failed: action={action_error}, hidden={hidden_error}")
    if actual_actions.shape != (1, cfg.action_dim):
        raise RuntimeError(f"Bad ONNX action output shape: {actual_actions.shape}")
    if not np.isfinite(actual_actions).all() or abs(float(actual_actions.sum()) - 1.0) > 1e-4:
        raise RuntimeError("Actor output is not a finite normalized portfolio")

    np.savez_compressed(out / "feature_normalization.npz", mean=mean, scale=scale)
    (out / "normalization.json").write_text(
        json.dumps({"mean": mean.tolist(), "scale": scale.tolist()}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    metrics = report["iRDPG"]
    manifest = {
        "version": "1.0.2-gru4-multistock",
        "feature_columns": ["ret1", "ret5", "intraday", "range", "ma5_gap", "ma20_gap", "relative_volume", "turnover_pct"],
        "feature_normalization": "training-split mean/std; clip normalized values to [-10, 10]",
        "algorithm": report.get("algorithm", "iRDPG multi-asset portfolio research"),
        "architecture": "GRU",
        "num_layers": cfg.num_layers,
        "hidden_dim": cfg.hidden_dim,
        "obs_dim": cfg.obs_dim,
        "action_dim": cfg.action_dim,
        "sequence_length": 1,
        "feature_count_per_asset": int(len(mean)),
        "num_assets": len(symbols),
        "symbols": symbols,
        "observation_layout": [
            "flattened_asset_features_in_symbols_order",
            "actual_asset_weights_in_symbols_order",
            "cash_weight",
            "log_equity_vs_initial",
            "previous_daily_return",
        ],
        "action_layout": "target portfolio weights in symbols order; final element is cash",
        "checkpoint_label": a.checkpoint_label,
        "training_window": {
            "train_start": report["train_start"],
            "train_end": report["train_end"],
            "test_start": report["test_start"],
            "test_end": report["test_end"],
        },
        "oos_metrics": metrics,
        "executed_portfolio_metrics": report["executed_portfolio_metrics"],
        "limitations": report.get("limitations", []),
        "deployment_status": "research_only_no_live_signal_until_100_asset_feature_pipeline_is_connected",
        "onnx_parity": {
            "max_action_abs_error": action_error,
            "max_hidden_abs_error": hidden_error,
            "opset": 17,
        },
    }
    (out / "model_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({
        "onnx": str(onnx_path),
        "obs_dim": cfg.obs_dim,
        "action_dim": cfg.action_dim,
        "assets": len(symbols),
        "layers": cfg.num_layers,
        "hidden_dim": cfg.hidden_dim,
        "action_parity_error": action_error,
        "hidden_parity_error": hidden_error,
        "oos_cagr": metrics.get("cagr"),
        "oos_max_drawdown": metrics.get("max_drawdown"),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
