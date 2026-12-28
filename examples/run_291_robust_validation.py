"""Repeated-seed expanding-window OOS validation for the 291-stock iRDPG agent.

Each fold trains only on dates before its validation gap, then evaluates on a
later, untouched test window. Checkpoints are omitted to keep the research
artifact compact; per-run reports and equity/action curves are retained.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np


def make_folds(n_dates, count, min_train=756, validation=126, test=126, step=126):
    candidates = []
    train_end = min_train
    while train_end + validation + test <= n_dates:
        candidates.append({
            "train_end": train_end,
            "validation_start": train_end,
            "validation_end": train_end + validation,
            "test_start": train_end + validation,
            "test_end": train_end + validation + test,
        })
        train_end += step
    if len(candidates) < count:
        raise ValueError(
            f"数据只有 {n_dates} 个交易日，按 train={min_train}/validation={validation}/"
            f"test={test} 无法形成 {count} 个滚动窗口；实际可用 {len(candidates)} 个"
        )
    return candidates[-count:]


def summarize(rows):
    keys = [
        "total_return", "cagr", "annualized_sharpe", "max_drawdown",
        "win_rate", "model_mean_stock_exposure", "model_cash_ratio",
    ]
    result = {"runs": len(rows), "metrics": {}}
    for key in keys:
        values = np.asarray([float(row[key]) for row in rows], dtype=np.float64)
        result["metrics"][key] = {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=0)),
            "min": float(values.min()),
            "max": float(values.max()),
        }
    result["profitable_run_ratio"] = float(
        np.mean([float(row["total_return"]) > 0 for row in rows])
    )
    result["active_run_ratio"] = float(
        np.mean([float(row["model_mean_stock_exposure"]) > 0.05 for row in rows])
    )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--output-dir", default="artifacts/irdpg-robust-validation")
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--hidden-dim", type=int, default=1024)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--min-train", type=int, default=756)
    parser.add_argument("--validation-days", type=int, default=126)
    parser.add_argument("--test-days", type=int, default=126)
    parser.add_argument("--step-days", type=int, default=126)
    args = parser.parse_args()

    data_path = Path(args.data).resolve()
    with np.load(data_path, allow_pickle=True) as panel:
        n_dates = int(panel["features"].shape[0])
        dates = panel["dates"].astype(str)
        n_stocks = int(panel["features"].shape[1])
    if n_stocks != 291:
        raise ValueError(f"要求291只去重股票，实际为{n_stocks}")
    seeds = [int(value.strip()) for value in args.seeds.split(",") if value.strip()]
    if not seeds:
        raise ValueError("至少需要一个随机种子")
    folds = make_folds(
        n_dates, args.folds, args.min_train,
        args.validation_days, args.test_days, args.step_days,
    )

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    train_script = Path(__file__).with_name("train_291_single_stock_irdpg.py")
    rows = []
    for fold_index, fold in enumerate(folds, 1):
        for seed in seeds:
            run_name = f"fold-{fold_index:02d}-seed-{seed}"
            run_dir = output / run_name
            cmd = [
                sys.executable, str(train_script),
                "--data", str(data_path),
                "--output-dir", str(run_dir),
                "--train-end-index", str(fold["train_end"]),
                "--test-start-index", str(fold["test_start"]),
                "--test-end-index", str(fold["test_end"]),
                "--episodes", str(args.episodes),
                "--demo-episodes", "12",
                "--pretrain-updates", "30",
                "--updates-per-episode", "2",
                "--batch-size", "2",
                "--sequence-length", "64",
                "--episode-length", "128",
                "--hidden-dim", str(args.hidden_dim),
                "--num-layers", str(args.num_layers),
                "--seed", str(seed),
                "--device", args.device,
                "--skip-checkpoint",
            ]
            print(json.dumps({
                "event": "run_start", "run": run_name, "seed": seed,
                "fold": fold_index,
                "train": [str(dates[0]), str(dates[fold["train_end"] - 1])],
                "validation": [str(dates[fold["validation_start"]]),
                               str(dates[fold["validation_end"] - 1])],
                "test": [str(dates[fold["test_start"]]),
                         str(dates[fold["test_end"] - 1])],
            }, ensure_ascii=False), flush=True)
            env = os.environ.copy()
            env.setdefault("OMP_NUM_THREADS", "2")
            env.setdefault("MKL_NUM_THREADS", "2")
            subprocess.run(cmd, check=True, env=env)
            report_path = run_dir / "report.json"
            with report_path.open("r", encoding="utf-8") as handle:
                report = json.load(handle)
            oos = report["out_of_sample"]
            row = {
                "run": run_name, "seed": seed, "fold": fold_index,
                "train_end": report["data_period"]["train_end"],
                "validation_start": report["data_period"]["validation_start"],
                "validation_end": report["data_period"]["validation_end"],
                "test_start": report["data_period"]["test_start"],
                "test_end": report["data_period"]["test_end"],
                **oos["iRDPG"],
                "model_mean_stock_exposure": oos["model_mean_stock_exposure"],
                "model_cash_ratio": oos["model_cash_ratio"],
                "model_active_days": oos["model_active_days"],
                "model_switches": oos["model_switches"],
                "model_max_simultaneous_positions": oos["model_max_simultaneous_positions"],
                "critic_update_steps": report["training"]["critic_update_steps"],
                "actor_update_steps": report["training"]["actor_update_steps"],
                "device": report["architecture"]["device"],
            }
            rows.append(row)
            print(json.dumps({"event": "run_complete", **row}, ensure_ascii=False), flush=True)

    summary = {
        "algorithm": "iRDPG",
        "architecture": {"gru_layers": args.num_layers, "gru_hidden_dim": args.hidden_dim},
        "universe_size": n_stocks,
        "seeds": seeds,
        "fold_count": len(folds),
        "runs": rows,
        "aggregate": summarize(rows),
        "limitations": [
            "滚动窗口只代表当前data-v1数据集，成分股回填仍有幸存者偏差",
            "validation区间用于隔离训练和测试，不用于训练或调参",
            "结果为日线研究回测，不代表实盘成交表现",
            "只有跨种子、跨窗口表现稳定后才考虑部署",
        ],
    }
    report_path = output / "robust_validation_report.json"
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    print(json.dumps({
        "event": "all_runs_complete",
        "runs": len(rows),
        "aggregate": summary["aggregate"],
        "report": str(report_path),
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
