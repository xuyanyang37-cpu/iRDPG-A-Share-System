# AaronKFC iRDPG -> A-share port status

Reference implementation: https://github.com/AaronKFC/iRDPG-for-Quantitative-Trading-on-Stock-Index-Futures

The reference repository is MIT-licensed. This project adapts its research method to A-shares; it does not claim that a futures model can be used unchanged for cash equities.

## Reference algorithm components

| Reference component | Current A-share project status |
|---|---|
| GRU/LSTM recurrent encoder | A recurrent implementation exists, but its network topology is not yet a faithful port of the reference shared RNN encoder. |
| Actor MLP (128 -> 256 -> 64 -> 32 -> 2) | Current actor topology differs; needs reference-compatible port and parity tests. |
| Critic with separate state/action projections | Current critic topology differs; needs reference-compatible port and parity tests. |
| Target RNN / Actor / Critic | Target networks exist in the current implementation; exact reference update protocol still needs verification. |
| Ornstein-Uhlenbeck exploration | Implemented in adapted form; action-noise parity is not yet established. |
| Episodic replay / PER | Episode-prioritized replay exists, but it is not yet the reference segment-tree PER implementation or sampling protocol. |
| Dual Thrust demonstrations | A-share long/cash adaptation is present. The 5-minute equivalent lookback is 48 bars (one 240-minute session). |
| Prophetic hindsight expert | The original daily turning-point label logic is now ported using session OPEN extrema; futures short regimes map to A-share cash. These labels are training-only. |
| Behavior Cloning / Q-filter | Present in the adapted trainer; exact loss masks and Q-filter comparison still require parity tests against the reference. |
| Differential Sharpe reward | Present as an adapted reward implementation; numerical parity still needs a dedicated test. |
| IF/IC futures execution environment | Replaced by a single-stock A-share research simulator; this is intentionally not the futures environment. |
| Evaluator / train-test protocol | OOS reporting exists, but the original dataset and experiment protocol are not reproduced. |

## A-share constraints

- Long-only stock/cash actions; no futures shorting or leverage.
- T+1 sellability, 100-share board lots, suspension and limit-up/limit-down lock masks.
- Commission, minimum commission, transfer fee, stamp duty and slippage are explicit simulator parameters.
- The current intraday simulator is a research approximation, not an exchange matching engine.
- Prophetic labels use the completed session path. They must never be supplied to live observations or test-time inference.
- Minute data availability varies by period/provider. Missing higher-timeframe history is represented with availability masks; missing data must not be fabricated.

## Training and Android release gates

Do not mark the model as trained or the APK as iRDPG-enabled until all of these are true:

1. The reference-compatible network and update protocol pass component-level parity tests.
2. 002600 source data are downloaded or supplied, timestamp-aligned and validated; the exact returned date ranges and row counts are recorded.
3. Training completes and saves checkpoint, normalization, ONNX actor and a dated out-of-sample report.
4. ONNX output matches PyTorch output within a documented tolerance, including recurrent hidden-state carry/reset.
5. The Android app loads that ONNX file and actually invokes it with the same feature order, normalization, account state and previous action used during training.
6. APK build succeeds and the app reports the model version and inference status.

A successful Python unit-test workflow alone does not satisfy these release gates. A GitHub commit or an APK containing model files does not prove that the model was trained or invoked on-device.
