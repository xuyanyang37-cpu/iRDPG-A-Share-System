# iRDPG Stock Monitor Android

Java Android application. The APK build workflow packages the selected trained GRU4 multi-asset Actor as ONNX and runs inference locally with ONNX Runtime.

## Version 1.0.2

- GRU4 / hidden size 512 multi-asset Actor (100 stock actions + cash) is packaged by the Android GitHub Actions workflow from the pinned training artifact.
- `PortfolioObservationBuilder` assembles the manifest observation layout: normalized features for each of the 100 symbols in manifest order, actual asset weights, cash weight, log equity relative to initial equity, and previous daily return.
- `PortfolioExecutionPolicy` converts the Actor's 100 stock weights into a maximum-three-position target. It does **not** redistribute discarded weights to the remaining stocks; discarded allocation is moved to cash. It rounds target buys down to 100-share lots and reports existing holdings outside the top three as exits.
- `LocalModel.inferTopThree(...)` connects the observation builder, the packaged ONNX Actor, and the three-position execution policy. It only creates target suggestions; it never sends broker orders.
- JUnit tests cover the 903-dimensional observation layout, top-three cash handling, lot rounding, exits, and invalid input rejection.

## Critical input and deployment boundary

The model expects 100 synchronized feature rows in the exact symbol order and feature-column order used during training. The manifest now fixes the exact eight training columns in order: `ret1, ret5, intraday, range, ma5_gap, ma20_gap, relative_volume, turnover_pct`; it also records training-split mean/std normalization and clipping to [-10, 10]. A verified Android-side daily OHLCV history pipeline is not yet connected to the UI. The existing seven-stock quote screen and the separate minute-feature builder are **not** valid substitutes for the 100-asset daily feature panel.

Therefore version 1.0.2 is an adapter and integration milestone, not a live signal release. The current screen must continue to withhold buy/sell signals until a point-in-time, correctly ordered daily feature pipeline and account-state source are connected and validated against the training preprocessing. Never pass one stock's quote or the 47-dimensional minute feature vector into the 903-dimensional GRU4 model.

The previous `0.1-demo` softmax classifier is not the deployed iRDPG Actor and must not be used as a fallback. The app is research-only; no real broker connection or order execution is implemented.

## Account and order constraints

The adapter accepts current equity, initial equity, actual weights, cash weight, prices, and share counts as inputs. The caller can pass a 30,000 CNY account, but the current UI does not yet provide account setup or holdings synchronization. Estimated target values exclude commissions, stamp duty, transfer fees, slippage, liquidity, limit-up/down execution restrictions, and partial fills. A-share buy quantities use 100-share lots in this adapter. This is not a broker-ready order plan.

## Build and tests

Open this folder in Android Studio with JDK 17. GitHub Actions builds a debug APK on pushes.

Run:
```bash
gradle testDebugUnitTest
gradle assembleDebug
```

Eastmoney quote endpoints are unofficial and may change, rate-limit, or fail depending on network region. Android background scheduling can be interrupted by OS battery and foreground-service limits. The seven-stock quote screen is still only a watchlist, not a full-market feed, and does not provide five-level order book, verified main-fund flow, or sector rotation.
