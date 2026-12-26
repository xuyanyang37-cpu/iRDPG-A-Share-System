# iRDPG Stock Monitor Android

Java Android app. Quotes use the internet; model inference and SQLite history run locally on the phone.

## First implementation
- Eastmoney quote adapter for a seven-stock watchlist.
- APK assets contains `model_weights.json`; `LocalModel` loads it and performs local softmax classification.
- SQLite stores quote snapshots on device.
- XML screen shows model status, quote results and local history count.
- Foreground service polls approximately every 60 seconds and sends a large-drop alert.

## Critical model disclosure
The packaged `0.1-demo` parameters are demonstration/initialization values, **not trained on real A-share data**. This proves the model-asset loading and on-device inference path only. It is not the iRDPG reinforcement-learning actor and must not be used as a buy/sell signal. The model metadata explicitly sets `is_trained=false`.

To train the small baseline classifier, prepare a time-ordered labeled CSV with columns `change_pct,intraday_range_pct,volume_ratio,label` (0=weak, 1=neutral, 2=strong), then run:
```bash
pip install numpy
python tools/train_baseline.py labeled_quotes.csv app/src/main/assets/model_weights.json
```
Only replace the packaged weights after chronological train/validation/test evaluation and checking for data leakage. This baseline is separate from the paper's iRDPG algorithm.

## Build
Open this folder in Android Studio with JDK 17. GitHub Actions builds a debug APK on pushes.

## Limitations
Eastmoney's endpoint is unofficial and may change, rate-limit, or fail depending on network region. No guarantee of exact one-minute polling: Android background limits, battery management, force-stop, and Android 15 data-sync service time limits can interrupt it. Seven stocks only; no full-market feed, five-level order book, verified main-fund flow, sector rotation, or trading execution. The app is research-only.
