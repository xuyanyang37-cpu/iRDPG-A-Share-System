# iRDPG Stock Monitor Android

Android Studio project for a fully on-device analysis client. Java + Android SDK; market quotes require internet, while analysis and notifications run locally.

## Build

Open `android-monitor/` in Android Studio (JDK 17, Android Gradle Plugin 8.7.3), or run:

```bash
gradle assembleDebug
```

The GitHub Actions workflow builds a debug APK on push and uploads it as `iRDPG-StockMonitor-debug`.

## First version scope

- Watchlist: 002600, 002642, 002017, 603178, 002724, 002583, 000525.
- Eastmoney quote endpoint adapter (unofficial public endpoint; availability and terms may change).
- Local transparent rule-based alerts and foreground monitoring service.
- ONNX Runtime Android dependency is included for future locally packaged trained models.

## Important model status

This commit does **not** contain trained ONNX weights and does not claim to be a trained iRDPG model. `DecisionEngine` is an explainable baseline rule engine. A real iRDPG actor requires training, validation, feature normalization metadata, and export of verified weights before it can be used for inference.

## Android background limits

The app requests a foreground data-sync service and displays an ongoing notification. Android/OEM battery management, network restrictions, force-stop, and reboot behavior can still interrupt monitoring. Configure battery usage to unrestricted and allow notifications/autostart where supported. This version does not guarantee exact 60-second polling under all conditions.

## Safety

Signals are research alerts, not personalized investment advice or automatic orders. Validate data quality, trading calendar, corporate actions, and out-of-sample performance before relying on any signal.
