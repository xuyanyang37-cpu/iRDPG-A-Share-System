# A股强势选股 Android（Java）
包名：com.qxjh.strongpicker；版本：1.0.0；最低 Android 6.0（API 23）。

## 当前首版
- Java 原生 Android UI，无第三方运行库。
- 东方财富公开行情快照接口，异步请求。
- 10只观察股票池、个股代码查询、手动刷新。
- 显示价格、涨跌幅、最高/最低价、快照观察分和网络异常。
- Java 匿名内部类回调，不使用 lambda。

## 重要边界
这是一版行情接入验证工程，不是已训练AI，也不是全市场扫描。当前快照接口不能单独提供完整历史日K、近20日涨停序列、MA5/10/20、200日高点和板块强度，因此首版不伪造这些指标。后续需增加历史K线及涨停/行业数据源，再实现完整策略评分。

## 构建
`gradle assembleDebug`
APK：`app/build/outputs/apk/debug/app-debug.apk`
