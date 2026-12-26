package com.irdpg.stock;

import org.json.JSONArray;
import org.json.JSONObject;
import java.io.BufferedReader;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.IOException;
import java.net.HttpURLConnection;
import java.net.URL;
import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.TimeZone;

/** 直接读取东方财富历史分钟 K 线；网络中断时有限重试，不伪造缺失周期。 */
public class EastmoneyMinuteClient {
    private static final int MAX_ATTEMPTS = 3;

    public List<MinuteBar> fetch(String code, int period) throws Exception {
        String market = (code.startsWith("6") || code.startsWith("9")) ? "1" : "0";
        String fields1 = "f1,f2,f3,f4,f5,f6";
        String fields2 = "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61";
        String query = "secid=" + market + "." + code
                + "&fields1=" + fields1 + "&fields2=" + fields2
                + "&klt=" + period + "&fqt=0&beg=20260101&end=20500101&lmt=10000"
                + "&ut=fa5fd1943c7b386f172d6893dbfba10b";
        URL url = new URL("https://push2his.eastmoney.com/api/qt/stock/kline/get?" + query);

        IOException lastIo = null;
        for (int attempt = 1; attempt <= MAX_ATTEMPTS; attempt++) {
            HttpURLConnection connection = null;
            try {
                connection = (HttpURLConnection) url.openConnection();
                connection.setRequestMethod("GET");
                connection.setConnectTimeout(12000);
                connection.setReadTimeout(25000);
                connection.setUseCaches(false);
                connection.setInstanceFollowRedirects(true);
                connection.setRequestProperty("User-Agent",
                        "Mozilla/5.0 (Linux; Android 10) AppleWebKit/537.36 Chrome/120 Mobile Safari/537.36");
                connection.setRequestProperty("Referer", "https://quote.eastmoney.com/");
                connection.setRequestProperty("Accept", "application/json,text/plain,*/*");
                connection.setRequestProperty("Accept-Encoding", "identity");
                // 避免复用已被服务端关闭的 keep-alive 连接而出现 unexpected end of stream。
                connection.setRequestProperty("Connection", "close");

                int status = connection.getResponseCode();
                InputStream stream = (status >= 200 && status < 300)
                        ? connection.getInputStream() : connection.getErrorStream();
                if (stream == null) {
                    throw new IOException("行情 HTTP " + status + "，响应内容为空");
                }

                StringBuilder body = new StringBuilder();
                BufferedReader reader = new BufferedReader(new InputStreamReader(stream, "UTF-8"));
                try {
                    String line;
                    while ((line = reader.readLine()) != null) {
                        body.append(line);
                    }
                } finally {
                    try { reader.close(); } catch (Exception ignored) { }
                }

                if (status < 200 || status >= 300) {
                    throw new IOException("行情 HTTP " + status + "：" + body.toString());
                }

                JSONObject root = new JSONObject(body.toString());
                JSONObject data = root.optJSONObject("data");
                if (data == null) {
                    throw new Exception(period + "分钟行情无数据，接口响应：" + body.toString());
                }
                JSONArray rows = data.optJSONArray("klines");
                if (rows == null || rows.length() == 0) {
                    throw new Exception(period + "分钟 K 线为空");
                }

                ArrayList<MinuteBar> result = new ArrayList<MinuteBar>();
                SimpleDateFormat fmt = new SimpleDateFormat("yyyy-MM-dd HH:mm", Locale.US);
                fmt.setTimeZone(TimeZone.getTimeZone("Asia/Shanghai"));
                for (int i = 0; i < rows.length(); i++) {
                    String[] values = rows.getString(i).split(",", -1);
                    if (values.length < 6) continue;
                    try {
                        long timestamp = fmt.parse(values[0]).getTime();
                        double open = Double.parseDouble(values[1]);
                        double close = Double.parseDouble(values[2]);
                        double high = Double.parseDouble(values[3]);
                        double low = Double.parseDouble(values[4]);
                        double volume = Double.parseDouble(values[5]);
                        if (open > 0 && close > 0 && high > 0 && low > 0) {
                            result.add(new MinuteBar(timestamp, open, close, high, low, volume));
                        }
                    } catch (Exception ignored) {
                        // 跳过格式异常的单根 K 线，不影响其他有效数据。
                    }
                }
                if (result.size() < 20) {
                    throw new Exception(period + "分钟有效历史数据不足：" + result.size());
                }
                return result;
            } catch (IOException e) {
                lastIo = e;
                if (attempt >= MAX_ATTEMPTS) break;
                try {
                    Thread.sleep(700L * attempt);
                } catch (InterruptedException interrupted) {
                    Thread.currentThread().interrupt();
                    throw new IOException("行情请求重试被中断", interrupted);
                }
            } finally {
                if (connection != null) connection.disconnect();
            }
        }
        throw new IOException(period + "分钟行情请求失败，已重试" + MAX_ATTEMPTS
                + "次：" + (lastIo == null ? "未知网络错误" : lastIo.getMessage()), lastIo);
    }
}