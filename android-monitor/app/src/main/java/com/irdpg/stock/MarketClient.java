package com.irdpg.stock;

import org.json.JSONObject;
import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.net.HttpURLConnection;
import java.net.URL;

public class MarketClient {
    public Stock fetch(Stock stock) throws Exception {
        String market = stock.code.startsWith("6") ? "1" : "0";
        String fields = "f43,f44,f45,f46,f47,f48,f50,f57,f58,f60,f169,f170";
        String address = "https://push2.eastmoney.com/api/qt/stock/get?secid=" + market + "." + stock.code + "&fields=" + fields;
        HttpURLConnection c = (HttpURLConnection) new URL(address).openConnection();
        c.setRequestMethod("GET");
        c.setConnectTimeout(8000);
        c.setReadTimeout(8000);
        c.setRequestProperty("User-Agent", "Mozilla/5.0 Android iRDPGStockMonitor/1.0");
        try {
            BufferedReader br = new BufferedReader(new InputStreamReader(c.getInputStream(), "UTF-8"));
            StringBuilder sb = new StringBuilder();
            String line;
            while ((line = br.readLine()) != null) sb.append(line);
            JSONObject root = new JSONObject(sb.toString());
            JSONObject d = root.optJSONObject("data");
            if (d == null) throw new Exception("行情接口没有返回数据");
            double p = d.optDouble("f43", 0) / 100.0;
            double prev = d.optDouble("f60", 0) / 100.0;
            if (p <= 0 || prev <= 0) throw new Exception("行情字段无效");
            stock.price = p;
            stock.previousClose = prev;
            stock.changePct = (p - prev) / prev * 100.0;
            stock.volume = d.optDouble("f47", 0);
            return stock;
        } finally { c.disconnect(); }
    }
}
