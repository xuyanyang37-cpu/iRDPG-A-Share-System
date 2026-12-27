package com.irdpg.stock;

import org.json.JSONObject;
import java.io.BufferedReader;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.net.HttpURLConnection;
import java.net.URL;

public class MarketClient {
    public Stock fetch(Stock stock) throws Exception {
        String market = stock.code.startsWith("6") ? "1" : "0";
        String fields = "f43,f44,f45,f46,f47,f48,f50,f57,f58,f60,f169,f170";
        String address = "https://push2.eastmoney.com/api/qt/stock/get?secid=" + market + "." + stock.code + "&fields=" + fields;
        HttpURLConnection c = (HttpURLConnection) new URL(address).openConnection();
        c.setRequestMethod("GET"); c.setConnectTimeout(10000); c.setReadTimeout(10000);
        c.setRequestProperty("User-Agent", "Mozilla/5.0 (Linux; Android 10) AppleWebKit/537.36 Chrome/120 Mobile Safari/537.36");
        c.setRequestProperty("Accept", "application/json,text/plain,*/*");
        try {
            int status = c.getResponseCode();
            InputStream stream = status >= 200 && status < 300 ? c.getInputStream() : c.getErrorStream();
            if (stream == null) throw new Exception("HTTP " + status);
            BufferedReader br = new BufferedReader(new InputStreamReader(stream, "UTF-8"));
            StringBuilder sb = new StringBuilder(); String line;
            while ((line = br.readLine()) != null) sb.append(line);
            br.close();
            if (status < 200 || status >= 300) throw new Exception("行情服务器 HTTP " + status);
            JSONObject root = new JSONObject(sb.toString());
            JSONObject d = root.optJSONObject("data");
            if (d == null) throw new Exception("接口无数据，可能停牌、代码不支持或被限流");
            double p=d.optDouble("f43",0)/100.0, prev=d.optDouble("f60",0)/100.0;
            if(p<=0 || prev<=0) throw new Exception("行情价格字段无效");
            stock.name=d.optString("f58",stock.name);\n            stock.price=p; stock.previousClose=prev;
            stock.changePct=(p-prev)/prev*100.0;
            stock.high=d.optDouble("f44",0)/100.0; stock.low=d.optDouble("f45",0)/100.0;
            stock.volume=d.optDouble("f47",0);
            return stock;
        } finally { c.disconnect(); }
    }
}