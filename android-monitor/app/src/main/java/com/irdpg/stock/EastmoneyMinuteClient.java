package com.irdpg.stock;

import org.json.JSONArray;
import org.json.JSONObject;
import java.io.BufferedReader;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.net.HttpURLConnection;
import java.net.URL;
import java.net.URLEncoder;
import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.TimeZone;

/** 直接读取东方财富历史分钟 K 线；不伪造缺失周期。 */
public class EastmoneyMinuteClient {
    public List<MinuteBar> fetch(String code,int period) throws Exception {
        String market=(code.startsWith("6") || code.startsWith("9"))?"1":"0";
        String fields1="f1,f2,f3,f4,f5,f6";
        String fields2="f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61";
        String query="secid="+market+"."+code+
                "&fields1="+fields1+"&fields2="+fields2+
                "&klt="+period+"&fqt=0&beg=20260101&end=20500101&lmt=10000"+
                "&ut=fa5fd1943c7b386f172d6893dbfba10b";
        URL url=new URL("https://push2his.eastmoney.com/api/qt/stock/kline/get?"+query);
        HttpURLConnection c=(HttpURLConnection)url.openConnection();
        c.setRequestMethod("GET"); c.setConnectTimeout(15000); c.setReadTimeout(20000);
        c.setRequestProperty("User-Agent","Mozilla/5.0 (Linux; Android 10) AppleWebKit/537.36 Chrome/120 Mobile Safari/537.36");
        c.setRequestProperty("Referer","https://quote.eastmoney.com/");
        try {
            int status=c.getResponseCode();
            InputStream stream=(status>=200 && status<300)?c.getInputStream():c.getErrorStream();
            if(stream==null) throw new Exception("行情 HTTP "+status);
            BufferedReader br=new BufferedReader(new InputStreamReader(stream,"UTF-8"));
            StringBuilder sb=new StringBuilder(); String line;
            while((line=br.readLine())!=null) sb.append(line);
            br.close();
            if(status<200 || status>=300) throw new Exception("行情 HTTP "+status);
            JSONObject root=new JSONObject(sb.toString());
            JSONObject data=root.optJSONObject("data");
            if(data==null) throw new Exception(period+"分钟行情无数据");
            JSONArray rows=data.optJSONArray("klines");
            if(rows==null || rows.length()==0) throw new Exception(period+"分钟 K 线为空");
            ArrayList<MinuteBar> result=new ArrayList<MinuteBar>();
            SimpleDateFormat fmt=new SimpleDateFormat("yyyy-MM-dd HH:mm",Locale.US);
            fmt.setTimeZone(TimeZone.getTimeZone("Asia/Shanghai"));
            for(int i=0;i<rows.length();i++) {
                String[] v=rows.getString(i).split(",",-1);
                if(v.length<6) continue;
                try {
                    long ts=fmt.parse(v[0]).getTime();
                    double open=Double.parseDouble(v[1]);
                    double close=Double.parseDouble(v[2]);
                    double high=Double.parseDouble(v[3]);
                    double low=Double.parseDouble(v[4]);
                    double volume=Double.parseDouble(v[5]);
                    if(open>0 && close>0 && high>0 && low>0)
                        result.add(new MinuteBar(ts,open,close,high,low,volume));
                } catch(Exception ignored) { }
            }
            if(result.size()<20) throw new Exception(period+"分钟有效历史数据不足："+result.size());
            return result;
        } finally { c.disconnect(); }
    }
}