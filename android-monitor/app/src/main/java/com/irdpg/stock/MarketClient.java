package com.irdpg.stock;

import org.json.JSONObject;
import org.json.JSONArray;
import java.io.BufferedReader;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.net.HttpURLConnection;
import java.net.URL;
import java.util.ArrayList;
import java.util.List;

/** 东方财富日K数据；特征列顺序与训练清单一致。 */
public class MarketClient {
    public Stock fetch(Stock stock) throws Exception {
        String market=stock.code.startsWith("6")?"1":"0";
        String fields="f43,f44,f45,f47,f57,f58,f60,f169,f170";
        String address="https://push2.eastmoney.com/api/qt/stock/get?secid="+market+"."+stock.code+"&fields="+fields;
        JSONObject d=getJson(address).optJSONObject("data");
        if(d==null) throw new Exception("行情接口无数据");
        double p=d.optDouble("f43",0)/100.0, prev=d.optDouble("f60",0)/100.0;
        if(p<=0 || prev<=0) throw new Exception("行情价格无效");
        stock.price=p; stock.previousClose=prev; stock.changePct=(p-prev)/prev*100.0;
        stock.high=d.optDouble("f44",0)/100.0; stock.low=d.optDouble("f45",0)/100.0;
        stock.volume=d.optDouble("f47",0); return stock;
    }

    /** 返回最近30个已完成日K的8维特征，不足数据时明确报错。 */
    public float[][] fetchDailyFeatures(Stock stock) throws Exception {
        String market=stock.code.startsWith("6")?"1":"0";
        String url="https://push2his.eastmoney.com/api/qt/stock/kline/get?secid="+market+"."+stock.code+
            "&klt=101&fqt=1&lmt=90&end=20500101&fields1=f1,f2,f3,f4,f5,f6&fields2=f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61";
        JSONObject root=getJson(url); JSONObject data=root.optJSONObject("data");
        if(data==null) throw new Exception("日K接口无数据");
        JSONArray rows=data.optJSONArray("klines");
        if(rows==null || rows.length()<50) throw new Exception("日K历史不足50根，暂不能推理");
        List<double[]> bars=new ArrayList<double[]>();
        for(int i=0;i<rows.length();i++) {
            String[] v=rows.getString(i).split(",");
            if(v.length<11) continue;
            try {
                bars.add(new double[]{Double.parseDouble(v[1]),Double.parseDouble(v[2]),
                    Double.parseDouble(v[3]),Double.parseDouble(v[4]),Double.parseDouble(v[5]),
                    Double.parseDouble(v[10])});
            } catch(Exception ignored) {}
        }
        if(bars.size()<50) throw new Exception("有效日K不足50根");
        float[][] out=new float[30][8]; int start=bars.size()-30;
        for(int t=0;t<30;t++) {
            int i=start+t; double[] b=bars.get(i); double close=b[1], open=b[0], high=b[2], low=b[3], vol=b[4], turnover=b[5];
            if(close<=0 || open<=0) throw new Exception("日K价格无效");
            double prev=bars.get(i-1)[1], prev5=bars.get(i-5)[1];
            double ma5=0,ma20=0,vol20=0;
            for(int j=i-4;j<=i;j++) ma5+=bars.get(j)[1];
            for(int j=i-19;j<=i;j++) { ma20+=bars.get(j)[1]; vol20+=bars.get(j)[4]; }
            ma5/=5.0; ma20/=20.0; vol20/=20.0;
            out[t][0]=(float)(close/prev-1.0);
            out[t][1]=(float)(close/prev5-1.0);
            out[t][2]=(float)((close-open)/open);
            out[t][3]=(float)((high-low)/close);
            out[t][4]=(float)(close/ma5-1.0);
            out[t][5]=(float)(close/ma20-1.0);
            out[t][6]=(float)(vol20>0?vol/vol20-1.0:0.0);
            out[t][7]=(float)turnover;
        }
        return out;
    }

    private JSONObject getJson(String address) throws Exception {
        HttpURLConnection c=(HttpURLConnection)new URL(address).openConnection();
        c.setRequestMethod("GET"); c.setConnectTimeout(12000); c.setReadTimeout(12000);
        c.setRequestProperty("User-Agent","Mozilla/5.0 Android iRDPG");
        try {
            int status=c.getResponseCode(); InputStream s=status>=200&&status<300?c.getInputStream():c.getErrorStream();
            if(s==null) throw new Exception("HTTP "+status);
            BufferedReader br=new BufferedReader(new InputStreamReader(s,"UTF-8"));
            StringBuilder b=new StringBuilder(); String line; while((line=br.readLine())!=null)b.append(line); br.close();
            if(status<200||status>=300) throw new Exception("行情HTTP "+status);
            return new JSONObject(b.toString());
        } finally { c.disconnect(); }
    }
}
