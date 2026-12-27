package com.irdpg.stock;

import org.json.JSONArray;
import org.json.JSONObject;
import java.io.BufferedReader;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.net.HttpURLConnection;
import java.net.URLEncoder;
import java.net.URL;
import java.util.ArrayList;

/** 东方财富证券代码/名称搜索。仅返回沪深北A股代码。 */
public class StockSearchClient {
    public ArrayList<Stock> search(String keyword) throws Exception {
        String q=keyword==null?"":keyword.trim();
        if(q.length()==0) throw new Exception("请输入股票代码或名称");
        ArrayList<Stock> out=new ArrayList<Stock>();
        if(q.matches("\\d{6}")) {
            Stock s=new Stock(q,"代码 "+q);
            new MarketClient().fetch(s);
            out.add(s);
            return out;
        }
        String url="https://push2.eastmoney.com/api/qt/suggest/get?input="+
                URLEncoder.encode(q,"UTF-8")+"&type=14&token=894050c76af8597a853f5b408b759f5d&count=20";
        HttpURLConnection c=(HttpURLConnection)new URL(url).openConnection();
        c.setConnectTimeout(10000); c.setReadTimeout(10000);
        c.setRequestProperty("User-Agent","Mozilla/5.0");
        try {
            int status=c.getResponseCode();
            InputStream in=status>=200&&status<300?c.getInputStream():c.getErrorStream();
            if(in==null) throw new Exception("搜索服务 HTTP "+status);
            BufferedReader br=new BufferedReader(new InputStreamReader(in,"UTF-8"));
            StringBuilder body=new StringBuilder(); String line;
            while((line=br.readLine())!=null) body.append(line);
            br.close();
            JSONObject data=new JSONObject(body.toString()).optJSONObject("data");
            if(data==null) throw new Exception("没有找到匹配股票");
            JSONArray rows=data.optJSONArray("diff");
            if(rows==null) rows=data.optJSONArray("items");
            if(rows==null) throw new Exception("搜索结果格式暂不支持");
            for(int i=0;i<rows.length();i++) {
                JSONObject row=rows.optJSONObject(i); if(row==null) continue;
                String code=row.optString("code",row.optString("Code",""));
                String name=row.optString("name",row.optString("Name",""));
                if(code.matches("\\d{6}") && name.length()>0) out.add(new Stock(code,name));
            }
            if(out.isEmpty()) throw new Exception("没有找到沪深北A股，请尝试输入6位股票代码");
            return out;
        } finally { c.disconnect(); }
    }
}
