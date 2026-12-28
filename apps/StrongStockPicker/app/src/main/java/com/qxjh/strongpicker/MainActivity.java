package com.qxjh.strongpicker;

import android.app.Activity;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.graphics.Color;
import android.graphics.Typeface;
import android.view.View;
import android.widget.Button;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;
import org.json.JSONObject;
import java.net.HttpURLConnection;
import java.net.URL;
import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.Locale;

/** 首版规则评分器：只展示接口真实返回的数据，不用模拟行情。 */
public class MainActivity extends Activity {
    private LinearLayout root, list;
    private TextView status;
    private EditText codeInput;
    private final Handler handler = new Handler(Looper.getMainLooper());
    private final ArrayList<Stock> stocks = new ArrayList<Stock>();

    @Override public void onCreate(Bundle b) {
        super.onCreate(b);
        buildUi();
        loadMarket();
    }
    private int dp(float v) { return (int)(v * getResources().getDisplayMetrics().density + 0.5f); }
    private TextView text(String s, int size, int color) {
        TextView t = new TextView(this); t.setText(s); t.setTextSize(size); t.setTextColor(color); t.setPadding(dp(8),dp(6),dp(8),dp(6)); return t;
    }
    private void buildUi() {
        ScrollView scroll = new ScrollView(this);
        root = new LinearLayout(this); root.setOrientation(LinearLayout.VERTICAL); root.setPadding(dp(14),dp(12),dp(14),dp(18)); root.setBackgroundColor(Color.rgb(245,247,250));
        scroll.addView(root); setContentView(scroll);
        TextView title = text("A股强势选股",25,Color.rgb(16,42,67)); title.setTypeface(null,Typeface.BOLD); root.addView(title);
        root.addView(text("趋势突破 · 涨停活跃 · 量价结构 · 风险过滤",13,Color.DKGRAY));
        status = text("正在连接免费行情源…",12,Color.GRAY); root.addView(status);
        Button refresh = new Button(this); refresh.setText("刷新市场数据"); root.addView(refresh);
        refresh.setOnClickListener(new View.OnClickListener(){@Override public void onClick(View v){loadMarket();}});
        LinearLayout search = new LinearLayout(this); search.setOrientation(LinearLayout.HORIZONTAL);
        codeInput = new EditText(this); codeInput.setSingleLine(true); codeInput.setHint("输入股票代码，如 002600"); search.addView(codeInput,new LinearLayout.LayoutParams(0,dp(52),1));
        Button add = new Button(this); add.setText("查询个股"); search.addView(add); root.addView(search);
        add.setOnClickListener(new View.OnClickListener(){@Override public void onClick(View v){String c=codeInput.getText().toString().trim(); if(c.length()==6) loadOne(c); else status.setText("请输入6位A股代码");}});
        TextView sub = text("强势股观察列表（首版示例池）",18,Color.rgb(16,42,67)); sub.setTypeface(null,Typeface.BOLD); root.addView(sub);
        list = new LinearLayout(this); list.setOrientation(LinearLayout.VERTICAL); root.addView(list);
        root.addView(text("评分说明：当前为快照观察分，不等于完整策略分。尚未取得完整历史日K、近20日涨停序列、MA5/10/20、200日高点和板块强度时，不虚构这些指标。仅供研究，不构成买卖建议。",12,Color.GRAY));
    }
    private void loadMarket() {
        status.setText("正在获取免费行情…");
        final String[] codes = new String[]{"000001","000300","000858","002600","300750","600519","601318","000333","002415","300059"};
        stocks.clear();
        for (final String code : codes) loadOne(code);
    }
    private void loadOne(final String code) {
        new Thread(new Runnable(){@Override public void run(){
            HttpURLConnection conn=null;
            try {
                String sec = (code.startsWith("6")?"1.":"0.")+code;
                String fields="f57,f58,f43,f44,f45,f46,f47,f48,f60,f169,f170";
                URL url=new URL("https://push2.eastmoney.com/api/qt/stock/get?secid="+sec+"&fields="+fields);
                conn=(HttpURLConnection)url.openConnection(); conn.setConnectTimeout(9000); conn.setReadTimeout(9000); conn.setRequestProperty("User-Agent","Mozilla/5.0");
                BufferedReader br=new BufferedReader(new InputStreamReader(conn.getInputStream(),"UTF-8")); StringBuilder sb=new StringBuilder(); String line; while((line=br.readLine())!=null) sb.append(line); br.close();
                JSONObject d=new JSONObject(sb.toString()).optJSONObject("data"); if(d==null) throw new Exception("接口无数据");
                final Stock s=new Stock(); s.code=d.optString("f57",code); s.name=d.optString("f58",code); s.price=d.optDouble("f43",0)/100.0; s.change=d.optDouble("f170",0)/100.0; s.open=d.optDouble("f46",0)/100.0; s.high=d.optDouble("f44",0)/100.0; s.low=d.optDouble("f45",0)/100.0; s.prev=d.optDouble("f60",0)/100.0; s.score=quickScore(s);
                handler.post(new Runnable(){@Override public void run(){upsert(s); render();}});
            } catch(final Exception e){handler.post(new Runnable(){@Override public void run(){status.setText("行情接口暂不可用："+e.getMessage()+"。请稍后重试；未使用模拟行情。");}});} finally {if(conn!=null)conn.disconnect();}
        }}).start();
    }
    private int quickScore(Stock s) {
        int score=0;
        if(s.price>0 && s.prev>0) { if(s.price>=s.prev) score+=10; if(s.change>0 && s.change<7) score+=8; if(s.change>=7) score+=12; }
        if(s.high>0 && s.price>0 && s.high/s.price<1.025) score+=10;
        if(s.low>0 && s.open>0 && s.price>=s.open) score+=8;
        if(s.change< -3) score-=12;
        if(s.high>0 && s.price>0 && (s.high-s.price)/s.high>0.04) score-=8;
        if(s.price<=0) return 0;
        return Math.max(0,Math.min(100,score));
    }
    private void upsert(Stock s){for(int i=0;i<stocks.size();i++){if(stocks.get(i).code.equals(s.code)){stocks.set(i,s);return;}}stocks.add(s);}
    private void render(){
        Collections.sort(stocks,new Comparator<Stock>(){@Override public int compare(Stock a,Stock b){return b.score-a.score;}});
        list.removeAllViews();
        for(Stock s:stocks){LinearLayout card=new LinearLayout(this); card.setOrientation(LinearLayout.VERTICAL); card.setPadding(dp(10),dp(8),dp(10),dp(8)); card.setBackgroundColor(Color.WHITE); LinearLayout.LayoutParams lp=new LinearLayout.LayoutParams(-1,-2); lp.bottomMargin=dp(8); list.addView(card,lp);
            TextView name=text(s.name+"  "+s.code,17,Color.rgb(16,42,67)); name.setTypeface(null,Typeface.BOLD); card.addView(name);
            int c=s.change>=0?Color.rgb(205,55,55):Color.rgb(20,145,90);
            card.addView(text(String.format(Locale.CHINA,"现价 %.2f    涨跌 %.2f%%    最高 %.2f    最低 %.2f",s.price,s.change,s.high,s.low),13,c));
            card.addView(text("规则观察分："+s.score+" / 100    " + (s.score>=35?"列入观察":"暂不突出"),13,Color.DKGRAY));
        }
        status.setText("已取得 "+stocks.size()+" 只快照数据 · "+new java.text.SimpleDateFormat("HH:mm:ss",Locale.CHINA).format(new java.util.Date())+" · 东方财富公开接口");
    }
    static class Stock {String code,name; double price,change,open,high,low,prev; int score;}
}
