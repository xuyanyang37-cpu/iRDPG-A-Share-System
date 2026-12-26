package com.irdpg.stock;

import android.Manifest;
import android.app.Activity;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.os.Build;
import android.os.Bundle;
import android.view.Gravity;
import android.view.View;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;
import java.util.ArrayList;

public class MainActivity extends Activity {
    private final ArrayList<Stock> stocks = new ArrayList<Stock>();
    private LinearLayout list;
    private final MarketClient market = new MarketClient();
    private final DecisionEngine engine = new DecisionEngine();
    private final String[] codes = {"002600","002642","002017","603178","002724","002583","000525"};
    private final String[] names = {"领益智造","荣联科技","东信和平","圣龙股份","海洋王","海能达","红太阳"};
    @Override public void onCreate(Bundle b) {
        super.onCreate(b);
        if (Build.VERSION.SDK_INT >= 33 && checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED) requestPermissions(new String[]{Manifest.permission.POST_NOTIFICATIONS}, 10);
        for (int i=0;i<codes.length;i++) stocks.add(new Stock(codes[i], names[i]));
        buildUi(); refresh();
    }
    private void buildUi() {
        LinearLayout root = new LinearLayout(this); root.setOrientation(LinearLayout.VERTICAL); root.setPadding(24,24,24,24); root.setBackgroundColor(0xFF101722);
        TextView title = new TextView(this); title.setText("iRDPG 股票监控"); title.setTextSize(24); title.setTextColor(0xFFFFFFFF); root.addView(title);
        TextView sub = new TextView(this); sub.setText("本地分析 · 7只自选股 · 行情需联网"); sub.setTextColor(0xFF9FB0C3); root.addView(sub);
        LinearLayout actions = new LinearLayout(this); actions.setOrientation(LinearLayout.HORIZONTAL);
        Button start = new Button(this); start.setText("启动后台监控"); start.setOnClickListener(new View.OnClickListener(){@Override public void onClick(View v){ Intent i=new Intent(MainActivity.this,MonitorService.class); if(Build.VERSION.SDK_INT>=26) startForegroundService(i); else startService(i); }}); actions.addView(start,new LinearLayout.LayoutParams(0,-2,1));
        Button update = new Button(this); update.setText("立即刷新"); update.setOnClickListener(new View.OnClickListener(){@Override public void onClick(View v){refresh();}}); actions.addView(update,new LinearLayout.LayoutParams(0,-2,1)); root.addView(actions);
        ScrollView scroll = new ScrollView(this); list = new LinearLayout(this); list.setOrientation(LinearLayout.VERTICAL); scroll.addView(list); root.addView(scroll,new LinearLayout.LayoutParams(-1,0,1));
        TextView foot = new TextView(this); foot.setText("提示：首版为透明规则预警，不构成投资建议；后台更新受 Android 电池与网络策略影响。"); foot.setTextColor(0xFF9FB0C3); root.addView(foot);
        setContentView(root);
    }
    private void refresh() {
        list.removeAllViews();
        for (final Stock s: stocks) {
            final TextView row = new TextView(this); row.setText(s.name+"  "+s.code+"\n正在获取行情…"); row.setTextSize(17); row.setTextColor(0xFFFFFFFF); row.setPadding(16,18,16,18); row.setBackgroundColor(0xFF1B2735); LinearLayout.LayoutParams lp=new LinearLayout.LayoutParams(-1,-2); lp.setMargins(0,8,0,0); list.addView(row,lp);
            new Thread(new Runnable(){@Override public void run(){try{market.fetch(s);engine.evaluate(s);final String text=s.name+"  "+s.code+"\n"+String.format(java.util.Locale.CHINA,"%.2f  (%+.2f%%)",s.price,s.changePct)+"\n"+s.signal+"："+s.detail; runOnUiThread(new Runnable(){@Override public void run(){row.setText(text);}});}catch(final Exception e){runOnUiThread(new Runnable(){@Override public void run(){row.setText(s.name+"  "+s.code+"\n行情获取失败："+e.getMessage());}});}}}).start();
        }
    }
}
