package com.irdpg.stock;

import android.Manifest;
import android.app.Activity;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.os.Build;
import android.os.Bundle;
import android.view.View;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.TextView;
import java.util.ArrayList;

public class MainActivity extends Activity {
    private final ArrayList<Stock> stocks=new ArrayList<Stock>();
    private LinearLayout list;
    private TextView modelStatus,dbStatus;
    private final MarketClient market=new MarketClient();
    private final LocalModel model=new LocalModel();
    private StockDbHelper db;
    private final String[] codes={"002600","002642","002017","603178","002724","002583","000525"};
    private final String[] names={"领益智造","荣联科技","东信和平","圣龙股份","海洋王","海能达","红太阳"};

    @Override public void onCreate(Bundle b) {
        super.onCreate(b); setContentView(R.layout.activity_main);
        list=findViewById(R.id.stock_list); modelStatus=findViewById(R.id.model_status); dbStatus=findViewById(R.id.db_status);
        db=new StockDbHelper(this);
        try { model.load(this); modelStatus.setText(model.getStatus()); }
        catch(Exception e) { modelStatus.setText("模型加载失败："+e.getMessage()); }
        if(Build.VERSION.SDK_INT>=33 && checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS)!=PackageManager.PERMISSION_GRANTED)
            requestPermissions(new String[]{Manifest.permission.POST_NOTIFICATIONS},10);
        for(int i=0;i<codes.length;i++) stocks.add(new Stock(codes[i],names[i]));
        findViewById(R.id.start_monitor).setOnClickListener(new View.OnClickListener(){@Override public void onClick(View v){
            Intent i=new Intent(MainActivity.this,MonitorService.class);
            if(Build.VERSION.SDK_INT>=26) startForegroundService(i); else startService(i);
        }});
        findViewById(R.id.refresh).setOnClickListener(new View.OnClickListener(){@Override public void onClick(View v){refresh();}});
        dbStatus.setText("本地历史记录："+db.count()+"条"); refresh();
    }
    private void refresh() {
        list.removeAllViews();
        for(final Stock s:stocks) {
            final TextView row=new TextView(this);
            row.setText(s.name+"  "+s.code+"\n正在获取行情与30日特征…");
            row.setTextSize(15); row.setTextColor(0xFFFFFFFF); row.setPadding(16,18,16,18); row.setBackgroundColor(0xFF1B2735);
            LinearLayout.LayoutParams lp=new LinearLayout.LayoutParams(-1,-2); lp.setMargins(0,8,0,0); list.addView(row,lp);
            new Thread(new Runnable(){@Override public void run(){
                try {
                    market.fetch(s); db.save(s);
                    float[][] features=market.fetchDailyFeatures(s);
                    final String prediction=model.predict(features);
                    final String text=s.name+"  "+s.code+"\n"+String.format(java.util.Locale.CHINA,"%.2f  (%+.2f%%)",s.price,s.changePct)+"\n"+prediction;
                    runOnUiThread(new Runnable(){@Override public void run(){row.setText(text); dbStatus.setText("本地历史记录："+db.count()+"条");}});
                } catch(final Exception e) { runOnUiThread(new Runnable(){@Override public void run(){row.setText(s.name+"  "+s.code+"\n推理不可用："+e.getMessage());}}); }
            }}).start();
        }
    }
    @Override protected void onDestroy(){if(db!=null)db.close();model.close();super.onDestroy();}
}
