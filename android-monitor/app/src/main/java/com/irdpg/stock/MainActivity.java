package com.irdpg.stock;

import android.Manifest;
import android.app.Activity;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.os.Build;
import android.os.Bundle;
import android.view.View;
import android.widget.Button;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.TextView;
import android.widget.Toast;
import java.util.ArrayList;

public class MainActivity extends Activity {
    private LinearLayout list;
    private TextView modelStatus, dbStatus;
    private EditText stockQuery;
    private final MarketClient market = new MarketClient();
    private final StockSearchClient searchClient = new StockSearchClient();
    private final LocalModel model = new LocalModel();
    private StockDbHelper db;

    @Override public void onCreate(Bundle b) {
        super.onCreate(b);
        setContentView(R.layout.activity_main);
        list=findViewById(R.id.stock_list); modelStatus=findViewById(R.id.model_status); dbStatus=findViewById(R.id.db_status);
        stockQuery=findViewById(R.id.stock_query);
        db=new StockDbHelper(this);
        try { model.load(this); modelStatus.setText(model.getStatus()); }
        catch(Exception e){ modelStatus.setText("本地模型加载失败："+e.getMessage()); }
        if(Build.VERSION.SDK_INT>=33 && checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS)!=PackageManager.PERMISSION_GRANTED)
            requestPermissions(new String[]{Manifest.permission.POST_NOTIFICATIONS},10);
        if(!db.hasWatchStocks()) {
            String[] codes={"002600","002642","002017","603178","002724","002583","000525"};
            String[] names={"领益智造","荣联科技","东信和平","圣龙股份","海洋王","海能达","红太阳"};
            for(int i=0;i<codes.length;i++) db.addWatchStock(new Stock(codes[i],names[i]));
        }
        findViewById(R.id.add_stock).setOnClickListener(new View.OnClickListener(){@Override public void onClick(View v){searchAndSave();}});
        findViewById(R.id.start_monitor).setOnClickListener(new View.OnClickListener(){@Override public void onClick(View v){
            Intent i=new Intent(MainActivity.this,MonitorService.class);
            if(Build.VERSION.SDK_INT>=26) startForegroundService(i); else startService(i);
            Toast.makeText(MainActivity.this,"后台监控已启动，将监控已保存的自选股",Toast.LENGTH_SHORT).show();
        }});
        findViewById(R.id.refresh).setOnClickListener(new View.OnClickListener(){@Override public void onClick(View v){refresh();}});
        refresh();
    }
    private void searchAndSave() {
        final String keyword=stockQuery.getText().toString().trim();
        if(keyword.length()==0){Toast.makeText(this,"请输入股票代码或名称",Toast.LENGTH_SHORT).show();return;}
        final Button button=findViewById(R.id.add_stock); button.setEnabled(false); button.setText("搜索中…");
        new Thread(new Runnable(){@Override public void run(){
            try {
                final ArrayList<Stock> found=searchClient.search(keyword);
                final Stock selected=found.get(0);
                db.addWatchStock(selected);
                runOnUiThread(new Runnable(){@Override public void run(){
                    stockQuery.setText(""); Toast.makeText(MainActivity.this,"已保存："+selected.name+"（"+selected.code+"）",Toast.LENGTH_LONG).show();
                    button.setEnabled(true);button.setText("查询并保存");refresh();
                }});
            } catch(final Exception e){runOnUiThread(new Runnable(){@Override public void run(){
                button.setEnabled(true);button.setText("查询并保存");Toast.makeText(MainActivity.this,"查询失败："+e.getMessage(),Toast.LENGTH_LONG).show();
            }});}
        }}).start();
    }
    private void refresh() {
        list.removeAllViews();
        final ArrayList<Stock> stocks=db.getWatchStocks();
        dbStatus.setText("自选股："+stocks.size()+"只  |  本地历史记录："+db.count()+"条");
        for(final Stock s:stocks) {
            final LinearLayout card=new LinearLayout(this); card.setOrientation(LinearLayout.VERTICAL);
            card.setPadding(16,12,16,12); card.setBackgroundColor(0xFF1B2735);
            final TextView row=new TextView(this); row.setText(s.name+"  "+s.code+"\n正在联网获取行情…");
            row.setTextSize(16); row.setTextColor(0xFFFFFFFF); card.addView(row,new LinearLayout.LayoutParams(-1,-2));
            Button remove=new Button(this); remove.setText("从自选股移除");
            remove.setOnClickListener(new View.OnClickListener(){@Override public void onClick(View v){db.removeWatchStock(s.code);refresh();}});
            card.addView(remove,new LinearLayout.LayoutParams(-2,-2));
            LinearLayout.LayoutParams lp=new LinearLayout.LayoutParams(-1,-2);lp.setMargins(0,8,0,0);list.addView(card,lp);
            new Thread(new Runnable(){@Override public void run(){
                try {
                    market.fetch(s); db.save(s);
                    final String prediction=model.predict(s);
                    final String text=s.name+"  "+s.code+"\n"+String.format(java.util.Locale.CHINA,"%.2f  (%+.2f%%)",s.price,s.changePct)+"\n"+prediction;
                    runOnUiThread(new Runnable(){@Override public void run(){row.setText(text);dbStatus.setText("自选股："+db.getWatchStocks().size()+"只  |  本地历史记录："+db.count()+"条");}});
                } catch(final Exception e){runOnUiThread(new Runnable(){@Override public void run(){row.setText(s.name+"  "+s.code+"\n联网失败："+e.getMessage());}});}
            }}).start();
        }
    }
    @Override protected void onDestroy(){if(db!=null)db.close();model.close();super.onDestroy();}
}
