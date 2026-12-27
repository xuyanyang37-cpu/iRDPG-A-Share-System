package com.irdpg.stock;

import android.Manifest;
import android.app.Activity;
import android.app.AlertDialog;
import android.content.DialogInterface;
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
import java.util.Locale;

public class MainActivity extends Activity {
    private static final int MAX_AI_STOCKS_PER_REFRESH=10;\n    private static final int WATCH_PAGE_SIZE=50;
    private LinearLayout list;
    private TextView modelStatus, dbStatus;
    private EditText stockQuery;
    private final MarketClient market = new MarketClient();
    private final StockSearchClient searchClient = new StockSearchClient();
    private final LocalModel model = new LocalModel();
    private StockDbHelper db;
    private int refreshCursor=0;\n    private int watchPage=0;
    private boolean refreshing=false;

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
            Toast.makeText(MainActivity.this,"后台行情监控已启动",Toast.LENGTH_SHORT).show();
        }});
        findViewById(R.id.refresh).setOnClickListener(new View.OnClickListener(){@Override public void onClick(View v){refresh();}});
        findViewById(R.id.previous_page).setOnClickListener(new View.OnClickListener(){@Override public void onClick(View v){
            if(watchPage>0){watchPage--;refresh();}
        }});
        findViewById(R.id.next_page).setOnClickListener(new View.OnClickListener(){@Override public void onClick(View v){
            if((watchPage+1)*WATCH_PAGE_SIZE<db.watchCount()){watchPage++;refresh();}
        }});
        refresh();
    }

    private void searchAndSave() {
        final String keyword=stockQuery.getText().toString().trim();
        if(keyword.length()==0){Toast.makeText(this,"请输入股票代码或名称",Toast.LENGTH_SHORT).show();return;}
        final Button button=findViewById(R.id.add_stock);
        button.setEnabled(false); button.setText("搜索中…");
        new Thread(new Runnable(){@Override public void run(){
            try {
                final ArrayList<Stock> found=searchClient.search(keyword);
                runOnUiThread(new Runnable(){@Override public void run(){
                    button.setEnabled(true); button.setText("查询并保存");
                    if(found.size()==1) {
                        saveSelectedStock(found.get(0));
                    } else {
                        final CharSequence[] choices=new CharSequence[found.size()];
                        for(int i=0;i<found.size();i++)
                            choices[i]=found.get(i).name+"（"+found.get(i).code+"）";
                        new AlertDialog.Builder(MainActivity.this)
                                .setTitle("请选择要加入自选股的股票")
                                .setItems(choices,new DialogInterface.OnClickListener(){@Override public void onClick(DialogInterface dialog,int which){
                                    if(which>=0 && which<found.size()) saveSelectedStock(found.get(which));
                                }})
                                .setNegativeButton("取消",null).show();
                    }
                }});
            } catch(final Exception e){runOnUiThread(new Runnable(){@Override public void run(){
                button.setEnabled(true);button.setText("查询并保存");
                Toast.makeText(MainActivity.this,"查询失败："+e.getMessage(),Toast.LENGTH_LONG).show();
            }});}
        }}).start();
    }

    private void saveSelectedStock(Stock selected) {
        db.addWatchStock(selected);
        watchPage=0;
        stockQuery.setText("");
        Toast.makeText(this,"已保存："+selected.name+"（"+selected.code+"）",Toast.LENGTH_LONG).show();
        refresh();
    }

    /**
     * 自选股可保存全市场代码，但手机端不对数千只股票同时发起请求。
     * 每次最多轮询10只，按游标轮转，避免一次创建数千线程或触发数据源限流。
     */
    private void refresh() {
        if(refreshing) {
            Toast.makeText(this,"上一批AI分析尚未完成，请稍后",Toast.LENGTH_SHORT).show();
            return;
        }
        list.removeAllViews();
        long totalWatch=db.watchCount();
        int pages=(int)((totalWatch+WATCH_PAGE_SIZE-1)/WATCH_PAGE_SIZE);
        if(pages>0 && watchPage>=pages) watchPage=pages-1;
        final ArrayList<Stock> stocks=db.getWatchStocks(WATCH_PAGE_SIZE,watchPage*WATCH_PAGE_SIZE);
        final ArrayList<TextView> rows=new ArrayList<TextView>();
        dbStatus.setText("自选股："+totalWatch+"只 | 第"+(pages==0?0:watchPage+1)+"/"+pages+"页 | 历史："+db.count()+"条");
        Button previous=findViewById(R.id.previous_page);
        Button next=findViewById(R.id.next_page);
        previous.setEnabled(watchPage>0);
        next.setEnabled((watchPage+1)*WATCH_PAGE_SIZE<totalWatch);
        if(stocks.isEmpty()) return;

        for(final Stock s:stocks) {
            final LinearLayout card=new LinearLayout(this); card.setOrientation(LinearLayout.VERTICAL);
            card.setPadding(16,12,16,12); card.setBackgroundColor(0xFF1B2735);
            final TextView row=new TextView(this);
            row.setText(s.name+"  "+s.code+"\n等待本轮轮询…");
            row.setTextSize(16); row.setTextColor(0xFFFFFFFF);
            card.addView(row,new LinearLayout.LayoutParams(-1,-2));
            rows.add(row);
            Button remove=new Button(this); remove.setText("从自选股移除");
            remove.setOnClickListener(new View.OnClickListener(){@Override public void onClick(View v){
                db.removeWatchStock(s.code); refresh();
            }});
            card.addView(remove,new LinearLayout.LayoutParams(-2,-2));
            LinearLayout.LayoutParams lp=new LinearLayout.LayoutParams(-1,-2);lp.setMargins(0,8,0,0);list.addView(card,lp);
        }

        final int total=stocks.size();
        final int batch=Math.min(MAX_AI_STOCKS_PER_REFRESH,total);
        final int start=refreshCursor%total;
        refreshCursor=(start+batch)%total;
        refreshing=true;
        dbStatus.setText("自选股："+total+"只 | 本轮AI分析："+batch+"只（轮询中）");
        new Thread(new Runnable(){@Override public void run(){
            for(int i=0;i<batch;i++) {
                final int index=(start+i)%total;
                final Stock s=stocks.get(index);
                final TextView row=rows.get(index);
                try {
                    market.fetch(s);
                    db.save(s);
                    final String prediction=model.predict(s);
                    final String text=s.name+"  "+s.code+"\n"+
                            String.format(Locale.CHINA,"%.2f  (%+.2f%%)",s.price,s.changePct)+"\n"+prediction;
                    runOnUiThread(new Runnable(){@Override public void run(){row.setText(text);}});
                } catch(final Exception e) {
                    runOnUiThread(new Runnable(){@Override public void run(){
                        row.setText(s.name+"  "+s.code+"\n联网失败："+e.getMessage());
                    }});
                }
            }
            runOnUiThread(new Runnable(){@Override public void run(){
                refreshing=false;
                dbStatus.setText("自选股："+db.watchCount()+"只 | 本页已分析："+batch+"只；再次刷新继续轮询");
            }});
        }}).start();
    }

    @Override protected void onDestroy(){
        if(db!=null)db.close();
        model.close();
        super.onDestroy();
    }
}
