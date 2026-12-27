package com.irdpg.stock;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.Service;
import android.content.Intent;
import android.os.Build;
import android.os.Handler;
import android.os.IBinder;
import android.os.Looper;
import java.util.ArrayList;

public class MonitorService extends Service {
    private static final String CHANNEL="irdpg_monitor";
    private static final int MAX_QUOTES_PER_CYCLE=20;
    private final Handler handler=new Handler(Looper.getMainLooper());
    private final MarketClient market=new MarketClient();
    private StockDbHelper db;
    private boolean running;
    private int nextIndex=0;

    @Override public void onCreate(){
        super.onCreate();db=new StockDbHelper(this);createChannel();
        startForeground(7,buildNotification("后台行情监控启动中"));
    }

    @Override public int onStartCommand(Intent intent,int flags,int startId){
        if(!running){running=true;handler.post(poll);}
        return START_STICKY;
    }

    /** 大自选列表按轮询游标分批请求，避免5000只股票同时创建请求。 */
    private final Runnable poll=new Runnable(){@Override public void run(){
        new Thread(new Runnable(){@Override public void run(){
            ArrayList<Stock> stocks=db.getWatchStocks();
            int total=stocks.size();
            int batch=Math.min(MAX_QUOTES_PER_CYCLE,total);
            int ok=0;
            for(int i=0;i<batch;i++){
                int index=(nextIndex+i)%total;
                Stock s=stocks.get(index);
                try{
                    market.fetch(s);db.save(s);ok++;
                    if(s.changePct<=-9.0)sendAlert(s);
                } catch(Exception ignored){}
            }
            if(total>0)nextIndex=(nextIndex+batch)%total;
            final int count=ok, all=total, scanned=batch;
            handler.post(new Runnable(){@Override public void run(){
                NotificationManager nm=(NotificationManager)getSystemService(NOTIFICATION_SERVICE);
                nm.notify(7,buildNotification("本轮行情更新 "+count+"/"+scanned+"；自选股 "+all+"只，每轮最多扫描20只"));
                if(running)handler.postDelayed(poll,60000L);
            }});
        }}).start();
    }};

    private void sendAlert(Stock s){
        Notification.Builder b=Build.VERSION.SDK_INT>=26?new Notification.Builder(this,CHANNEL):new Notification.Builder(this);
        b.setSmallIcon(android.R.drawable.ic_dialog_alert).setContentTitle(s.name+" 风险提醒")
         .setContentText("当日跌幅 "+String.format(java.util.Locale.US,"%.2f",s.changePct)+"%").setAutoCancel(true);
        ((NotificationManager)getSystemService(NOTIFICATION_SERVICE)).notify(s.code.hashCode(),b.build());
    }

    private Notification buildNotification(String text){
        Notification.Builder b=Build.VERSION.SDK_INT>=26?new Notification.Builder(this,CHANNEL):new Notification.Builder(this);
        return b.setSmallIcon(android.R.drawable.ic_menu_info_details).setContentTitle("iRDPG 股票监控").setContentText(text).setOngoing(true).build();
    }

    private void createChannel(){
        if(Build.VERSION.SDK_INT>=26){
            NotificationChannel c=new NotificationChannel(CHANNEL,"股票监控",NotificationManager.IMPORTANCE_DEFAULT);
            ((NotificationManager)getSystemService(NOTIFICATION_SERVICE)).createNotificationChannel(c);
        }
    }

    @Override public void onDestroy(){
        running=false;handler.removeCallbacksAndMessages(null);if(db!=null)db.close();super.onDestroy();
    }

    @Override public IBinder onBind(Intent intent){return null;}
}
