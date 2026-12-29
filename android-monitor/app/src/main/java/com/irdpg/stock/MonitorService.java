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

public class MonitorService extends Service {
    private static final String CHANNEL="irdpg_monitor";
    private final Handler handler=new Handler(Looper.getMainLooper());
    private final String[] codes={"002600","002642","002017","603178","002724","002583","000525"};
    private final String[] names={"领益智造","荣联科技","东信和平","圣龙股份","海洋王","海能达","红太阳"};
    private final MarketClient market=new MarketClient();
    private final StockDbHelper db=new StockDbHelper(this);
    private final LocalModel model=new LocalModel();
    private boolean running,modelReady;
    @Override public void onCreate(){
        super.onCreate();createChannel();
        try { model.load(this); modelReady=true; }
        catch(Exception e) { modelReady=false; }
        startForeground(7,buildNotification(modelReady?"本地单股GRU模型已加载":"行情监控启动，模型不可用"));
    }
    @Override public int onStartCommand(Intent intent,int flags,int startId){if(!running){running=true;handler.post(poll);}return START_STICKY;}
    private final Runnable poll=new Runnable(){@Override public void run(){
        new Thread(new Runnable(){@Override public void run(){
            int ok=0,ai=0;
            for(int i=0;i<codes.length;i++){
                try {
                    Stock s=new Stock(codes[i],names[i]); market.fetch(s); db.save(s); ok++;
                    if(modelReady) {
                        IRDPGOnnxModel.Prediction p=model.predictResult(market.fetchDailyFeatures(s)); ai++;
                        if(p.buy>=0.70f || p.sell>=0.70f) sendModelAlert(s,p);
                    } else if(s.changePct<=-9.0) sendPriceAlert(s);
                } catch(Exception ignored) { }
            }
            final int count=ok, analyzed=ai;
            handler.post(new Runnable(){@Override public void run(){
                NotificationManager nm=(NotificationManager)getSystemService(NOTIFICATION_SERVICE);
                nm.notify(7,buildNotification("行情更新 "+count+"/7；AI分析 "+analyzed+"/7"));
                if(running)handler.postDelayed(poll,60000L);
            }});
        }}).start();
    }};
    private void sendModelAlert(Stock s,IRDPGOnnxModel.Prediction p){
        String action=p.buy>=0.70f?"买入概率偏高":"卖出概率偏高";
        Notification.Builder b=Build.VERSION.SDK_INT>=26?new Notification.Builder(this,CHANNEL):new Notification.Builder(this);
        b.setSmallIcon(android.R.drawable.ic_dialog_info).setContentTitle(s.name+" AI研究提醒")
         .setContentText(action+"：买入"+String.format(java.util.Locale.US,"%.0f%%",p.buy*100)+" / 卖出"+String.format(java.util.Locale.US,"%.0f%%",p.sell*100))
         .setAutoCancel(true);
        ((NotificationManager)getSystemService(NOTIFICATION_SERVICE)).notify(s.code.hashCode(),b.build());
    }
    private void sendPriceAlert(Stock s){
        Notification.Builder b=Build.VERSION.SDK_INT>=26?new Notification.Builder(this,CHANNEL):new Notification.Builder(this);
        b.setSmallIcon(android.R.drawable.ic_dialog_alert).setContentTitle(s.name+" 行情风险提醒")
         .setContentText("当日跌幅 "+String.format(java.util.Locale.US,"%.2f",s.changePct)+"%").setAutoCancel(true);
        ((NotificationManager)getSystemService(NOTIFICATION_SERVICE)).notify(s.code.hashCode(),b.build());
    }
    private Notification buildNotification(String text){
        Notification.Builder b=Build.VERSION.SDK_INT>=26?new Notification.Builder(this,CHANNEL):new Notification.Builder(this);
        return b.setSmallIcon(android.R.drawable.ic_menu_info_details).setContentTitle("iRDPG 股票监控").setContentText(text).setOngoing(true).build();
    }
    private void createChannel(){if(Build.VERSION.SDK_INT>=26){NotificationChannel c=new NotificationChannel(CHANNEL,"股票监控",NotificationManager.IMPORTANCE_DEFAULT);((NotificationManager)getSystemService(NOTIFICATION_SERVICE)).createNotificationChannel(c);}}
    @Override public void onDestroy(){running=false;handler.removeCallbacksAndMessages(null);model.close();db.close();super.onDestroy();}
    @Override public IBinder onBind(Intent intent){return null;}
}
