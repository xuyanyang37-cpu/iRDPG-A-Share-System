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
    private final Handler handler=new Handler(Looper.getMainLooper());
    private final MarketClient market=new MarketClient();
    private StockDbHelper db;
    private boolean running;
    @Override public void onCreate(){super.onCreate();db=new StockDbHelper(this);createChannel();startForeground(7,buildNotification("后台行情监控启动中"));}
    @Override public int onStartCommand(Intent intent,int flags,int startId){if(!running){running=true;handler.post(poll);}return START_STICKY;}
    private final Runnable poll=new Runnable(){@Override public void run(){
        new Thread(new Runnable(){@Override public void run(){
            ArrayList<Stock> stocks=db.getWatchStocks(); int ok=0;
            for(Stock s:stocks){
                try{market.fetch(s);db.save(s);ok++;if(s.changePct<=-9.0)sendAlert(s);}
                catch(Exception ignored){}
            }
            final int count=ok, total=stocks.size();
            handler.post(new Runnable(){@Override public void run(){
                NotificationManager nm=(NotificationManager)getSystemService(NOTIFICATION_SERVICE);
                nm.notify(7,buildNotification("本轮行情更新 "+count+"/"+total+"；监控自选股 "+total+"只"));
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
    private void createChannel(){if(Build.VERSION.SDK_INT>=26){NotificationChannel c=new NotificationChannel(CHANNEL,"股票监控",NotificationManager.IMPORTANCE_DEFAULT);((NotificationManager)getSystemService(NOTIFICATION_SERVICE)).createNotificationChannel(c);}}
    @Override public void onDestroy(){running=false;handler.removeCallbacksAndMessages(null);if(db!=null)db.close();super.onDestroy();}
    @Override public IBinder onBind(Intent intent){return null;}
}
