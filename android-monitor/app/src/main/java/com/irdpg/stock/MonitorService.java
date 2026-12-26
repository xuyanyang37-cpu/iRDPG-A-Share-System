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
    private static final String CHANNEL = "irdpg_monitor";
    private final Handler handler = new Handler(Looper.getMainLooper());
    private final String[] codes = {"002600","002642","002017","603178","002724","002583","000525"};
    private final String[] names = {"领益智造","荣联科技","东信和平","圣龙股份","海洋王","海能达","红太阳"};
    private final MarketClient market = new MarketClient();
    private final DecisionEngine engine = new DecisionEngine();
    private boolean running;

    @Override public void onCreate() {
        super.onCreate();
        createChannel();
        startForeground(7, buildNotification("监控服务已启动，正在获取行情"));
    }
    @Override public int onStartCommand(Intent intent, int flags, int startId) {
        if (!running) { running = true; handler.post(poll); }
        return START_STICKY;
    }
    private final Runnable poll = new Runnable() {
        @Override public void run() {
            new Thread(new Runnable() { @Override public void run() {
                int ok = 0;
                for (int i=0;i<codes.length;i++) {
                    try {
                        Stock s = new Stock(codes[i], names[i]);
                        market.fetch(s); engine.evaluate(s); ok++;
                        if (s.changePct <= -9.0) sendAlert(s);
                    } catch (Exception ignored) { }
                }
                final int count = ok;
                handler.post(new Runnable() { @Override public void run() {
                    NotificationManager nm = (NotificationManager)getSystemService(NOTIFICATION_SERVICE);
                    nm.notify(7, buildNotification("本轮成功更新 " + count + "/7 只股票；约每分钟轮询"));
                    handler.postDelayed(poll, 60000L);
                }});
            }}).start();
        }
    };
    private void sendAlert(Stock s) {
        NotificationManager nm = (NotificationManager)getSystemService(NOTIFICATION_SERVICE);
        Notification.Builder b = Build.VERSION.SDK_INT >= 26 ? new Notification.Builder(this, CHANNEL) : new Notification.Builder(this);
        b.setSmallIcon(android.R.drawable.ic_dialog_alert).setContentTitle(s.name + " 风险提醒").setContentText("跌幅 " + String.format(java.util.Locale.US,"%.2f",s.changePct) + "%：" + s.signal).setAutoCancel(true);
        nm.notify(s.code.hashCode(), b.build());
    }
    private Notification buildNotification(String text) {
        Notification.Builder b = Build.VERSION.SDK_INT >= 26 ? new Notification.Builder(this, CHANNEL) : new Notification.Builder(this);
        return b.setSmallIcon(android.R.drawable.ic_menu_info_details).setContentTitle("iRDPG 股票监控").setContentText(text).setOngoing(true).build();
    }
    private void createChannel() {
        if (Build.VERSION.SDK_INT >= 26) {
            NotificationChannel c = new NotificationChannel(CHANNEL, "股票监控", NotificationManager.IMPORTANCE_DEFAULT);
            ((NotificationManager)getSystemService(NOTIFICATION_SERVICE)).createNotificationChannel(c);
        }
    }
    @Override public void onDestroy() { running=false; handler.removeCallbacksAndMessages(null); super.onDestroy(); }
    @Override public IBinder onBind(Intent intent) { return null; }
}
