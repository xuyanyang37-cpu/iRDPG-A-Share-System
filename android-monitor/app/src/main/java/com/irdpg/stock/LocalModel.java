package com.irdpg.stock;

import android.content.Context;
import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.TimeZone;

/** 使用本地 ONNX Runtime 执行已训练的 iRDPG Actor；不再调用旧三分类器。 */
public class LocalModel implements AutoCloseable {
    private final IRDPGOnnxModel model=new IRDPGOnnxModel();
    private final EastmoneyMinuteClient dataClient=new EastmoneyMinuteClient();
    private final MinuteFeatureBuilder featureBuilder=new MinuteFeatureBuilder();
    private long lastInferenceBar=-1L;
    private String lastTradingDay="";
    private String cachedPrediction="模型等待行情";

    public void load(Context context) throws Exception {
        model.load(context);
    }

    public String getStatus() {
        return model.getStatus();
    }

    public synchronized String predict(Stock stock) {
        if(stock==null) return "模型等待有效行情";
        if(!"002600".equals(stock.code))
            return "iRDPG模型当前使用002600训练；该股票仅显示行情，不套用未验证模型";
        try {
            int[] periods={1,5,15,30,60};
            Map<Integer,List<MinuteBar>> frames=new HashMap<Integer,List<MinuteBar>>();
            for(int p:periods) frames.put(p,dataClient.fetch(stock.code,p));
            MinuteFeatureBuilder.Result built=featureBuilder.build(frames,model.getMean(),model.getScale());
            if(built.latestBarCloseTime==lastInferenceBar) return cachedPrediction;

            SimpleDateFormat dayFormat=new SimpleDateFormat("yyyy-MM-dd",Locale.US);
            dayFormat.setTimeZone(TimeZone.getTimeZone("Asia/Shanghai"));
            String day=dayFormat.format(new java.util.Date(built.latestBarCloseTime));
            if(!day.equals(lastTradingDay)) {
                model.resetHidden();
                lastTradingDay=day;
            }
            float[] action=model.infer(built.observation);
            lastInferenceBar=built.latestBarCloseTime;
            double stockWeight=action[0];
            double cashWeight=action[1];
            String stance=stockWeight>=0.65?"偏多观察":(stockWeight<=0.35?"空仓倾向":"中性观察");
            cachedPrediction="iRDPG："+stance+"（股票权重 "+
                    String.format(Locale.US,"%.1f",stockWeight*100)+"%，现金 "+
                    String.format(Locale.US,"%.1f",cashWeight*100)+"%）";
            return cachedPrediction;
        } catch(Exception e) {
            return "iRDPG行情/推理暂不可用："+e.getMessage();
        }
    }

    @Override public void close() {
        model.close();
    }
}