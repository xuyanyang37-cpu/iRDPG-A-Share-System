package com.irdpg.stock;

import android.content.Context;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/**
 * 所有股票共用同一份本地 iRDPG Actor。
 * 每只股票独立构造行情特征、独立缓存推理结果、独立保存 GRU 隐状态。
 * 注意：当前训练样本仍是002600，其他股票输出属于跨股票实验性推理，尚未完成多股票样本外验证。
 */
public class LocalModel implements AutoCloseable {
    private final IRDPGOnnxModel model=new IRDPGOnnxModel();
    private final EastmoneyMinuteClient dataClient=new EastmoneyMinuteClient();
    private final MinuteFeatureBuilder featureBuilder=new MinuteFeatureBuilder();
    private final Map<String,Long> lastInferenceBarBySymbol=new HashMap<String,Long>();
    private final Map<String,String> cachedPredictionBySymbol=new HashMap<String,String>();

    public void load(Context context) throws Exception {
        model.load(context);
    }

    public String getStatus() {
        return model.getStatus();
    }

    public synchronized String predict(Stock stock) {
        if(stock==null) return "模型等待有效行情";
        if(stock.code==null || !stock.code.matches("\\d{6}"))
            return "股票代码格式无效，无法进行模型推理";
        try {
            int[] periods={5,15,30,60};
            Map<Integer,List<MinuteBar>> frames=new HashMap<Integer,List<MinuteBar>>();
            frames.put(1,new ArrayList<MinuteBar>()); // 训练基线没有真实1分钟样本，固定mask=0
            for(int p:periods) frames.put(p,dataClient.fetch(stock.code,p));
            MinuteFeatureBuilder.Result built=featureBuilder.build(frames,model.getMean(),model.getScale());

            Long previous=lastInferenceBarBySymbol.get(stock.code);
            if(previous!=null && previous.longValue()==built.latestBarCloseTime) {
                String cached=cachedPredictionBySymbol.get(stock.code);
                if(cached!=null) return cached;
            }

            // 关键：传入股票代码，防止不同股票共用同一个GRU hidden state。
            float[] action=model.infer(stock.code,built.observation);
            if(action==null || action.length<2 || Float.isNaN(action[0]) || Float.isNaN(action[1])
                    || Float.isInfinite(action[0]) || Float.isInfinite(action[1]))
                throw new Exception("Actor输出不是有效数值");
            double stockWeight=action[0];
            double cashWeight=action[1];
            String stance=stockWeight>=0.65?"偏多观察":(stockWeight<=0.35?"空仓倾向":"中性观察");
            boolean crossStock=!stock.code.equals(model.getTrainedSymbol());

            StringBuilder result=new StringBuilder();
            result.append("iRDPG Actor原始输出：股票=")
                    .append(String.format(Locale.US,"%.4f",stockWeight))
                    .append("，现金=")
                    .append(String.format(Locale.US,"%.4f",cashWeight));
            result.append("\\n仓位解释：").append(stance)
                    .append("（股票 ").append(String.format(Locale.US,"%.1f",stockWeight*100))
                    .append("%，现金 ").append(String.format(Locale.US,"%.1f",cashWeight*100)).append("%）");
            if(crossStock) {
                result.append("\\n跨股票推理：实验性参考（模型仅用")
                        .append(model.getTrainedSymbol())
                        .append("训练，尚未完成该股票独立样本外验证）");
            } else {
                result.append("\\n模型训练标的：").append(model.getTrainedSymbol())
                        .append("；历史样本外表现仍需谨慎评估");
            }
            result.append("\\n提示：这是模型仓位倾向，不是确定性涨跌预测或自动买卖指令。");

            String prediction=result.toString();
            lastInferenceBarBySymbol.put(stock.code,built.latestBarCloseTime);
            cachedPredictionBySymbol.put(stock.code,prediction);
            return prediction;
        } catch(Exception e) {
            return "iRDPG行情/推理暂不可用："+e.getMessage();
        }
    }

    @Override public void close() {
        model.close();
        lastInferenceBarBySymbol.clear();
        cachedPredictionBySymbol.clear();
    }
}
