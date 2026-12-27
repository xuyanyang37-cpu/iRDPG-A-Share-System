package com.irdpg.stock;

import android.content.Context;
import java.util.Locale;

/** 本地多股票iRDPG Actor封装；不把单只股票行情伪装成组合模型输入。 */
public class LocalModel implements AutoCloseable {
    private final IRDPGOnnxModel model=new IRDPGOnnxModel();

    public void load(Context context) throws Exception { model.load(context); }
    public String getStatus() { return model.getStatus(); }

    /** 旧的单股页面没有100只股票的同步特征面板，因此明确不生成单股伪信号。 */
    public String predict(Stock stock) {
        if(stock==null) return "等待行情";
        return "多股票模型已加载；单股信号暂不输出。需先接入模型指定的"+
                model.getAssetCount()+"只候选股完整特征与账户状态，避免错误套用。";
    }

    /** 输入完整组合观测；返回每只股票及现金的Actor原始目标权重。 */
    public synchronized String predictPortfolio(float[] observation) {
        try {
            float[] weights=model.infer(observation);
            String[] symbols=model.getSymbols();
            int[] order=new int[symbols.length];
            for(int i=0;i<order.length;i++) order[i]=i;
            for(int i=0;i<order.length;i++) {
                for(int j=i+1;j<order.length;j++) {
                    if(weights[order[j]]>weights[order[i]]) {
                        int t=order[i]; order[i]=order[j]; order[j]=t;
                    }
                }
            }
            StringBuilder text=new StringBuilder("iRDPG组合Actor原始目标权重：\n");
            int count=Math.min(10,order.length);
            for(int i=0;i<count;i++) {
                int k=order[i];
                text.append(symbols[k]).append("  ")
                    .append(String.format(Locale.US,"%.2f%%",weights[k]*100.0f)).append("\n");
            }
            text.append("现金  ").append(String.format(Locale.US,"%.2f%%",weights[weights.length-1]*100.0f));
            return text.toString();
        } catch(Exception e) {
            return "iRDPG组合推理暂不可用："+e.getMessage();
        }
    }

    @Override public void close() { model.close(); }
}