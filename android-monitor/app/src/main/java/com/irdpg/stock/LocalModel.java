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
            StringBuilder text=new StringBuilder("iRDPG组合Actor原始目标权重：\\n");
            int count=Math.min(10,order.length);
            for(int i=0;i<count;i++) {
                int k=order[i];
                text.append(symbols[k]).append("  ")
                    .append(String.format(Locale.US,"%.2f%%",weights[k]*100.0f)).append("\\n");
            }
            text.append("现金  ").append(String.format(Locale.US,"%.2f%%",weights[weights.length-1]*100.0f));
            return text.toString();
        } catch(Exception e) {
            return "iRDPG组合推理暂不可用："+e.getMessage();
        }
    }

    /**
     * 完整组合推理入口。rawFeatures 必须按模型训练时的特征列顺序、
     * 按 manifest 中的100只股票顺序传入；prices/currentShares 顺序也必须相同。
     * 返回最多3只股票的目标持仓建议，不会发送真实订单。
     */
    public synchronized PortfolioExecutionPolicy.Result inferTopThree(
            float[][] rawFeatures, float[] actualAssetWeights, float cashWeight,
            double equity, double initialEquity, double previousDailyReturn,
            double[] prices, int[] currentShares) throws Exception {
        float[] observation = PortfolioObservationBuilder.build(
                rawFeatures, model.getMean(), model.getScale(), actualAssetWeights,
                cashWeight, equity, initialEquity, previousDailyReturn);
        if (observation.length != model.getObservationDim())
            throw new Exception("组合观测维度与当前GRU4模型不一致");
        float[] actorWeights = model.infer(observation);
        return PortfolioExecutionPolicy.apply(model.getSymbols(), actorWeights,
                prices, currentShares, equity, PortfolioExecutionPolicy.DEFAULT_MAX_POSITIONS,
                PortfolioExecutionPolicy.DEFAULT_LOT_SIZE);
    }

    /** 便于界面展示的三股约束结果；金额为估算值，不含交易费用和滑点。 */
    public String formatTopThree(PortfolioExecutionPolicy.Result result) {
        if (result == null) return "尚无有效组合推理结果";
        StringBuilder out = new StringBuilder("GRU4模型前三持仓约束结果（研究建议，非自动下单）\\n");
        for (PortfolioExecutionPolicy.Target t : result.targets) {
            out.append(t.symbol).append("  ").append(t.action)
               .append("  目标").append(t.targetShares).append("股")
               .append("  变化").append(t.shareDelta).append("股")
               .append("  目标金额").append(String.format(Locale.CHINA,"%.0f元",t.targetValue))
               .append("  Actor权重").append(String.format(Locale.US,"%.2f%%",t.rawModelWeight*100.0f))
               .append("\\n");
        }
        out.append("Actor原始现金权重：")
           .append(String.format(Locale.US,"%.2f%%",result.rawCashWeight*100.0f))
           .append("；三股约束后现金权重：")
           .append(String.format(Locale.US,"%.2f%%",result.constrainedCashWeight*100.0f))
           .append("；整手取整后估算现金：")
           .append(String.format(Locale.CHINA,"%.0f元",result.estimatedCash));
        return out.toString();
    }

    @Override public void close() { model.close(); }
}
