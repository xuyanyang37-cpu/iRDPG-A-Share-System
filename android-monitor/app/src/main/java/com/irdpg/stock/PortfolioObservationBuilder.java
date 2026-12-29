package com.irdpg.stock;

/**
 * Builds the exact single-step observation layout declared by the GRU4 model manifest:
 * [normalized per-asset features in manifest symbol order]
 * [actual asset weights] [cash weight] [log equity / initial equity] [previous daily return].
 *
 * The caller MUST provide features in the trained model's feature order. This class
 * deliberately does not derive OHLCV features from an unrelated minute-bar pipeline.
 */
public final class PortfolioObservationBuilder {
    public static final String[] FEATURE_COLUMNS = new String[]{
            "ret1", "ret5", "intraday", "range", "ma5_gap", "ma20_gap", "relative_volume", "turnover_pct"
    };

    private PortfolioObservationBuilder() { }

    public static float[] build(float[][] rawFeatures,
                                double[] mean,
                                double[] scale,
                                float[] actualAssetWeights,
                                float cashWeight,
                                double equity,
                                double initialEquity,
                                double previousDailyReturn) {
        if (rawFeatures == null || mean == null || scale == null || actualAssetWeights == null)
            throw new IllegalArgumentException("组合输入不能为空");
        int assets = actualAssetWeights.length;
        if (assets <= 0 || rawFeatures.length != assets)
            throw new IllegalArgumentException("股票数量与账户权重数量不一致");
        if (mean.length == 0 || mean.length != scale.length)
            throw new IllegalArgumentException("模型归一化参数维度错误");
        if (!(equity > 0.0) || !(initialEquity > 0.0)
                || !Double.isFinite(equity) || !Double.isFinite(initialEquity)
                || !Double.isFinite(previousDailyReturn))
            throw new IllegalArgumentException("账户净值或收益率无效");
        if (!Float.isFinite(cashWeight) || cashWeight < 0.0f)
            throw new IllegalArgumentException("现金权重无效");

        double weightSum = cashWeight;
        for (int i = 0; i < assets; i++) {
            if (rawFeatures[i] == null || rawFeatures[i].length != mean.length)
                throw new IllegalArgumentException("第 " + i + " 只股票的特征维度错误");
            if (!Float.isFinite(actualAssetWeights[i]) || actualAssetWeights[i] < 0.0f)
                throw new IllegalArgumentException("账户持仓权重无效");
            weightSum += actualAssetWeights[i];
        }
        if (Math.abs(weightSum - 1.0) > 1e-3)
            throw new IllegalArgumentException("股票持仓权重与现金权重之和必须为1");

        int obsDim = assets * (mean.length + 1) + 3;
        float[] observation = new float[obsDim];
        int offset = 0;
        for (int i = 0; i < assets; i++) {
            for (int j = 0; j < mean.length; j++) {
                if (!Double.isFinite(mean[j]) || !Double.isFinite(scale[j]) || scale[j] <= 0.0)
                    throw new IllegalArgumentException("模型归一化参数无效");
                if (!Float.isFinite(rawFeatures[i][j]))
                    throw new IllegalArgumentException("行情特征包含 NaN 或无穷值");
                double normalized = (rawFeatures[i][j] - mean[j]) / scale[j];
                normalized = Math.max(-10.0, Math.min(10.0, normalized));
                if (!Double.isFinite(normalized))
                    throw new IllegalArgumentException("归一化后特征无效");
                observation[offset++] = (float) normalized;
            }
        }
        for (int i = 0; i < assets; i++) observation[offset++] = actualAssetWeights[i];
        observation[offset++] = cashWeight;
        observation[offset++] = (float) Math.log(equity / initialEquity);
        observation[offset] = (float) previousDailyReturn;
        return observation;
    }
}
