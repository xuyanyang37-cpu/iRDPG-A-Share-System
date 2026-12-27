package com.irdpg.stock;

import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.List;

/**
 * Converts the 100-asset Actor's raw target weights into a maximum-three-position
 * research allocation. Removed assets' weights are transferred to cash, NOT
 * redistributed to the remaining stocks. This is an execution constraint, not
 * a new model prediction. It creates target holdings only; it never places orders.
 */
public final class PortfolioExecutionPolicy {
    public static final int DEFAULT_MAX_POSITIONS = 3;
    public static final int DEFAULT_LOT_SIZE = 100;

    public static final class Target {
        public final String symbol;
        public final int modelRank;
        public final float rawModelWeight;
        public final float constrainedWeight;
        public final double targetValue;
        public final int targetShares;
        public final int currentShares;
        public final int shareDelta;
        public final String action;

        Target(String symbol, int modelRank, float rawModelWeight, double targetValue,
               int targetShares, int currentShares) {
            this.symbol = symbol;
            this.modelRank = modelRank;
            this.rawModelWeight = rawModelWeight;
            this.constrainedWeight = rawModelWeight;
            this.targetValue = targetValue;
            this.targetShares = targetShares;
            this.currentShares = currentShares;
            this.shareDelta = targetShares - currentShares;
            if (shareDelta > 0) action = "买入";
            else if (shareDelta < 0 && targetShares == 0) action = "卖出";
            else if (shareDelta < 0) action = "减仓";
            else action = "持有";
        }
    }

    public static final class Result {
        public final List<Target> targets;
        public final float rawCashWeight;
        public final float constrainedCashWeight;
        public final double estimatedCash;
        public final double estimatedCashWeight;
        public final float discardedWeight;

        Result(List<Target> targets, float rawCashWeight, float constrainedCashWeight,
               double estimatedCash, double estimatedCashWeight, float discardedWeight) {
            this.targets = Collections.unmodifiableList(targets);
            this.rawCashWeight = rawCashWeight;
            this.constrainedCashWeight = constrainedCashWeight;
            this.estimatedCash = estimatedCash;
            this.estimatedCashWeight = estimatedCashWeight;
            this.discardedWeight = discardedWeight;
        }
    }

    private static final class Candidate {
        int index;
        float weight;
        Candidate(int index, float weight) { this.index = index; this.weight = weight; }
    }

    private PortfolioExecutionPolicy() { }

    public static Result apply(String[] symbols, float[] actorWeights, double[] prices,
                               int[] currentShares, double equity) {
        return apply(symbols, actorWeights, prices, currentShares, equity,
                DEFAULT_MAX_POSITIONS, DEFAULT_LOT_SIZE);
    }

    public static Result apply(String[] symbols, float[] actorWeights, double[] prices,
                               int[] currentShares, double equity,
                               int maxPositions, int lotSize) {
        if (symbols == null || actorWeights == null || prices == null || currentShares == null)
            throw new IllegalArgumentException("组合执行输入不能为空");
        int n = symbols.length;
        if (n == 0 || actorWeights.length != n + 1 || prices.length != n || currentShares.length != n)
            throw new IllegalArgumentException("股票、Actor权重、价格或持仓数量不匹配");
        if (maxPositions < 1 || lotSize < 1 || !(equity > 0.0) || !Double.isFinite(equity))
            throw new IllegalArgumentException("持仓数、整手数量或账户净值无效");

        double sum = 0.0;
        List<Candidate> ranked = new ArrayList<Candidate>();
        for (int i = 0; i < n; i++) {
            float w = actorWeights[i];
            if (symbols[i] == null || symbols[i].trim().isEmpty()
                    || !Float.isFinite(w) || w < 0.0f
                    || !Double.isFinite(prices[i]) || prices[i] <= 0.0
                    || currentShares[i] < 0)
                throw new IllegalArgumentException("股票代码、Actor权重、行情价格或持仓数据无效");
            sum += w;
            if (w > 0.0f) ranked.add(new Candidate(i, w));
        }
        float rawCash = actorWeights[n];
        if (!Float.isFinite(rawCash) || rawCash < 0.0f)
            throw new IllegalArgumentException("Actor现金权重无效");
        sum += rawCash;
        if (Math.abs(sum - 1.0) > 1e-3)
            throw new IllegalArgumentException("Actor输出权重总和不为1");

        Collections.sort(ranked, new Comparator<Candidate>() {
            @Override public int compare(Candidate a, Candidate b) {
                return Float.compare(b.weight, a.weight);
            }
        });

        boolean[] selected = new boolean[n];
        int selectedCount = Math.min(maxPositions, ranked.size());
        float discarded = 0.0f;
        for (int i = 0; i < ranked.size(); i++) {
            Candidate c = ranked.get(i);
            if (i < selectedCount) selected[c.index] = true;
            else discarded += c.weight;
        }
        float constrainedCash = rawCash + discarded;

        List<Target> targets = new ArrayList<Target>();
        double invested = 0.0;
        for (int rank = 0; rank < selectedCount; rank++) {
            Candidate c = ranked.get(rank);
            int i = c.index;
            double targetValue = equity * c.weight;
            long rawShares = (long) Math.floor(targetValue / prices[i] / lotSize) * lotSize;
            int targetShares = rawShares > Integer.MAX_VALUE ? Integer.MAX_VALUE : (int) rawShares;
            targetShares = (targetShares / lotSize) * lotSize;
            invested += targetShares * prices[i];
            targets.add(new Target(symbols[i], rank + 1, c.weight, targetValue,
                    targetShares, currentShares[i]));
        }

        // Stocks outside the selected top-K are intentionally assigned zero target shares.
        // Include them in output so the user can see required exits.
        for (int i = 0; i < n; i++) {
            if (!selected[i] && currentShares[i] > 0) {
                targets.add(new Target(symbols[i], -1, actorWeights[i], 0.0,
                        0, currentShares[i]));
            }
        }

        double estimatedCash = Math.max(0.0, equity - invested);
        double estimatedCashWeight = estimatedCash / equity;
        return new Result(targets, rawCash, constrainedCash, estimatedCash,
                estimatedCashWeight, discarded);
    }
}
