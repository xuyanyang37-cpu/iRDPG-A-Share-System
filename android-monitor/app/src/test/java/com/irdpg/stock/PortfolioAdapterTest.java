package com.irdpg.stock;

import org.junit.Test;
import static org.junit.Assert.*;

public class PortfolioAdapterTest {
    @Test public void builds903DimObservationFor100Assets() {
        float[][] features = new float[100][8];
        features[0][0] = 50.0f;
        double[] mean = new double[8];
        double[] scale = new double[8];
        float[] weights = new float[100];
        for (int i = 0; i < 8; i++) scale[i] = 2.0;
        weights[0] = 0.10f;
        weights[1] = 0.15f;
        float[] obs = PortfolioObservationBuilder.build(
                features, mean, scale, weights, 0.75f, 30000.0, 30000.0, 0.0);
        assertEquals(903, obs.length);
        assertEquals(10.0f, obs[0], 1e-6f);
        assertEquals(0.10f, obs[800], 1e-6f);
        assertEquals(0.15f, obs[801], 1e-6f);
        assertEquals(0.75f, obs[900], 1e-6f);
        assertEquals(0.0f, obs[901], 1e-6f);
        assertEquals(0.0f, obs[902], 1e-6f);
    }

    @Test public void topThreeTransfersDiscardedWeightsToCashAndUsesBoardLots() {
        String[] symbols = new String[5];
        double[] prices = new double[5];
        int[] held = new int[5];
        float[] weights = new float[]{0.30f, 0.25f, 0.20f, 0.15f, 0.05f, 0.05f};
        for (int i = 0; i < 5; i++) {
            symbols[i] = "60000" + i;
            prices[i] = 10.0;
        }
        PortfolioExecutionPolicy.Result r = PortfolioExecutionPolicy.apply(
                symbols, weights, prices, held, 30000.0);
        assertEquals(3, r.targets.size());
        assertEquals(0.25f, r.constrainedCashWeight, 1e-6f);
        assertEquals(0.20f, r.discardedWeight, 1e-6f);
        for (PortfolioExecutionPolicy.Target t : r.targets)
            assertEquals(0, t.targetShares % 100);
    }

    @Test public void exitsExistingHoldingOutsideTopThree() {
        String[] symbols = new String[]{"A", "B", "C", "D"};
        double[] prices = new double[]{10, 10, 10, 10};
        int[] held = new int[]{0, 0, 0, 500};
        float[] weights = new float[]{0.4f, 0.3f, 0.2f, 0.05f, 0.05f};
        PortfolioExecutionPolicy.Result r = PortfolioExecutionPolicy.apply(
                symbols, weights, prices, held, 30000.0);
        assertEquals(4, r.targets.size());
        PortfolioExecutionPolicy.Target exit = r.targets.get(3);
        assertEquals("D", exit.symbol);
        assertEquals("卖出", exit.action);
        assertEquals(0, exit.targetShares);
        assertEquals(-500, exit.shareDelta);
    }

    @Test(expected = IllegalArgumentException.class)
    public void rejectsMismatchedFeatureCount() {
        PortfolioObservationBuilder.build(new float[100][7], new double[8],
                new double[8], new float[100], 1.0f, 30000.0, 30000.0, 0.0);
    }
}
