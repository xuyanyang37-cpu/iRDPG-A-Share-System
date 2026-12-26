package com.irdpg.stock;

import java.util.ArrayList;
import java.util.Calendar;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.TimeZone;

/** 与 examples/train_002600_multiframe_irdpg.py 保持同列顺序的多周期特征生成器。 */
public class MinuteFeatureBuilder {
    public static final int SEQUENCE_LENGTH=15;
    private static final int[] PERIODS={1,5,15,30,60};
    private static final int FEATURES_PER_PERIOD=8;
    private static final int MARKET_FEATURES=43;
    private static final int OBS_DIM=47;

    private static class FeatureBar {
        long closeTime;
        double[] values;
    }

    public static class Result {
        public final float[][] observation;
        public final long latestBarCloseTime;
        Result(float[][] observation,long latestBarCloseTime) {
            this.observation=observation; this.latestBarCloseTime=latestBarCloseTime;
        }
    }

    public Result build(Map<Integer,List<MinuteBar>> frames,double[] mean,double[] scale) throws Exception {
        if(mean==null || scale==null || mean.length!=MARKET_FEATURES || scale.length!=MARKET_FEATURES)
            throw new Exception("模型归一化维度不是43");
        List<MinuteBar> base=frames.get(5);
        if(base==null || base.size()<SEQUENCE_LENGTH)
            throw new Exception("5分钟历史 K 线不足15根");
        Map<Integer,List<FeatureBar>> computed=new HashMap<Integer,List<FeatureBar>>();
        for(int p:PERIODS) {
            // 当前免费训练基线没有真实1分钟训练样本；手机端也固定屏蔽1m，
            // 防止推理时输入训练阶段从未见过的1m特征分布。
            if(p==1) {
                computed.put(p,new ArrayList<FeatureBar>());
                continue;
            }
            List<MinuteBar> bars=frames.get(p);
            computed.put(p,bars==null?new ArrayList<FeatureBar>():makeFeatures(bars,p));
        }

        float[][] all=new float[base.size()][MARKET_FEATURES];
        int[] cursor=new int[PERIODS.length];
        for(int i=0;i<base.size();i++) {
            MinuteBar b=base.get(i);
            long baseClose=b.timestamp+5L*60L*1000L;
            int k=0;
            for(int pi=0;pi<PERIODS.length;pi++) {
                int p=PERIODS[pi];
                List<FeatureBar> list=computed.get(p);
                while(cursor[pi]+1<list.size() && list.get(cursor[pi]+1).closeTime<=baseClose) cursor[pi]++;
                FeatureBar selected=null;
                if(!list.isEmpty() && list.get(cursor[pi]).closeTime<=baseClose) selected=list.get(cursor[pi]);
                if(selected==null) {
                    for(int j=0;j<7;j++) all[i][k++]=0.0f;
                    all[i][k++]=0.0f;
                } else {
                    for(int j=0;j<7;j++) all[i][k++]=(float)selected.values[j];
                    all[i][k++]=1.0f;
                }
            }
            Calendar cal=Calendar.getInstance(TimeZone.getTimeZone("Asia/Shanghai"));
            cal.setTimeInMillis(baseClose);
            int minuteOfDay=cal.get(Calendar.HOUR_OF_DAY)*60+cal.get(Calendar.MINUTE);
            all[i][k++]=(float)Math.sin(2.0*Math.PI*minuteOfDay/1440.0);
            all[i][k++]=(float)Math.cos(2.0*Math.PI*minuteOfDay/1440.0);
            all[i][k]=(float)Math.log1p(Math.max(0.0,b.volume));
        }

        int start=all.length-SEQUENCE_LENGTH;
        float[][] window=new float[SEQUENCE_LENGTH][OBS_DIM];
        for(int t=0;t<SEQUENCE_LENGTH;t++) {
            int row=start+t;
            for(int j=0;j<MARKET_FEATURES;j++) {
                double normalized=(all[row][j]-mean[j])/Math.max(1e-8,scale[j]);
                normalized=Math.max(-10.0,Math.min(10.0,normalized));
                window[t][j]=(float)normalized;
            }
            // 与训练环境一致：历史行账户字段为0，当前行表示初始空仓/现金。
            if(t==SEQUENCE_LENGTH-1) {
                window[t][MARKET_FEATURES]=0.0f;
                window[t][MARKET_FEATURES+1]=1.0f;
                window[t][MARKET_FEATURES+2]=0.0f;
                window[t][MARKET_FEATURES+3]=0.0f;
            }
        }
        long latest=base.get(base.size()-1).timestamp+5L*60L*1000L;
        return new Result(window,latest);
    }

    private List<FeatureBar> makeFeatures(List<MinuteBar> bars,int period) {
        ArrayList<FeatureBar> result=new ArrayList<FeatureBar>();
        for(int i=0;i<bars.size();i++) {
            MinuteBar b=bars.get(i);
            double ret1=i>=1?b.close/bars.get(i-1).close-1.0:0.0;
            double ret5=i>=5?b.close/bars.get(i-5).close-1.0:0.0;
            double intrabar=(b.close-b.open)/b.open;
            double barRange=(b.high-b.low)/b.close;
            double ma5=0.0,ma20=0.0,vol20=0.0;
            int n5=Math.min(5,i+1),n20=Math.min(20,i+1);
            for(int j=i-n5+1;j<=i;j++) ma5+=bars.get(j).close;
            for(int j=i-n20+1;j<=i;j++) {
                ma20+=bars.get(j).close;
                vol20+=bars.get(j).volume;
            }
            ma5/=n5; ma20/=n20; vol20/=n20;
            double ma5Gap=b.close/ma5-1.0;
            double ma20Gap=b.close/ma20-1.0;
            double volumeRatio=vol20>0?b.volume/vol20-1.0:0.0;
            FeatureBar f=new FeatureBar();
            f.closeTime=b.timestamp+(long)period*60L*1000L;
            f.values=new double[]{ret1,ret5,intrabar,barRange,ma5Gap,ma20Gap,volumeRatio};
            result.add(f);
        }
        return result;
    }
}