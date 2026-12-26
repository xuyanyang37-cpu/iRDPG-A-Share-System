package com.irdpg.stock;

/** 东方财富分钟 K 线标准结构，价格单位为元。 */
public class MinuteBar {
    public final long timestamp;
    public final double open, close, high, low, volume;
    public MinuteBar(long timestamp,double open,double close,double high,double low,double volume) {
        this.timestamp=timestamp; this.open=open; this.close=close;
        this.high=high; this.low=low; this.volume=volume;
    }
}