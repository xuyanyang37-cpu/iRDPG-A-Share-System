package com.irdpg.stock;

public class Stock {
    public final String code;
    public final String name;
    public double price, changePct, previousClose, volume, high, low;
    public String signal = "等待行情";
    public String detail = "尚未取得行情";
    public Stock(String code, String name) { this.code = code; this.name = name; }
    public double getRangePct() {
        return previousClose > 0 && high >= low && high > 0 ? (high-low)/previousClose*100.0 : Math.abs(changePct);
    }
}