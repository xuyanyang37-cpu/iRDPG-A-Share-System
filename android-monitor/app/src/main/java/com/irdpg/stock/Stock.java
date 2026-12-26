package com.irdpg.stock;

public class Stock {
    public final String code;
    public final String name;
    public double price;
    public double changePct;
    public double previousClose;
    public double volume;
    public String signal = "等待行情";
    public String detail = "尚未取得行情";

    public Stock(String code, String name) { this.code = code; this.name = name; }
}
