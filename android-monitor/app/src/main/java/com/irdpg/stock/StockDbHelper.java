package com.irdpg.stock;

import android.content.Context;
import android.database.sqlite.SQLiteDatabase;
import android.database.sqlite.SQLiteOpenHelper;
import android.content.ContentValues;

/** 本地行情历史缓存。 */
public class StockDbHelper extends SQLiteOpenHelper {
    public StockDbHelper(Context c) { super(c, "irdpg_market.db", null, 1); }
    @Override public void onCreate(SQLiteDatabase db) {
        db.execSQL("CREATE TABLE quote_history (_id INTEGER PRIMARY KEY AUTOINCREMENT, code TEXT NOT NULL, name TEXT, price REAL, previous_close REAL, change_pct REAL, volume REAL, ts INTEGER NOT NULL)");
        db.execSQL("CREATE INDEX idx_quote_code_ts ON quote_history(code, ts)");
    }
    @Override public void onUpgrade(SQLiteDatabase db,int oldVersion,int newVersion) { }
    public void save(Stock s) {
        ContentValues v=new ContentValues(); v.put("code",s.code);v.put("name",s.name);
        v.put("price",s.price);v.put("previous_close",s.previousClose);v.put("change_pct",s.changePct);
        v.put("volume",s.volume);v.put("ts",System.currentTimeMillis());
        getWritableDatabase().insert("quote_history",null,v);
    }
    public long count() {
        android.database.Cursor c=getReadableDatabase().rawQuery("SELECT COUNT(*) FROM quote_history",null);
        try { return c.moveToFirst()?c.getLong(0):0; } finally { c.close(); }
    }
}