package com.irdpg.stock;

import android.content.Context;
import android.database.Cursor;
import android.database.sqlite.SQLiteDatabase;
import android.database.sqlite.SQLiteOpenHelper;
import android.content.ContentValues;
import java.util.ArrayList;

/** 本地行情历史缓存及用户自选股清单。 */
public class StockDbHelper extends SQLiteOpenHelper {
    public StockDbHelper(Context c) { super(c, "irdpg_market.db", null, 2); }
    @Override public void onCreate(SQLiteDatabase db) {
        db.execSQL("CREATE TABLE quote_history (_id INTEGER PRIMARY KEY AUTOINCREMENT, code TEXT NOT NULL, name TEXT, price REAL, previous_close REAL, change_pct REAL, volume REAL, ts INTEGER NOT NULL)");
        db.execSQL("CREATE INDEX idx_quote_code_ts ON quote_history(code, ts)");
        db.execSQL("CREATE TABLE watchlist (code TEXT PRIMARY KEY, name TEXT NOT NULL, added_at INTEGER NOT NULL)");
    }
    @Override public void onUpgrade(SQLiteDatabase db,int oldVersion,int newVersion) {
        if (oldVersion < 2) db.execSQL("CREATE TABLE IF NOT EXISTS watchlist (code TEXT PRIMARY KEY, name TEXT NOT NULL, added_at INTEGER NOT NULL)");
    }
    public void save(Stock s) {
        ContentValues v=new ContentValues(); v.put("code",s.code);v.put("name",s.name);
        v.put("price",s.price);v.put("previous_close",s.previousClose);v.put("change_pct",s.changePct);
        v.put("volume",s.volume);v.put("ts",System.currentTimeMillis());
        getWritableDatabase().insert("quote_history",null,v);
    }
    /** 添加或更新自选股；同一代码不会重复保存。 */
    public void addWatchStock(Stock s) {
        ContentValues v=new ContentValues(); v.put("code",s.code);v.put("name",s.name);v.put("added_at",System.currentTimeMillis());
        getWritableDatabase().insertWithOnConflict("watchlist",null,v,SQLiteDatabase.CONFLICT_REPLACE);
    }
    public void removeWatchStock(String code) { getWritableDatabase().delete("watchlist","code=?",new String[]{code}); }
    public boolean hasWatchStocks() {
        Cursor c=getReadableDatabase().rawQuery("SELECT 1 FROM watchlist LIMIT 1",null);
        try { return c.moveToFirst(); } finally { c.close(); }
    }
    public ArrayList<Stock> getWatchStocks() {
        return getWatchStocks(Integer.MAX_VALUE,0);
    }
    /** 分页读取自选股，避免5000只股票全部创建界面控件。 */
    public ArrayList<Stock> getWatchStocks(int limit,int offset) {
        ArrayList<Stock> result=new ArrayList<Stock>();
        Cursor c=getReadableDatabase().rawQuery(
                "SELECT code,name FROM watchlist ORDER BY added_at DESC LIMIT ? OFFSET ?",
                new String[]{String.valueOf(Math.max(1,limit)),String.valueOf(Math.max(0,offset))});
        try { while(c.moveToNext()) result.add(new Stock(c.getString(0),c.getString(1))); }
        finally { c.close(); }
        return result;
    }
    public long watchCount() {
        Cursor c=getReadableDatabase().rawQuery("SELECT COUNT(*) FROM watchlist",null);
        try { return c.moveToFirst()?c.getLong(0):0; } finally { c.close(); }
    }
    public long count() {
        Cursor c=getReadableDatabase().rawQuery("SELECT COUNT(*) FROM quote_history",null);
        try { return c.moveToFirst()?c.getLong(0):0; } finally { c.close(); }
    }
}
