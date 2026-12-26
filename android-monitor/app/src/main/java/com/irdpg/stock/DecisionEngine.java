package com.irdpg.stock;

/** 首版透明规则引擎。未放入经过训练验证的 iRDPG 权重前，不冒充已训练 AI。 */
public class DecisionEngine {
    public void evaluate(Stock s) {
        if (s.price <= 0) { s.signal = "数据不足"; s.detail = "等待有效行情"; return; }
        if (s.changePct <= -9.0) {
            s.signal = "高风险观察";
            s.detail = "日内跌幅接近跌停；暂停新增仓位，等待开板、承接和次日确认。";
        } else if (s.changePct <= -4.0) {
            s.signal = "偏弱观察";
            s.detail = "跌幅较大；检查成交量、板块同步性和关键支撑，不盲目补仓。";
        } else if (s.changePct >= 5.0) {
            s.signal = "强势观察";
            s.detail = "涨幅较大；防范冲高回落，等待量价确认，不追涨。";
        } else {
            s.signal = "中性观察";
            s.detail = "单日涨跌不足以确认趋势；结合多周期均线、资金和盘口继续观察。";
        }
    }
}
