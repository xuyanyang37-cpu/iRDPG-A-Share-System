package com.irdpg.stock;

import android.content.Context;
import org.json.JSONArray;
import org.json.JSONObject;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;

/** 从 APK assets 加载模型参数，在手机本地执行 softmax 线性分类推理。 */
public class LocalModel {
    private String modelName = "模型未加载";
    private String version = "-";
    private boolean trained;
    private double[] mean, scale, bias;
    private double[][] weights;
    private String[] classes;

    public void load(Context context) throws Exception {
        InputStream in = context.getAssets().open("model_weights.json");
        byte[] bytes;
        try {
            java.io.ByteArrayOutputStream out = new java.io.ByteArrayOutputStream();
            byte[] buf = new byte[4096]; int n;
            while ((n = in.read(buf)) != -1) out.write(buf, 0, n);
            bytes = out.toByteArray();
        } finally { in.close(); }
        JSONObject j = new JSONObject(new String(bytes, StandardCharsets.UTF_8));
        modelName = j.optString("model_name"); version = j.optString("model_version");
        trained = j.optBoolean("is_trained", false);
        mean = readVector(j.getJSONArray("mean"));
        scale = readVector(j.getJSONArray("scale"));
        bias = readVector(j.getJSONArray("bias"));
        JSONArray c = j.getJSONArray("classes"); classes = new String[c.length()];
        for (int i=0;i<c.length();i++) classes[i] = c.getString(i);
        JSONArray rows = j.getJSONArray("weights"); weights = new double[rows.length()][];
        for (int i=0;i<rows.length();i++) weights[i] = readVector(rows.getJSONArray(i));
        if (weights.length != classes.length || mean.length != scale.length) throw new Exception("模型维度不匹配");
    }
    private double[] readVector(JSONArray a) throws Exception {
        double[] v = new double[a.length()];
        for (int i=0;i<a.length();i++) v[i] = a.getDouble(i);
        return v;
    }
    public String getStatus() { return modelName + " v" + version + (trained ? "（已训练）" : "（演示参数，未训练）"); }
    public String predict(Stock s) {
        if (weights == null || s.price <= 0 || s.previousClose <= 0) return "模型等待有效行情";
        double[] x = {s.changePct, Math.abs(s.changePct), 1.0};
        double[] logits = new double[classes.length];
        for (int k=0;k<classes.length;k++) {
            logits[k] = bias[k];
            for (int f=0;f<mean.length;f++) {
                double z = (x[f] - mean[f]) / Math.max(1e-8, scale[f]);
                logits[k] += weights[k][f] * z;
            }
        }
        double max = logits[0]; for (double v:logits) if(v>max) max=v;
        double sum=0; double[] p=new double[logits.length];
        for(int i=0;i<p.length;i++){p[i]=Math.exp(logits[i]-max);sum+=p[i];}
        int best=0; for(int i=0;i<p.length;i++){p[i]/=sum;if(p[i]>p[best])best=i;}
        return "本地模型：" + classes[best] + "（置信度 " + String.format(java.util.Locale.US,"%.1f",p[best]*100) + "%）";
    }
}