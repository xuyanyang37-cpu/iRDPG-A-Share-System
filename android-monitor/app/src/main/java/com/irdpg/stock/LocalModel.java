package com.irdpg.stock;

import android.content.Context;
import org.json.JSONArray;
import org.json.JSONObject;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;

/** 在手机本地加载 APK 内训练权重并执行 softmax 推理。 */
public class LocalModel {
    private String modelName="模型未加载", version="-";
    private boolean trained;
    private double[] mean,scale,bias;
    private double[][] weights;
    private String[] classes;
    public void load(Context context) throws Exception {
        InputStream in=context.getAssets().open("model_weights.json");
        byte[] bytes;
        try { java.io.ByteArrayOutputStream out=new java.io.ByteArrayOutputStream(); byte[] b=new byte[4096]; int n;
            while((n=in.read(b))!=-1)out.write(b,0,n); bytes=out.toByteArray();
        } finally { in.close(); }
        JSONObject j=new JSONObject(new String(bytes,StandardCharsets.UTF_8));
        modelName=j.optString("model_name"); version=j.optString("model_version"); trained=j.optBoolean("is_trained",false);
        mean=vector(j.getJSONArray("mean")); scale=vector(j.getJSONArray("scale")); bias=vector(j.getJSONArray("bias"));
        JSONArray ca=j.getJSONArray("classes"); classes=new String[ca.length()];
        for(int i=0;i<ca.length();i++)classes[i]=ca.getString(i);
        JSONArray wa=j.getJSONArray("weights"); weights=new double[wa.length()][];
        for(int i=0;i<wa.length();i++)weights[i]=vector(wa.getJSONArray(i));
        if(weights.length!=classes.length || mean.length!=3 || scale.length!=3)throw new Exception("模型维度错误");
    }
    private double[] vector(JSONArray a)throws Exception{double[] v=new double[a.length()];for(int i=0;i<v.length;i++)v[i]=a.getDouble(i);return v;}
    public String getStatus(){return modelName+" v"+version+(trained?"（真实历史样本训练）":"（未训练演示参数）");}
    public String predict(Stock s){
        if(weights==null||s.price<=0||s.previousClose<=0)return "模型等待有效行情";
        double range=s.getRangePct();
        double closePos=(s.high>s.low)?(s.price-s.low)/(s.high-s.low):0.5;
        double[] x={(s.price/s.previousClose-1.0)*100.0,range,Math.max(0,Math.min(1,closePos))};
        double[] z=new double[3],logits=new double[classes.length];
        for(int i=0;i<3;i++)z[i]=(x[i]-mean[i])/Math.max(1e-8,scale[i]);
        for(int k=0;k<classes.length;k++){logits[k]=bias[k];for(int i=0;i<3;i++)logits[k]+=weights[k][i]*z[i];}
        double max=logits[0];for(double v:logits)if(v>max)max=v;
        double sum=0;double[] p=new double[logits.length];
        for(int i=0;i<p.length;i++){p[i]=Math.exp(logits[i]-max);sum+=p[i];}
        int best=0;for(int i=0;i<p.length;i++){p[i]/=sum;if(p[i]>p[best])best=i;}
        return "本地AI："+classes[best]+"（"+String.format(java.util.Locale.US,"%.1f",p[best]*100)+"%）";
    }
}