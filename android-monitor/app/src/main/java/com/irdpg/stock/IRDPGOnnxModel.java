package com.irdpg.stock;

import android.content.Context;
import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;
import org.json.JSONArray;
import org.json.JSONObject;
import java.io.ByteArrayOutputStream;
import java.io.InputStream;
import java.util.HashMap;
import java.util.Map;

/** Run #2 真实训练产物：4层、hidden=256、30x8单股监督GRU。 */
public class IRDPGOnnxModel implements AutoCloseable {
    private OrtEnvironment env;
    private OrtSession session;
    private double[] mean, scale;
    private int seqLen, featureDim, hiddenDim, layers;
    private String version="未加载";

    public void load(Context context) throws Exception {
        byte[] modelBytes=readAsset(context,"irdpg/single_stock_gru.onnx");
        JSONObject m=new JSONObject(new String(readAsset(context,"irdpg/model_manifest.json"),"UTF-8"));
        seqLen=m.getInt("sequence_length"); featureDim=m.getInt("feature_dim");
        hiddenDim=m.getInt("hidden_dim"); layers=m.getInt("num_layers");
        version=m.optString("version","unknown");
        mean=readArray(m.getJSONArray("mean")); scale=readArray(m.getJSONArray("scale"));
        if(seqLen!=30 || featureDim!=8 || layers!=4 || hiddenDim!=256)
            throw new Exception("模型结构不符：要求Run #2的4层/256/30x8");
        if(mean.length!=8 || scale.length!=8) throw new Exception("归一化参数维度错误");
        for(int i=0;i<8;i++) if(!Double.isFinite(mean[i]) || !Double.isFinite(scale[i]) || scale[i]<=0)
            throw new Exception("归一化参数无效");
        env=OrtEnvironment.getEnvironment();
        OrtSession.SessionOptions options=new OrtSession.SessionOptions();
        options.setIntraOpNumThreads(2);
        session=env.createSession(modelBytes,options); options.close();
    }
    private byte[] readAsset(Context c,String name) throws Exception {
        InputStream in=c.getAssets().open(name);
        try { ByteArrayOutputStream out=new ByteArrayOutputStream(); byte[] b=new byte[8192]; int n;
            while((n=in.read(b))!=-1) out.write(b,0,n); return out.toByteArray();
        } finally { in.close(); }
    }
    private double[] readArray(JSONArray a) throws Exception {
        double[] r=new double[a.length()]; for(int i=0;i<r.length;i++) r[i]=a.getDouble(i); return r;
    }
    public String getStatus() {
        return session==null ? "Run #2模型未加载" :
            "Run #2单股GRU已加载（4层/256隐藏/30日×8特征；"+version+"）";
    }
    public synchronized Prediction predict(float[][] raw) throws Exception {
        if(session==null) throw new Exception("ONNX模型未加载");
        if(raw==null || raw.length!=seqLen) throw new Exception("需要连续30个交易日特征");
        float[][][] x=new float[1][seqLen][featureDim];
        for(int t=0;t<seqLen;t++) {
            if(raw[t]==null || raw[t].length!=featureDim) throw new Exception("每日特征必须为8维");
            for(int k=0;k<featureDim;k++) {
                if(!Float.isFinite(raw[t][k])) throw new Exception("输入特征包含无效值");
                double v=(raw[t][k]-mean[k])/scale[k];
                x[0][t][k]=(float)Math.max(-10.0,Math.min(10.0,v));
            }
        }
        OnnxTensor tensor=OnnxTensor.createTensor(env,x);
        OrtSession.Result result=null;
        try {
            Map<String,OnnxTensor> inputs=new HashMap<String,OnnxTensor>();
            inputs.put("features",tensor);
            result=session.run(inputs);
            Prediction p=new Prediction();
            p.buy=sigmoid(value2d(result.get(0).getValue()));
            p.hold=sigmoid(value2d(result.get(1).getValue()));
            p.sell=sigmoid(value2d(result.get(2).getValue()));
            float[] hz=(float[])((float[][])result.get(3).getValue())[0];
            int best=0; for(int i=1;i<hz.length;i++) if(hz[i]>hz[best]) best=i;
            p.horizonDays=new int[]{5,10,20,40}[best];
            p.expectedReturn=value2d(result.get(4).getValue());
            return p;
        } finally { if(result!=null) result.close(); tensor.close(); }
    }
    private float value2d(Object o) {
        if(o instanceof float[][]) return ((float[][])o)[0][0];
        return ((float[])o)[0];
    }
    private float sigmoid(float x) { return (float)(1.0/(1.0+Math.exp(-x))); }
    @Override public void close() { try { if(session!=null) session.close(); } catch(Exception ignored){} session=null; }
    public static class Prediction {
        public float buy,hold,sell,expectedReturn; public int horizonDays;
        public String format() {
            return String.format(java.util.Locale.CHINA,
                "模型判断：买入概率 %.1f%%｜持有概率 %.1f%%｜卖出概率 %.1f%%\n预计最佳周期：%d个交易日｜预期收益：%+.2f%%\n研究模型输出，不构成自动交易指令",
                buy*100,hold*100,sell*100,horizonDays,expectedReturn*100);
        }
    }
}
