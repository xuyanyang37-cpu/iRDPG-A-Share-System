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
import java.util.LinkedHashMap;
import java.util.Map;

/** 本地 ONNX Runtime 推理器：所有股票共享同一套 GRU Actor，隐藏状态按股票代码隔离。 */
public class IRDPGOnnxModel implements AutoCloseable {
    private OrtEnvironment environment;
    private OrtSession session;
    private double[] mean,scale;
    private int obsDim=47,sequenceLength=15,hiddenDim=512,numLayers=6;
    // 5000只股票若全部长期保留6x512 GRU状态会占用约60MB；LRU最多缓存128只。
    private final Map<String,float[][][]> hiddenBySymbol=new LinkedHashMap<String,float[][][]>(16,0.75f,true) {
        @Override protected boolean removeEldestEntry(Map.Entry<String,float[][][]> eldest) {
            return size()>128;
        }
    };
    private String version="unknown";
    private String trainedSymbol="unknown";

    public void load(Context context) throws Exception {
        byte[] modelBytes=readAsset(context,"irdpg/irdpg_actor.onnx");
        JSONObject manifest=new JSONObject(new String(readAsset(context,"irdpg/model_manifest.json"),"UTF-8"));
        JSONObject normalization=new JSONObject(new String(readAsset(context,"irdpg/normalization.json"),"UTF-8"));
        obsDim=manifest.optInt("obs_dim",47);
        sequenceLength=manifest.optInt("sequence_length",15);
        hiddenDim=manifest.optInt("hidden_dim",512);
        numLayers=manifest.optInt("num_layers",6);
        version=manifest.optString("version","unknown");
        trainedSymbol=manifest.optString("symbol","unknown");
        mean=toDouble(normalization.getJSONArray("mean"));
        scale=toDouble(normalization.getJSONArray("scale"));
        if(numLayers!=6 || hiddenDim!=512 || sequenceLength!=15 || obsDim!=47)
            throw new Exception("模型架构不匹配：要求6层GRU/512维/15步/47维输入，实际为"+
                    numLayers+"层/"+hiddenDim+"维/"+sequenceLength+"步/"+obsDim+"维");
        if(mean.length!=obsDim-4 || scale.length!=obsDim-4)
            throw new Exception("模型归一化维度与 obs_dim 不匹配");
        environment=OrtEnvironment.getEnvironment();
        OrtSession.SessionOptions options=new OrtSession.SessionOptions();
        options.setIntraOpNumThreads(1);
        try { session=environment.createSession(modelBytes,options); }
        finally { options.close(); }
        hiddenBySymbol.clear();
    }

    private byte[] readAsset(Context context,String name) throws Exception {
        InputStream in=context.getAssets().open(name);
        try {
            ByteArrayOutputStream out=new ByteArrayOutputStream();
            byte[] buffer=new byte[8192]; int n;
            while((n=in.read(buffer))!=-1) out.write(buffer,0,n);
            return out.toByteArray();
        } finally { in.close(); }
    }

    private double[] toDouble(JSONArray array) throws Exception {
        double[] values=new double[array.length()];
        for(int i=0;i<values.length;i++) values[i]=array.getDouble(i);
        return values;
    }

    public double[] getMean(){return mean==null?null:mean.clone();}
    public double[] getScale(){return scale==null?null:scale.clone();}
    public int getObservationDim(){return obsDim;}
    public int getSequenceLength(){return sequenceLength;}
    public String getTrainedSymbol(){return trainedSymbol;}
    public String getStatus(){
        return session==null?"iRDPG ONNX 未加载":
                "iRDPG本地模型 v"+version+" | 6层GRU/512维 | 训练样本："+trainedSymbol;
    }

    /** 清空所有股票的循环状态。 */
    public synchronized void resetHidden() { hiddenBySymbol.clear(); }

    /** 单只股票重新开始序列时，仅重置该股票，不污染其他股票的GRU状态。 */
    public synchronized void resetHidden(String symbol) {
        if(symbol!=null) hiddenBySymbol.remove(symbol);
    }

    /** 兼容旧调用；新代码必须传入股票代码，隔离每只股票的循环状态。 */
    public synchronized float[] infer(float[][] observation) throws Exception {
        return infer("default",observation);
    }

    public synchronized float[] infer(String symbol,float[][] observation) throws Exception {
        if(session==null) throw new Exception("iRDPG ONNX 尚未加载");
        if(symbol==null || symbol.trim().length()==0) throw new Exception("股票代码不能为空");
        if(observation==null || observation.length!=sequenceLength)
            throw new Exception("输入序列长度必须为"+sequenceLength);
        float[][][] input=new float[1][sequenceLength][obsDim];
        for(int t=0;t<sequenceLength;t++) {
            if(observation[t]==null || observation[t].length!=obsDim)
                throw new Exception("观测维度错误，要求"+obsDim);
            System.arraycopy(observation[t],0,input[0][t],0,obsDim);
        }
        float[][][] priorHidden=hiddenBySymbol.get(symbol);
        if(priorHidden==null) priorHidden=new float[numLayers][1][hiddenDim];
        Map<String,OnnxTensor> inputs=new HashMap<String,OnnxTensor>();
        OnnxTensor obsTensor=null,hiddenTensor=null;
        OrtSession.Result result=null;
        try {
            obsTensor=OnnxTensor.createTensor(environment,input);
            hiddenTensor=OnnxTensor.createTensor(environment,priorHidden);
            inputs.put("observation",obsTensor);
            inputs.put("hidden_in",hiddenTensor);
            result=session.run(inputs);
            float[][] actions=(float[][])result.get(0).getValue();
            float[][][] nextHidden=(float[][][])result.get(1).getValue();
            if(actions.length==0 || actions[0].length!=2)
                throw new Exception("ONNX Actor 输出维度错误");
            hiddenBySymbol.put(symbol,copyHidden(nextHidden));
            return actions[0].clone();
        } finally {
            if(result!=null) result.close();
            if(obsTensor!=null) obsTensor.close();
            if(hiddenTensor!=null) hiddenTensor.close();
        }
    }

    private float[][][] copyHidden(float[][][] source) {
        float[][][] target=new float[source.length][][];
        for(int i=0;i<source.length;i++) {
            target[i]=new float[source[i].length][];
            for(int j=0;j<source[i].length;j++) target[i][j]=source[i][j].clone();
        }
        return target;
    }

    @Override public void close() {
        try { if(session!=null) session.close(); } catch(Exception ignored) { }
        session=null;
        hiddenBySymbol.clear();
    }
}
