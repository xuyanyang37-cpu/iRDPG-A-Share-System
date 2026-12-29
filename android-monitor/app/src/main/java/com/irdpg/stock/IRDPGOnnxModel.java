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

/** 4层GRU多股票组合Actor：输入100只候选股特征+账户状态，输出股票目标权重和现金权重。 */
public class IRDPGOnnxModel implements AutoCloseable {
    private OrtEnvironment environment;
    private OrtSession session;
    private double[] mean,scale;
    private int obsDim,hiddenDim,numLayers,actionDim,sequenceLength=1;
    private float[][][] hidden;
    private String version="unknown";
    private String[] symbols=new String[0];
    private String[] featureColumns=new String[0];

    public void load(Context context) throws Exception {
        byte[] modelBytes=readAsset(context,"irdpg/irdpg_actor.onnx");
        JSONObject manifest=new JSONObject(new String(readAsset(context,"irdpg/model_manifest.json"),"UTF-8"));
        JSONObject normalization=new JSONObject(new String(readAsset(context,"irdpg/normalization.json"),"UTF-8"));
        obsDim=manifest.getInt("obs_dim");
        actionDim=manifest.getInt("action_dim");
        hiddenDim=manifest.getInt("hidden_dim");
        numLayers=manifest.getInt("num_layers");
        sequenceLength=manifest.optInt("sequence_length",1);
        version=manifest.optString("version","unknown");
        JSONArray symbolArray=manifest.getJSONArray("symbols");
        JSONArray featureArray=manifest.getJSONArray("feature_columns");
        featureColumns=new String[featureArray.length()];
        for(int i=0;i<featureColumns.length;i++) featureColumns[i]=featureArray.getString(i);
        symbols=new String[symbolArray.length()];
        for(int i=0;i<symbols.length;i++) symbols[i]=symbolArray.getString(i);
        mean=toDouble(normalization.getJSONArray("mean"));
        scale=toDouble(normalization.getJSONArray("scale"));
        if(numLayers!=4 || hiddenDim!=512)
            throw new Exception("不是指定的4层GRU/512隐藏维度模型");
        if(featureColumns.length!=mean.length)
            throw new Exception("模型特征列清单与归一化参数不匹配");
        String[] expectedFeatures=PortfolioObservationBuilder.FEATURE_COLUMNS;
        if(expectedFeatures.length!=featureColumns.length)
            throw new Exception("当前App不支持该模型特征版本");
        for(int i=0;i<expectedFeatures.length;i++)
            if(!expectedFeatures[i].equals(featureColumns[i]))
                throw new Exception("模型特征顺序不匹配："+featureColumns[i]);
        if(actionDim!=symbols.length+1)
            throw new Exception("模型动作维度与股票映射不匹配");
        if(obsDim!=symbols.length*(mean.length+1)+3 || scale.length!=mean.length)
            throw new Exception("模型输入/归一化维度不匹配");
        for(int i=0;i<scale.length;i++)
            if(!Double.isFinite(mean[i]) || !Double.isFinite(scale[i]) || scale[i]<=0)
                throw new Exception("归一化参数无效");
        environment=OrtEnvironment.getEnvironment();
        OrtSession.SessionOptions options=new OrtSession.SessionOptions();
        options.setIntraOpNumThreads(2);
        session=environment.createSession(modelBytes,options);
        options.close();
        resetHidden();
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
    public int getActionDim(){return actionDim;}
    public int getAssetCount(){return symbols.length;}
    public String[] getSymbols(){return symbols.clone();}
    public String[] getFeatureColumns(){return featureColumns.clone();}
    public String getStatus(){
        return session==null?"iRDPG多股票模型未加载":
                "最新4层GRU多股票模型 v"+version+" 已加载（"+symbols.length+"只候选股+现金；等待组合行情输入）";
    }

    public void resetHidden() {
        hidden=new float[numLayers][1][hiddenDim];
    }

    /** observation为单个交易时点的完整组合状态，长度必须等于obs_dim。 */
    public synchronized float[] infer(float[] observation) throws Exception {
        if(session==null) throw new Exception("iRDPG ONNX 尚未加载");
        if(observation==null || observation.length!=obsDim)
            throw new Exception("组合观测维度错误，要求"+obsDim);
        float[][][] input=new float[1][sequenceLength][obsDim];
        System.arraycopy(observation,0,input[0][0],0,obsDim);
        Map<String,OnnxTensor> inputs=new HashMap<String,OnnxTensor>();
        OnnxTensor obsTensor=null,hiddenTensor=null;
        OrtSession.Result result=null;
        try {
            obsTensor=OnnxTensor.createTensor(environment,input);
            hiddenTensor=OnnxTensor.createTensor(environment,hidden);
            inputs.put("observation",obsTensor);
            inputs.put("hidden_in",hiddenTensor);
            result=session.run(inputs);
            float[][] actions=(float[][])result.get(0).getValue();
            float[][][] nextHidden=(float[][][])result.get(1).getValue();
            if(actions.length==0 || actions[0].length!=actionDim)
                throw new Exception("ONNX Actor输出维度错误");
            hidden=copyHidden(nextHidden);
            float[] output=actions[0].clone();
            double sum=0.0;
            for(float value:output) {
                if(!Float.isFinite(value) || value<0.0f) throw new Exception("Actor输出包含非法权重");
                sum+=value;
            }
            if(Math.abs(sum-1.0)>1e-3) throw new Exception("Actor权重总和不为1");
            return output;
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
    }
}