package com.irdpg.stock;

import android.content.Context;

/** 单股GRU推理适配层。 */
public class LocalModel implements AutoCloseable {
    private final IRDPGOnnxModel model=new IRDPGOnnxModel();
    public void load(Context context) throws Exception { model.load(context); }
    public String getStatus() { return model.getStatus(); }
    public String predict(float[][] features) throws Exception { return model.predict(features).format(); }
    public IRDPGOnnxModel.Prediction predictResult(float[][] features) throws Exception { return model.predict(features); }
    @Override public void close() { model.close(); }
}
