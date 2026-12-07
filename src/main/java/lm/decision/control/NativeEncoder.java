package lm.decision.control;

import module java.base;

import lm.backend.control.Context;
import lm.backend.control.Model;

// The Encoder over a loaded llama.cpp model: one decoding session whose batch holds a whole
// prompt, so a bidirectional pass never splits.
public final class NativeEncoder implements Encoder {

    private final Model model;
    private final Context ctx;

    public NativeEncoder(Model model, Context ctx) {
        this.model = model;
        this.ctx = ctx;
    }

    @Override
    public int[] tokenize(String text) {
        return ctx.tokenizePlain(text);
    }

    @Override
    public float[] encode(int[] tokens, boolean bidirectional) {
        return ctx.encode(tokens, bidirectional);
    }

    @Override
    public void truncate(int keep) {
        ctx.truncate(keep);
    }

    @Override
    public void reset() {
        ctx.resetKvCache();
    }

    @Override
    public int hiddenSize() {
        return ctx.hiddenSize();
    }

    @Override
    public int window() {
        return Math.min(ctx.contextLength(), ctx.batchSize());
    }

    public String piece(int token) {
        return ctx.piece(token);
    }

    @Override
    public void close() {
        ctx.close();
        model.close();
    }
}
