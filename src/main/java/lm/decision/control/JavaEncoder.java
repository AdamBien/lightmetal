package lm.decision.control;

import module java.base;

// The Encoder without llama.cpp: tokenizer and decoder in plain Java on the CPU, over the same
// GGUF file. Needs no native library and no JVM flags.
public final class JavaEncoder implements Encoder {

    BpeTokenizer tokenizer;
    GemmaDecoder decoder;
    int window;

    JavaEncoder(BpeTokenizer tokenizer, GemmaDecoder decoder, int window) {
        this.tokenizer = tokenizer;
        this.decoder = decoder;
        this.window = window;
    }

    public static JavaEncoder load(Path gguf, int window) {
        var weights = GGUFWeights.open(gguf);
        var tokenizer = BpeTokenizer.of(weights.array("tokenizer.ggml.tokens"), weights.array("tokenizer.ggml.merges"));
        return new JavaEncoder(tokenizer, new GemmaDecoder(weights), window);
    }

    public String piece(int token) {
        return tokenizer.piece(token);
    }

    @Override
    public int[] tokenize(String text) {
        return tokenizer.tokenize(text);
    }

    @Override
    public float[] encode(int[] tokens, boolean bidirectional) {
        if (!bidirectional) throw new IllegalArgumentException("the Java decoder attends in both directions only");
        if (tokens.length == 0) throw new IllegalArgumentException("encode: no tokens");
        return decoder.encode(tokens);
    }

    @Override
    public void remember(int[] tokens) {
        decoder.remember(tokens);
    }

    @Override
    public void truncate(int keep) {
        decoder.truncate(keep);
    }

    @Override
    public void reset() {
        decoder.truncate(0);
    }

    @Override
    public int hiddenSize() {
        return decoder.hiddenSize();
    }

    @Override
    public int window() {
        return window;
    }

    // the file mappings go with the last reference to them
    @Override
    public void close() {
        decoder = null;
        tokenizer = null;
    }
}
