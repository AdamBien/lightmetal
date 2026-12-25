package lm.decision.control;

import module java.base;

// One decoder layer of Gemma 4 with a per-layer input. A layer beyond the first `ownKeys` layers
// has no keys and values: it reads those of the last layer of its kind that has.
record GemmaLayer(int index, int headSize, Rotation rotation, Optional<KeyValues> keyValues,
                  float[] attentionNorm, WeightMatrix query, float[] queryNorm, WeightMatrix output, float[] postAttentionNorm,
                  float[] feedForwardNorm, WeightMatrix gate, WeightMatrix up, WeightMatrix down, float[] postFeedForwardNorm,
                  WeightMatrix inputGate, WeightMatrix inputProjection, float[] postInputNorm, float scale) {

    record KeyValues(WeightMatrix key, float[] keyNorm, WeightMatrix value, float[] valueNorm) {
    }

    static GemmaLayer of(GGUFWeights weights, GemmaShape shape, int index) {
        var block = "blk." + index + ".";
        var hidden = shape.hiddenSize();
        var head = shape.headSize(index);
        var width = weights.number("gemma4.feed_forward_length", index);
        return new GemmaLayer(index, head, shape.rotation(index),
                index < shape.ownKeys() ? Optional.of(keyValues(weights, block, head, hidden)) : Optional.empty(),
                weights.vector(block + "attn_norm.weight", hidden),
                weights.matrix(block + "attn_q.weight", shape.heads() * head, hidden),
                weights.vector(block + "attn_q_norm.weight", head),
                weights.matrix(block + "attn_output.weight", hidden, shape.heads() * head),
                weights.vector(block + "post_attention_norm.weight", hidden),
                weights.vector(block + "ffn_norm.weight", hidden),
                weights.matrix(block + "ffn_gate.weight", width, hidden),
                weights.matrix(block + "ffn_up.weight", width, hidden),
                weights.matrix(block + "ffn_down.weight", hidden, width),
                weights.vector(block + "post_ffw_norm.weight", hidden),
                weights.matrix(block + "inp_gate.weight", shape.layerInputSize(), hidden),
                weights.matrix(block + "proj.weight", hidden, shape.layerInputSize()),
                weights.vector(block + "post_norm.weight", hidden),
                weights.vector(block + "layer_output_scale.weight", 1)[0]);
    }

    static KeyValues keyValues(GGUFWeights weights, String block, int head, int hidden) {
        var ones = new float[head];
        Arrays.fill(ones, 1);
        return new KeyValues(weights.matrix(block + "attn_k.weight", head, hidden),
                weights.vector(block + "attn_k_norm.weight", head),
                weights.matrix(block + "attn_v.weight", head, hidden), ones);
    }

    // the keys and values of a slab's tokens, appended to the layer's memory
    void remember(Slab slab, KeyValueMemory memory, float epsilon) {
        var own = keyValues.orElseThrow();
        var normed = normed(slab, attentionNorm, epsilon);
        var keys = own.key().multiply(normed, slab.tokens());
        Kernels.rmsNorm(keys, 0, own.keyNorm(), epsilon, slab.tokens());
        rotation.apply(keys, 0, slab.position(), slab.tokens());
        var values = own.value().multiply(normed, slab.tokens());
        Kernels.rmsNorm(values, 0, own.valueNorm(), epsilon, slab.tokens());
        memory.put(slab.position(), keys, values, slab.tokens());
    }

    // moves a slab through the layer; every token attends to every remembered one
    void apply(Slab slab, KeyValueMemory memory, float[][] layerInput, float epsilon) {
        var tokens = slab.tokens();
        var queries = query.multiply(normed(slab, attentionNorm, epsilon), tokens);
        for (var from = 0; from < queries.length; from += headSize) {
            Kernels.rmsNorm(queries, from, queryNorm, epsilon, tokens);
            rotation.apply(queries, from, slab.position(), tokens);
        }
        addNormed(slab, output.multiply(memory.attend(queries, tokens), tokens), postAttentionNorm, epsilon);

        var normed = normed(slab, feedForwardNorm, epsilon);
        var gated = gate.multiply(normed, tokens);
        var raised = up.multiply(normed, tokens);
        activate(gated, raised, tokens);
        addNormed(slab, down.multiply(gated, tokens), postFeedForwardNorm, epsilon);

        var gatedInput = inputGate.multiply(slab.hidden(), tokens);
        activate(gatedInput, layerInput, tokens);
        addNormed(slab, inputProjection.multiply(gatedInput, tokens), postInputNorm, epsilon);

        for (var feature : slab.hidden()) Kernels.scale(feature, scale, tokens);
    }

    static float[][] normed(Slab slab, float[] norm, float epsilon) {
        var copy = Stream.of(slab.hidden()).map(float[]::clone).toArray(float[][]::new);
        Kernels.rmsNorm(copy, 0, norm, epsilon, slab.tokens());
        return copy;
    }

    static void addNormed(Slab slab, float[][] change, float[] norm, float epsilon) {
        Kernels.rmsNorm(change, 0, norm, epsilon, slab.tokens());
        for (var f = 0; f < change.length; f++) Kernels.add(slab.hidden()[f], change[f], slab.tokens());
    }

    static void activate(float[][] gated, float[][] factors, int tokens) {
        IntStream.range(0, gated.length).parallel().forEach(f -> {
            Kernels.gelu(gated[f], tokens);
            Kernels.multiply(gated[f], factors[f], tokens);
        });
    }
}
