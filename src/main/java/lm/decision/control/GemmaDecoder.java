package lm.decision.control;

import module java.base;

// Gemma 4 E2B's text decoder in plain Java, with the decider's attention: every token sees the
// whole remembered sequence and all tokens encoded with it, on every layer and without a window.
final class GemmaDecoder {

    static final int TOKENS_PER_SLAB = 256;

    GemmaShape shape;
    WeightMatrix tokenEmbeddings;
    WeightMatrix layerEmbeddings;
    WeightMatrix layerProjection;
    float[] layerInputNorm;
    float[] outputNorm;
    List<GemmaLayer> layers;
    List<KeyValueMemory> memories;
    int length;

    GemmaDecoder(GGUFWeights weights) {
        this.shape = GemmaShape.of(weights);
        var vocabulary = weights.array("tokenizer.ggml.tokens").length;
        var hidden = shape.hiddenSize();
        var layerInputs = shape.layers() * shape.layerInputSize();
        this.tokenEmbeddings = weights.matrix("token_embd.weight", vocabulary, hidden);
        this.layerEmbeddings = weights.matrix("per_layer_token_embd.weight", vocabulary, layerInputs);
        this.layerProjection = weights.matrix("per_layer_model_proj.weight", layerInputs, hidden);
        this.layerInputNorm = weights.vector("per_layer_proj_norm.weight", shape.layerInputSize());
        this.outputNorm = weights.vector("output_norm.weight", hidden);
        this.layers = IntStream.range(0, shape.layers()).mapToObj(i -> GemmaLayer.of(weights, shape, i)).toList();
        this.memories = IntStream.range(0, shape.ownKeys()).mapToObj(i -> new KeyValueMemory(shape.headSize(i))).toList();
    }

    int hiddenSize() {
        return shape.hiddenSize();
    }

    void truncate(int keep) {
        length = Math.min(length, keep);
    }

    // appends the tokens and returns the last one's hidden state after the output norm; the layers
    // without own keys leave nothing behind, so only the token that is read goes through them
    float[] encode(int[] tokens) {
        var last = remember(tokens).getLast().lastToken();
        for (var layer : layers.subList(shape.ownKeys(), shape.layers())) {
            var memory = memories.get(shape.keySource(layer.index()));
            layer.apply(last, memory, layerInput(last, layer.index()), shape.epsilon());
        }
        Kernels.rmsNorm(last.hidden(), 0, outputNorm, shape.epsilon(), 1);
        return WeightMatrix.firstToken(last.hidden());
    }

    // appends the tokens' keys and values
    List<Slab> remember(int[] tokens) {
        var slabs = slabs(tokens);
        for (var layer : layers.subList(0, shape.ownKeys())) {
            var memory = memories.get(layer.index());
            // all keys first: a token also attends to the slabs behind its own
            slabs.forEach(slab -> layer.remember(slab, memory, shape.epsilon()));
            slabs.forEach(slab -> layer.apply(slab, memory, layerInput(slab, layer.index()), shape.epsilon()));
        }
        length += tokens.length;
        return slabs;
    }

    List<Slab> slabs(int[] tokens) {
        return IntStream.iterate(0, from -> from < tokens.length, from -> from + TOKENS_PER_SLAB)
                .mapToObj(from -> slab(length + from,
                        Arrays.copyOfRange(tokens, from, Math.min(from + TOKENS_PER_SLAB, tokens.length))))
                .toList();
    }

    Slab slab(int position, int[] ids) {
        var scale = (float) Math.sqrt(hiddenSize());
        var embeddings = byFeature(ids, hiddenSize(), scale, tokenEmbeddings::row);
        return new Slab(position, ids, embeddings, Stream.of(embeddings).map(float[]::clone).toArray(float[][]::new));
    }

    // what a layer is told about its tokens: their own embedding for this layer plus a projection
    // of the token embeddings
    float[][] layerInput(Slab slab, int layer) {
        var size = shape.layerInputSize();
        var from = layer * size;
        var input = layerProjection.multiply(slab.embeddings(), slab.tokens(), from, size);
        for (var feature : input) Kernels.scale(feature, (float) (1 / Math.sqrt(hiddenSize())), slab.tokens());
        Kernels.rmsNorm(input, 0, layerInputNorm, shape.epsilon(), slab.tokens());
        var own = byFeature(slab.ids(), size, (float) Math.sqrt(size), id -> layerEmbeddings.row(id, from, size));
        for (var f = 0; f < size; f++) {
            Kernels.add(input[f], own[f], slab.tokens());
            Kernels.scale(input[f], (float) Math.sqrt(0.5), slab.tokens());
        }
        return input;
    }

    static float[][] byFeature(int[] ids, int size, float scale, IntFunction<float[]> row) {
        var values = new float[size][ids.length];
        for (var t = 0; t < ids.length; t++) {
            var token = row.apply(ids[t]);
            for (var f = 0; f < size; f++) values[f][t] = scale * token[f];
        }
        return values;
    }
}
