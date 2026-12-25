package lm.decision.control;

import module java.base;

// The dimensions a Gemma 4 GGUF states. The Java decoder runs the E2B layout: no experts, one
// key-value head, an input per layer. Any other layout is refused, never approximated.
record GemmaShape(int hiddenSize, int heads, int layerInputSize, float epsilon, boolean[] sliding, int ownKeys,
                  int fullHeadSize, int slidingHeadSize, Rotation fullRotation, Rotation slidingRotation) {

    static final String ARCHITECTURE = "gemma4";

    static GemmaShape of(GGUFWeights weights) {
        var architecture = weights.metadata().architecture().orElse("unknown");
        if (!ARCHITECTURE.equals(architecture)) {
            throw unsupported(weights, "architecture " + architecture);
        }
        var pattern = weights.array("gemma4.attention.sliding_window_pattern");
        var sliding = new boolean[weights.number("gemma4.block_count")];
        for (var i = 0; i < sliding.length; i++) sliding[i] = (Boolean) pattern[i];
        for (var i = 0; i < sliding.length; i++) {
            var keyHeads = weights.number("gemma4.attention.head_count_kv", i);
            if (keyHeads != 1) throw unsupported(weights, keyHeads + " key-value heads");
        }
        if (weights.metadata().integer("gemma4.expert_count").orElse(0) > 0) throw unsupported(weights, "experts");
        var layerInput = weights.number("gemma4.embedding_length_per_layer_input");
        if (layerInput == 0) throw unsupported(weights, "no per-layer input");
        var fullHead = weights.number("gemma4.attention.key_length");
        var slidingHead = weights.number("gemma4.attention.key_length_swa");
        var evenly = new float[slidingHead / 2];
        Arrays.fill(evenly, 1);
        return new GemmaShape(weights.number("gemma4.embedding_length"),
                weights.number("gemma4.attention.head_count"), layerInput,
                weights.decimal("gemma4.attention.layer_norm_rms_epsilon"), sliding,
                sliding.length - weights.number("gemma4.attention.shared_kv_layers"), fullHead, slidingHead,
                Rotation.of(fullHead, weights.decimal("gemma4.rope.freq_base"),
                        weights.vector("rope_freqs.weight", fullHead / 2)),
                Rotation.of(slidingHead, weights.decimal("gemma4.rope.freq_base_swa"), evenly));
    }

    static IllegalStateException unsupported(GGUFWeights weights, String found) {
        return new IllegalStateException("cannot load decoder %s: the Java decoder runs Gemma 4 E2B only, found %s"
                .formatted(weights.file(), found));
    }

    int layers() {
        return sliding.length;
    }

    int headSize(int layer) {
        return sliding[layer] ? slidingHeadSize : fullHeadSize;
    }

    Rotation rotation(int layer) {
        return sliding[layer] ? slidingRotation : fullRotation;
    }

    // the layer whose keys and values a layer reads: its own, or the last own ones of its kind
    int keySource(int layer) {
        if (layer < ownKeys) return layer;
        return IntStream.iterate(ownKeys - 1, i -> i - 1).limit(ownKeys)
                .filter(i -> sliding[i] == sliding[layer])
                .findFirst()
                .orElseThrow();
    }
}
