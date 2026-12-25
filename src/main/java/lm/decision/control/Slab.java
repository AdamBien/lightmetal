package lm.decision.control;

// Consecutive tokens that move through a layer together: hidden[feature][token], the first token
// at `position` of the sequence. `embeddings` are the hidden states before the first layer.
record Slab(int position, int[] ids, float[][] embeddings, float[][] hidden) {

    int tokens() {
        return ids.length;
    }

    Slab lastToken() {
        var last = tokens() - 1;
        return new Slab(position + last, new int[]{ids[last]}, token(embeddings, last), token(hidden, last));
    }

    static float[][] token(float[][] values, int token) {
        var single = new float[values.length][1];
        for (var f = 0; f < single.length; f++) single[f][0] = values[f][token];
        return single;
    }
}
