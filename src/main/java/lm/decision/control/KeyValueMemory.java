package lm.decision.control;

import module java.base;

// The keys and values one layer keeps of the sequence, in one head shared by all query heads.
// Keys are stored by token and values by feature: the order in which attention multiplies them.
final class KeyValueMemory {

    static final int TOKENS_PER_TASK = 64;
    static final int KEYS_PER_PASS = 128;

    int headSize;
    float[][] keys;
    float[][] values;
    int length;

    KeyValueMemory(int headSize) {
        this.headSize = headSize;
        this.keys = new float[0][];
        this.values = new float[headSize][0];
    }

    // tokens from `position` on replace what was remembered there: that is how a sequence is cut
    void put(int position, float[][] newKeys, float[][] newValues, int tokens) {
        length = position + tokens;
        reserve(length);
        for (var t = 0; t < tokens; t++) {
            var key = new float[headSize];
            for (var f = 0; f < headSize; f++) key[f] = newKeys[f][t];
            keys[position + t] = key;
        }
        for (var f = 0; f < headSize; f++) System.arraycopy(newValues[f], 0, values[f], position, tokens);
    }

    void reserve(int needed) {
        if (needed <= keys.length) return;
        var capacity = Math.max(needed, 2 * keys.length);
        keys = Arrays.copyOf(keys, capacity);
        for (var f = 0; f < headSize; f++) values[f] = Arrays.copyOf(values[f], capacity);
    }

    // queries[head * headSize + feature][token] against every remembered token
    float[][] attend(float[][] queries, int tokens) {
        var output = new float[queries.length][tokens];
        var heads = queries.length / headSize;
        if (tokens == 1) {
            IntStream.range(0, heads).parallel().forEach(head -> attendOnce(queries, output, head * headSize));
            return output;
        }
        var parts = Math.ceilDiv(tokens, TOKENS_PER_TASK);
        IntStream.range(0, heads * parts).parallel()
                .forEach(task -> attend(queries, output, task / parts * headSize, task % parts * TOKENS_PER_TASK, tokens));
        return output;
    }

    // A single query goes through dot products. Calling the token loops with one token would also
    // teach HotSpot that they are short, and it would stop vectorizing them for everyone.
    void attendOnce(float[][] queries, float[][] output, int head) {
        var query = new float[headSize];
        for (var f = 0; f < headSize; f++) query[f] = queries[head + f][0];
        var weights = new float[length];
        var peak = Float.NEGATIVE_INFINITY;
        for (var k = 0; k < length; k++) {
            weights[k] = Kernels.dot(keys[k], query, headSize);
            peak = Math.max(peak, weights[k]);
        }
        var sum = 0f;
        for (var k = 0; k < length; k++) {
            weights[k] = Kernels.exp(weights[k] - peak);
            sum += weights[k];
        }
        for (var f = 0; f < headSize; f++) output[head + f][0] = Kernels.dot(values[f], weights, length) / sum;
    }

    void attend(float[][] queries, float[][] output, int head, int firstToken, int tokens) {
        var count = Math.min(TOKENS_PER_TASK, tokens - firstToken);
        var query = new float[headSize][];
        for (var f = 0; f < headSize; f++) {
            query[f] = Arrays.copyOfRange(queries[head + f], firstToken, firstToken + count);
        }
        var scores = new float[length][count];
        for (var k = 0; k < length; k++) Kernels.addProducts(scores[k], keys[k], 0, query, 0, headSize, count);
        Kernels.softmax(scores, length, count);
        var mixed = new float[headSize][count];
        for (var from = 0; from < length; from += KEYS_PER_PASS) {
            var to = Math.min(from + KEYS_PER_PASS, length);
            for (var f = 0; f < headSize; f++) Kernels.addProducts(mixed[f], values[f], 0, scores, from, to, count);
        }
        for (var f = 0; f < headSize; f++) System.arraycopy(mixed[f], 0, output[head + f], firstToken, count);
    }
}
