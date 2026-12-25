package lm.decision.control;

import java.util.Arrays;

// The arithmetic of a forward pass. Activations are stored feature-major — values[feature][token] —
// so every inner loop runs over tokens with one shared index. That is the shape HotSpot vectorizes
// without the incubating Vector API, which an executable JAR cannot enable for itself.
interface Kernels {

    // 2^23 * 1.5: adding it rounds a float to an integer held in the low mantissa bits
    float ROUNDING = 12582912f;
    float LOG2_E = 1.44269504f;
    float LN2_HIGH = 0.693359375f;
    float LN2_LOW = -2.12194440e-4f;
    float SMALLEST_EXPONENT = -87f;
    float LARGEST_EXPONENT = 88f;
    int EXPONENT_BITS = 23;
    int ONE_BITS = 0x3F800000;

    // target[token] += sum over i of factors[start + i] * values[i][token], for i in [from, to)
    static void addProducts(float[] target, float[] factors, int start, float[][] values, int from, int to, int tokens) {
        var i = from;
        for (; i + 8 <= to; i += 8) {
            add8(target, values[i], values[i + 1], values[i + 2], values[i + 3],
                    values[i + 4], values[i + 5], values[i + 6], values[i + 7],
                    factors[start + i], factors[start + i + 1], factors[start + i + 2], factors[start + i + 3],
                    factors[start + i + 4], factors[start + i + 5], factors[start + i + 6], factors[start + i + 7], tokens);
        }
        for (; i < to; i++) add1(target, values[i], factors[start + i], tokens);
    }

    static void add8(float[] target, float[] v0, float[] v1, float[] v2, float[] v3,
                     float[] v4, float[] v5, float[] v6, float[] v7,
                     float f0, float f1, float f2, float f3,
                     float f4, float f5, float f6, float f7, int tokens) {
        for (var t = 0; t < tokens; t++) {
            target[t] = Math.fma(f7, v7[t], Math.fma(f6, v6[t], Math.fma(f5, v5[t], Math.fma(f4, v4[t],
                    Math.fma(f3, v3[t], Math.fma(f2, v2[t], Math.fma(f1, v1[t], Math.fma(f0, v0[t], target[t]))))))));
        }
    }

    static void add1(float[] target, float[] values, float factor, int tokens) {
        for (var t = 0; t < tokens; t++) target[t] = Math.fma(factor, values[t], target[t]);
    }

    // eight independent sums, because a single one would wait for each addition to finish
    static float dot(float[] a, float[] b, int length) {
        float s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0;
        var i = 0;
        for (; i + 8 <= length; i += 8) {
            s0 = Math.fma(a[i], b[i], s0);
            s1 = Math.fma(a[i + 1], b[i + 1], s1);
            s2 = Math.fma(a[i + 2], b[i + 2], s2);
            s3 = Math.fma(a[i + 3], b[i + 3], s3);
            s4 = Math.fma(a[i + 4], b[i + 4], s4);
            s5 = Math.fma(a[i + 5], b[i + 5], s5);
            s6 = Math.fma(a[i + 6], b[i + 6], s6);
            s7 = Math.fma(a[i + 7], b[i + 7], s7);
        }
        for (; i < length; i++) s0 = Math.fma(a[i], b[i], s0);
        return s0 + s1 + s2 + s3 + s4 + s5 + s6 + s7;
    }

    static void add(float[] target, float[] values, int tokens) {
        for (var t = 0; t < tokens; t++) target[t] += values[t];
    }

    static void multiply(float[] target, float[] values, int tokens) {
        for (var t = 0; t < tokens; t++) target[t] *= values[t];
    }

    static void scale(float[] target, float factor, int tokens) {
        for (var t = 0; t < tokens; t++) target[t] *= factor;
    }

    static void max(float[] target, float[] values, int tokens) {
        for (var t = 0; t < tokens; t++) target[t] = Math.max(target[t], values[t]);
    }

    // root-mean-square norm of each token over the features [from, from + weight.length)
    static void rmsNorm(float[][] values, int from, float[] weight, float epsilon, int tokens) {
        var squares = new float[tokens];
        for (var f = 0; f < weight.length; f++) addSquares(squares, values[from + f], tokens);
        for (var t = 0; t < tokens; t++) squares[t] = (float) (1 / Math.sqrt(squares[t] / weight.length + epsilon));
        for (var f = 0; f < weight.length; f++) scaleEach(values[from + f], squares, weight[f], tokens);
    }

    static void addSquares(float[] target, float[] values, int tokens) {
        for (var t = 0; t < tokens; t++) target[t] = Math.fma(values[t], values[t], target[t]);
    }

    static void scaleEach(float[] target, float[] factors, float factor, int tokens) {
        for (var t = 0; t < tokens; t++) target[t] *= factors[t] * factor;
    }

    // rotates the pair (low, high) of each token by its own angle
    static void rotate(float[] low, float[] high, float[] cos, float[] sin, int tokens) {
        for (var t = 0; t < tokens; t++) {
            var x = low[t];
            var y = high[t];
            low[t] = x * cos[t] - y * sin[t];
            high[t] = y * cos[t] + x * sin[t];
        }
    }

    // turns the scores of each token over all keys into weights that sum to 1
    static void softmax(float[][] scores, int keys, int tokens) {
        var peak = new float[tokens];
        Arrays.fill(peak, Float.NEGATIVE_INFINITY);
        for (var k = 0; k < keys; k++) max(peak, scores[k], tokens);
        var sum = new float[tokens];
        for (var k = 0; k < keys; k++) {
            expOfDifference(scores[k], peak, tokens);
            add(sum, scores[k], tokens);
        }
        for (var t = 0; t < tokens; t++) sum[t] = 1 / sum[t];
        for (var k = 0; k < keys; k++) multiply(scores[k], sum, tokens);
    }

    static void expOfDifference(float[] values, float[] subtrahend, int tokens) {
        for (var t = 0; t < tokens; t++) values[t] = exp(values[t] - subtrahend[t]);
    }

    // the tanh approximation of GELU, with 1 + tanh(u) written as 2 / (1 + exp(-2u))
    static void gelu(float[] values, int tokens) {
        var slope = (float) (-2 * Math.sqrt(2 / Math.PI));
        for (var t = 0; t < tokens; t++) {
            var x = values[t];
            values[t] = x / (1 + exp(slope * (x + 0.044715f * x * x * x)));
        }
    }

    // Cephes' single-precision exp without a branch, so that loops around it still vectorize
    static float exp(float x) {
        var bounded = Math.max(SMALLEST_EXPONENT, Math.min(LARGEST_EXPONENT, x));
        var shifted = Math.fma(bounded, LOG2_E, ROUNDING);
        var exponent = shifted - ROUNDING;
        var r = Math.fma(exponent, -LN2_LOW, Math.fma(exponent, -LN2_HIGH, bounded));
        var p = Math.fma(1.9875691500e-4f, r, 1.3981999507e-3f);
        p = Math.fma(p, r, 8.3334519073e-3f);
        p = Math.fma(p, r, 4.1665795894e-2f);
        p = Math.fma(p, r, 1.6666665459e-1f);
        p = Math.fma(p, r, 5.0000001201e-1f);
        p = Math.fma(p, r * r, r + 1);
        return p * Float.intBitsToFloat((Float.floatToRawIntBits(shifted) << EXPONENT_BITS) + ONE_BITS);
    }
}
