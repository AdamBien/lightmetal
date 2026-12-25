package lm.decision.control;

// Rotary position embedding of one kind of layer: a frequency per feature pair of a head,
// zero for the pairs Gemma 4 leaves unrotated on its full-attention layers.
record Rotation(double[] frequencies) {

    static Rotation of(int headSize, double base, float[] divisors) {
        var frequencies = new double[headSize / 2];
        for (var pair = 0; pair < frequencies.length; pair++) {
            frequencies[pair] = 1 / (Math.pow(base, 2.0 * pair / headSize) * divisors[pair]);
        }
        return new Rotation(frequencies);
    }

    // rotates the head whose features start at `from`; the pair of feature i is i + half a head
    void apply(float[][] values, int from, int position, int tokens) {
        var cos = new float[tokens];
        var sin = new float[tokens];
        for (var pair = 0; pair < frequencies.length; pair++) {
            for (var t = 0; t < tokens; t++) {
                var angle = (position + t) * frequencies[pair];
                cos[t] = (float) Math.cos(angle);
                sin[t] = (float) Math.sin(angle);
            }
            Kernels.rotate(values[from + pair], values[from + pair + frequencies.length], cos, sin, tokens);
        }
    }
}
