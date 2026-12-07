package lm.decision.control;

import module java.base;

// The decider's answer map, applied in the training's precision:
//   z = bf16(W bf16(h))        W: [255 codes, hidden] bf16, h: the last token's hidden state
//   s = tanh(z / c) * c / T    c: the soft-cap, T: the temperature
//   p = softmax(s[:k])         over the question's own k codes
public final class Readout {

    public static final String WEIGHT = "weight";

    private final float[][] rows;

    public Readout(float[][] rows) {
        this.rows = rows;
    }

    public int codes() {
        return rows.length;
    }

    public int hiddenSize() {
        return rows.length == 0 ? 0 : rows[0].length;
    }

    public List<Double> probabilities(float[] hidden, int values, DecisionConfig config) {
        if (values > rows.length) {
            throw new IllegalArgumentException("question has " + values + " values, readout has " + rows.length + " codes");
        }
        if (hidden.length != hiddenSize()) {
            throw new IllegalStateException("hidden state has " + hidden.length + " dimensions, readout expects " + hiddenSize());
        }
        var h = new float[hidden.length];
        for (var i = 0; i < h.length; i++) h[i] = bf16(hidden[i]);
        var c = (float) config.softcap();
        var t = (float) config.temperature();
        var s = new double[values];
        var max = Double.NEGATIVE_INFINITY;
        for (var i = 0; i < values; i++) {
            var z = bf16((float) dot(rows[i], h));
            s[i] = (float) (Math.tanh(z / c) * c / t);
            max = Math.max(max, s[i]);
        }
        var sum = 0.0;
        for (var i = 0; i < values; i++) {
            s[i] = Math.exp(s[i] - max);
            sum += s[i];
        }
        var out = new ArrayList<Double>(values);
        for (var i = 0; i < values; i++) out.add(s[i] / sum);
        return out;
    }

    static double dot(float[] row, float[] hidden) {
        var acc = 0.0;
        for (var i = 0; i < row.length; i++) acc += (double) bf16(row[i]) * hidden[i];
        return acc;
    }

    // round to the nearest bf16, ties to even, held as float
    static float bf16(float x) {
        if (Float.isNaN(x)) return x;
        var u = Float.floatToRawIntBits(x) & 0xFFFFFFFFL;
        u = (u + ((u >>> 16) & 1) + 0x7FFF) & 0xFFFF0000L;
        return Float.intBitsToFloat((int) u);
    }

    public static Readout read(Path file) {
        var tensors = SafeTensors.read(file);
        var weight = tensors.get(WEIGHT);
        if (weight == null) {
            throw new IllegalStateException("readout " + file + " has no tensor '" + WEIGHT + "'; found " + tensors.keySet());
        }
        if (weight.shape().length != 2) {
            throw new IllegalStateException("readout weight must be [codes, hidden], not " + Arrays.toString(weight.shape()));
        }
        var n = weight.rows();
        var d = weight.columns();
        var rows = new float[n][d];
        for (var i = 0; i < n; i++) System.arraycopy(weight.data(), i * d, rows[i], 0, d);
        return new Readout(rows);
    }
}
