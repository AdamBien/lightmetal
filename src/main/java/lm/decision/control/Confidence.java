package lm.decision.control;

import java.util.List;

// The Strands Decider confidence formulas: a choice's normalised maximum probability, and a
// score's tightness on its ordered scale.
public final class Confidence {

    private Confidence() {
    }

    // (N * p_max - 1) / (N - 1): uniform → 0, one-hot → 1, independent of N
    public static double ofChoice(List<Double> probabilities) {
        var n = probabilities.size();
        if (n <= 1) return 1.0;
        var max = probabilities.stream().mapToDouble(Double::doubleValue).max().orElse(0.0);
        return clamp((n * max - 1.0) / (n - 1.0));
    }

    // 1 - sigma / sigma_max: mass on neighbouring levels is agreement, mass at both ends doubt
    public static double ofScore(List<Double> probabilities) {
        var n = probabilities.size();
        if (n <= 1) return 1.0;
        var total = probabilities.stream().mapToDouble(Double::doubleValue).sum();
        if (total <= 0) return 0.0;
        var mean = 0.0;
        for (var i = 0; i < n; i++) mean += i * probabilities.get(i) / total;
        var variance = 0.0;
        for (var i = 0; i < n; i++) variance += probabilities.get(i) / total * (i - mean) * (i - mean);
        var sigma = Math.sqrt(variance);
        var sigmaMax = (n - 1) / 2.0;
        return clamp((sigmaMax - sigma) / sigmaMax);
    }

    static double clamp(double v) {
        return Math.max(0.0, Math.min(1.0, v));
    }
}
