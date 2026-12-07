package lm.decision.control;

import module java.base;

import org.json.JSONObject;

// The readout's calibration: Gemma 4's logit soft-cap, the one temperature the decider was
// fitted with, and the prompt length the checkpoint was validated at. Read from the
// companion decision_config.json when present, else the published v2 values.
public record DecisionConfig(double temperature, double softcap, int maxLength) {

    public static DecisionConfig defaults() {
        return new DecisionConfig(1.5571, 30.0, 32768);
    }

    public static DecisionConfig read(Path json) {
        var d = defaults();
        if (json == null || !Files.isRegularFile(json)) return d;
        try {
            var root = new JSONObject(Files.readString(json));
            return new DecisionConfig(
                    root.optDouble("temperature", d.temperature()),
                    root.optDouble("final_logit_softcapping", d.softcap()),
                    root.optInt("max_length_validated", d.maxLength()));
        } catch (IOException e) {
            throw new IllegalStateException("cannot read " + json, e);
        }
    }
}
