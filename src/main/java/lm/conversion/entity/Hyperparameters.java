package lm.conversion.entity;

import module java.base;

import org.json.JSONArray;
import org.json.JSONObject;

// config.json with its text_config lifted to the root, the view the language model is
// described from. A key that is present but null counts as stated: `find` stops at it.
public record Hyperparameters(JSONObject values) {

    static final String TEXT_CONFIG = "text_config";

    public static Hyperparameters of(JSONObject config) {
        var merged = new JSONObject();
        config.keySet().forEach(key -> merged.put(key, config.get(key)));
        var text = config.optJSONObject(TEXT_CONFIG);
        if (text != null) {
            text.keySet().forEach(key -> merged.put(key, text.get(key)));
        }
        return new Hyperparameters(merged);
    }

    // the value of the first key the config states, absent when it states none or states null
    public Optional<Object> find(String... keys) {
        return Stream.of(keys)
                .filter(values::has)
                .findFirst()
                .flatMap(this::get);
    }

    public Optional<Object> get(String key) {
        return values.isNull(key) ? Optional.empty() : Optional.of(values.get(key));
    }

    public boolean states(String key) {
        return !values.isNull(key);
    }

    public Number number(String key) {
        return get(key)
                .filter(Number.class::isInstance)
                .map(Number.class::cast)
                .orElseThrow(() -> new IllegalStateException("config.json states no number for " + key));
    }

    public Number number(String key, Number fallback) {
        return states(key) ? number(key) : fallback;
    }

    public Optional<Number> findNumber(String... keys) {
        return find(keys)
                .filter(Number.class::isInstance)
                .map(Number.class::cast);
    }

    public JSONObject object(String key) {
        var object = values.optJSONObject(key);
        return object == null ? new JSONObject() : object;
    }

    public JSONArray array(String key) {
        var array = values.optJSONArray(key);
        if (array == null) throw new IllegalStateException("config.json states no list for " + key);
        return array;
    }
}
