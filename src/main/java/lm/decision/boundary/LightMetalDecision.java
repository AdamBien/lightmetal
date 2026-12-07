package lm.decision.boundary;

import module java.base;

import lm.catalog.boundary.ModelCatalog;
import lm.configuration.control.ZCfg;
import lm.decision.control.DecisionProtocol;
import lm.logging.control.Log;

/**
 * Zero-coupling embedding boundary for decisions: a plain {@code Function<String, String>}
 * — a Strands Decider request in, its response out, both as JSON text. Hosts (e.g. a local
 * zsmith agent) discover it via {@link java.util.ServiceLoader} under
 * {@code java.util.function.Function} and drive it through {@code String} alone, never
 * importing {@code lm.*} types.
 *
 * <p>Holds a single-decider session: the first {@link #apply} fixes the decider, a later call
 * naming a different one swaps it (close old, load new). {@code apply} is serialized — one
 * native context, one in-flight request.
 */
public final class LightMetalDecision implements Function<String, String>, AutoCloseable {

    public interface Loader {
        Decider load(Path gguf);
    }

    private final Loader loader;
    Decider decider;
    Path loadedPath;

    public LightMetalDecision() {
        this(Decider::load);
        ZCfg.loadAndPublish("lightmetal");
    }

    public LightMetalDecision(Loader loader) {
        this.loader = loader;
    }

    @Override
    public synchronized String apply(String requestJson) {
        var modelName = DecisionProtocol.model(requestJson).orElseGet(() -> ZCfg.string("model"));
        if (modelName == null || modelName.isBlank()) {
            throw new IllegalStateException(
                    "no decider specified — set `model` in the request payload or in ~/.lightmetal/app.properties");
        }
        ensureLoaded(ModelCatalog.resolve(modelName));
        var request = DecisionProtocol.parse(requestJson);
        return DecisionProtocol.toJson(decider.decide(request)).toString();
    }

    @Override
    public synchronized void close() {
        if (decider == null) return;
        decider.close();
        decider = null;
        loadedPath = null;
    }

    void ensureLoaded(Path modelPath) {
        if (decider != null && modelPath.equals(loadedPath)) return;
        if (decider != null) {
            Log.system("[swapping decider %s -> %s]".formatted(loadedPath, modelPath));
            decider.close();
            decider = null;
        }
        decider = loader.load(modelPath);
        loadedPath = modelPath;
    }
}
