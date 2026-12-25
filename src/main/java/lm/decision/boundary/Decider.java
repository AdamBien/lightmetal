package lm.decision.boundary;

import module java.base;

import lm.backend.control.Model;
import lm.configuration.control.ZCfg;
import lm.configuration.entity.ContextParams;
import lm.decision.control.Codes;
import lm.decision.control.Companion;
import lm.decision.control.DecisionConfig;
import lm.decision.control.DecisionEngine;
import lm.decision.control.Encoder;
import lm.decision.control.JavaEncoder;
import lm.decision.control.NativeEncoder;
import lm.decision.control.Readout;
import lm.decision.entity.DeciderLoadEvent;
import lm.decision.entity.Decision;
import lm.decision.entity.DecisionRequest;
import lm.inspection.boundary.Inspector;
import lm.inspection.entity.GGUFMetadata;
import lm.logging.control.Log;

// A loaded Strands Decider: the decoder GGUF, its companion readout, and the single decoding
// session that answers requests one at a time.
public final class Decider implements AutoCloseable {

    public static final String CONTEXT_LENGTH = "decision.context.length";
    public static final String ENCODER = "decision.encoder";
    static final String NATIVE = "native";
    static final String JAVA = "java";
    static final int DEFAULT_CONTEXT_LENGTH = 8192;
    static final long NO_SLIDING_WINDOW = 1_000_000_000L;

    private final DecisionEngine engine;

    public Decider(DecisionEngine engine) {
        this.engine = engine;
    }

    public static Decider load(Path gguf) {
        var event = new DeciderLoadEvent();
        event.begin();
        if (!Files.isRegularFile(gguf)) {
            throw new IllegalStateException("decoder not found: " + gguf);
        }
        var readoutPath = Companion.readout(gguf);
        if (!Files.isRegularFile(readoutPath)) {
            throw new IllegalStateException("readout missing: expected " + readoutPath + " beside " + gguf.getFileName());
        }
        var readout = Readout.read(readoutPath);
        var config = DecisionConfig.read(Companion.config(gguf));
        var metadata = metadata(gguf);
        var name = metadata.name().orElse(Companion.base(gguf));
        var arch = metadata.architecture().orElse("gemma4");
        var choice = ZCfg.string(ENCODER, NATIVE);
        Log.system("[decider] " + name + ": readout " + readout.codes() + "x" + readout.hiddenSize()
                + ", temperature " + config.temperature() + ", soft-cap " + config.softcap() + ", encoder " + choice);
        var window = ZCfg.integer(CONTEXT_LENGTH, DEFAULT_CONTEXT_LENGTH);
        var decider = switch (choice) {
            case NATIVE -> {
                // the v2 recipe attends without Gemma 4's sliding window on every layer
                var model = new Model(gguf, Map.of(arch + ".attention.sliding_window", NO_SLIDING_WINDOW));
                var encoder = new NativeEncoder(model, model.newContext(new ContextParams(window, window)));
                yield decider(name, encoder, encoder::piece, readout, config);
            }
            case JAVA -> {
                var encoder = JavaEncoder.load(gguf, window);
                yield decider(name, encoder, encoder::piece, readout, config);
            }
            default -> throw new IllegalStateException(
                    ENCODER + " is '" + choice + "', expected " + NATIVE + " or " + JAVA);
        };
        event.model = gguf.getFileName().toString();
        event.encoder = choice;
        event.contextLength = decider.engine().window();
        event.commit();
        return decider;
    }

    static Decider decider(String name, Encoder encoder, IntFunction<String> pieces, Readout readout, DecisionConfig config) {
        try {
            verifyVocabulary(encoder, pieces);
            var engine = new DecisionEngine(name, encoder, readout, config);
            Log.progressDone();
            return new Decider(engine);
        } catch (RuntimeException e) {
            encoder.close();
            throw e;
        }
    }

    public Decision decide(DecisionRequest request) {
        return engine.decide(request);
    }

    public DecisionEngine engine() {
        return engine;
    }

    public String name() {
        return engine.model();
    }

    @Override
    public void close() {
        engine.close();
    }

    // the prompt and the readout assume Gemma 4's vocabulary: the control ids and one token
    // per answer code
    static void verifyVocabulary(Encoder encoder, IntFunction<String> pieces) {
        var controls = Map.of(Codes.BOS, "<bos>", Codes.TURN_OPEN, "<|turn>", Codes.TURN_CLOSE, "<turn|>");
        controls.forEach((id, expected) -> {
            var piece = pieces.apply(id);
            if (!expected.equals(piece)) {
                throw new IllegalStateException("readout does not fit the decoder: token " + id
                        + " is '" + piece + "', the decider prompt expects '" + expected + "'");
            }
        });
        for (var code : Codes.ALL) {
            if (encoder.tokenize(code).length != 1) {
                throw new IllegalStateException("readout does not fit the decoder: answer code '" + code
                        + "' is not one token in this vocabulary");
            }
        }
    }

    static GGUFMetadata metadata(Path gguf) {
        try {
            return Inspector.inspect(gguf);
        } catch (RuntimeException e) {
            Log.system("[decider] could not read metadata: " + e.getMessage());
            return GGUFMetadata.empty();
        }
    }
}
