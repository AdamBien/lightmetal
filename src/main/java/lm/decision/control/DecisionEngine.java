package lm.decision.control;

import module java.base;

import lm.decision.entity.Answer;
import lm.decision.entity.Decision;
import lm.decision.entity.DecisionEvent;
import lm.decision.entity.DecisionRequest;
import lm.decision.entity.PassEvent;
import lm.logging.control.Log;

// One loaded decider: validates a request, renders and checks every prompt before any model
// work, encodes the state once, and reads each question's answer off that encoding.
public final class DecisionEngine implements AutoCloseable {

    static final String STATE = "state";

    private final String model;
    private final Encoder encoder;
    private final Readout readout;
    private final DecisionConfig config;
    private boolean closed;

    public DecisionEngine(String model, Encoder encoder, Readout readout, DecisionConfig config) {
        if (readout.hiddenSize() != encoder.hiddenSize()) {
            throw new IllegalStateException("readout does not fit the decoder: readout width "
                    + readout.hiddenSize() + ", decoder hidden size " + encoder.hiddenSize());
        }
        if (readout.codes() != Codes.ALL.size()) {
            throw new IllegalStateException("readout does not fit the decoder: " + readout.codes()
                    + " codes, expected " + Codes.ALL.size());
        }
        this.model = model;
        this.encoder = encoder;
        this.readout = readout;
        this.config = config;
    }

    public String model() {
        return model;
    }

    public int window() {
        return Math.min(encoder.window(), config.maxLength());
    }

    public synchronized Decision decide(DecisionRequest request) {
        var start = System.nanoTime();
        if (closed) {
            throw new IllegalStateException("no decider loaded (" + model + " was unloaded)");
        }
        var event = new DecisionEvent();
        event.begin();
        RequestValidation.validate(request);
        var stateTokens = DecisionPrompt.encode(DecisionPrompt.statePart(request.state()), encoder::tokenize);
        var questionTokens = new LinkedHashMap<String, int[]>();
        var window = window();
        var total = stateTokens.length;
        request.questions().forEach((name, question) -> {
            var tokens = DecisionPrompt.encode(DecisionPrompt.questionPart(question), encoder::tokenize);
            var prompt = stateTokens.length + tokens.length;
            if (prompt > window) {
                throw new IllegalArgumentException("question '" + name + "': prompt of " + prompt + " tokens ("
                        + stateTokens.length + " state + " + tokens.length + " question) exceeds the limit of "
                        + window + " tokens");
            }
            questionTokens.put(name, tokens);
        });
        for (var tokens : questionTokens.values()) total += tokens.length;

        encoder.reset();
        var statePass = new PassEvent();
        statePass.begin();
        encoder.remember(stateTokens);
        record(statePass, STATE, stateTokens.length, 0);
        var answers = new ArrayList<Answer>(questionTokens.size());
        for (var e : questionTokens.entrySet()) {
            var question = request.questions().get(e.getKey());
            var questionPass = new PassEvent();
            questionPass.begin();
            var hidden = encoder.encode(e.getValue(), true);
            record(questionPass, question.type(), e.getValue().length, stateTokens.length);
            var probabilities = readout.probabilities(hidden, question.options().size(), config);
            answers.add(new Answer(e.getKey(), question, probabilities));
            encoder.truncate(stateTokens.length);
        }
        var latencyMs = (System.nanoTime() - start) / 1_000_000.0;
        Log.debug("[decision] " + answers.size() + " answers, " + total + " tokens, " + latencyMs + " ms");
        event.model = model;
        event.encoder = encoder.getClass().getSimpleName();
        event.questions = answers.size();
        event.inputTokens = total;
        event.commit();
        return new Decision(model, answers, total, latencyMs);
    }

    static void record(PassEvent pass, String subject, int tokens, int rememberedTokens) {
        pass.subject = subject;
        pass.tokens = tokens;
        pass.rememberedTokens = rememberedTokens;
        pass.commit();
    }

    @Override
    public synchronized void close() {
        if (closed) return;
        closed = true;
        encoder.close();
    }
}
