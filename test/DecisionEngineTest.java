import lm.configuration.control.ZCfg;
import lm.decision.control.Codes;
import lm.decision.control.DecisionConfig;
import lm.decision.control.DecisionEngine;
import lm.decision.control.DecisionPrompt;
import lm.decision.control.Encoder;
import lm.decision.control.Readout;
import lm.decision.entity.DecisionRequest;
import lm.decision.entity.Question;

// R1.3, R2, R3.8, R3.9 and R5.1 through the engine, over a fake decoder: one token per
// character, a 4-dimensional hidden state the test chooses, and a readout whose code k reads
// hidden dimension k mod 4.
static final int HIDDEN = 4;

void main() throws Exception {
    ZCfg.load("lightmetal-tests-no-such-file");
    r1_3ReadoutMustFit();
    r2Decide();
    r2_6Repeatable();
    r2_7Serialized();
    r3_8Oversize();
    r3_9Unloaded();
    r5_1Unload();
    IO.println("[ok] decision engine");
}

void r1_3ReadoutMustFit() {
    try {
        new DecisionEngine("fake", new FakeEncoder(1000), readout(HIDDEN + 1), DecisionConfig.defaults());
        throw new AssertionError("R1.3 — a readout wider than the decoder must be refused");
    } catch (IllegalStateException e) {
        assert e.getMessage().contains("does not fit") && e.getMessage().contains("5") && e.getMessage().contains("4")
                : "R1.3 — mismatch not named: " + e.getMessage();
    }
    try {
        new DecisionEngine("fake", new FakeEncoder(1000), new Readout(new float[10][HIDDEN]), DecisionConfig.defaults());
        throw new AssertionError("R1.3 — a readout with too few codes must be refused");
    } catch (IllegalStateException e) {
        assert e.getMessage().contains("does not fit") : "R1.3 — " + e.getMessage();
    }
}

void r2Decide() {
    var fake = new FakeEncoder(1000);
    // question 1 → code B (dimension 1), question 2 → code C (dimension 2), question 3 → flat
    fake.hidden.add(new float[]{0, 60, 0, 0});
    fake.hidden.add(new float[]{0, 0, 60, 0});
    fake.hidden.add(new float[]{0, 0, 0, 0});
    var engine = new DecisionEngine("fake", fake, readout(HIDDEN), DecisionConfig.defaults());
    var request = request();
    var decision = engine.decide(request);

    // R2.1 — the state is encoded once, every question reads it
    assert fake.stateEncodes == 1 : "R2.1 — state encoded %d times for 3 questions".formatted(fake.stateEncodes);
    assert fake.questionEncodes == 3 : "R2.1 — %d question encodes".formatted(fake.questionEncodes);
    var stateLength = DecisionPrompt.encode(DecisionPrompt.statePart(request.state()), fake::tokenize).length;
    assert fake.truncations.equals(List.of(stateLength, stateLength, stateLength))
            : "R2.1 — each question must be dropped back to the state (%d), got %s".formatted(stateLength, fake.truncations);
    assert fake.bidirectional : "R2.1 — the decider attends bidirectionally";

    // R2.2 — type, chosen value, confidence in [0, 1]
    var urgent = decision.answers().get(0);
    assert urgent.type().equals("noul") && urgent.value().equals("true")
            : "R2.2 — noul: type %s value %s".formatted(urgent.type(), urgent.value());
    var team = decision.answers().get(1);
    assert team.type().equals("choice") && team.value().equals("sales")
            : "R2.2 — choice: type %s value %s".formatted(team.type(), team.value());
    var anger = decision.answers().get(2);
    assert anger.type().equals("score") : "R2.2 — score type " + anger.type();
    for (var a : decision.answers()) {
        assert a.confidence() >= 0 && a.confidence() <= 1 : "R2.2 — confidence out of range: " + a.confidence();
    }

    // R2.3 — question order
    var names = decision.answers().stream().map(a -> a.name()).toList();
    assert names.equals(List.of("urgent", "team", "anger")) : "R2.3 — order " + names;

    // R2.4 — tokens consumed and elapsed time
    var expectedTokens = stateLength;
    for (var q : request.questions().values()) {
        expectedTokens += DecisionPrompt.encode(DecisionPrompt.questionPart(q), fake::tokenize).length;
    }
    assert decision.inputTokens() == expectedTokens
            : "R2.4 — tokens %d, expected %d".formatted(decision.inputTokens(), expectedTokens);
    assert decision.latencyMs() >= 0 : "R2.4 — latency " + decision.latencyMs();

    // R2.5 — a flat distribution is still answered, with its low confidence
    assert anger.confidence() < 0.5 : "R2.5 — a flat score is answered with its low confidence, got " + anger.confidence();
    assert anger.probabilities().size() == 3 : "R2.5 — " + anger.probabilities();
}

void r2_6Repeatable() {
    var fake = new FakeEncoder(1000);
    var engine = new DecisionEngine("fake", fake, readout(HIDDEN), DecisionConfig.defaults());
    var first = engine.decide(request());
    var second = engine.decide(request());
    for (var i = 0; i < first.answers().size(); i++) {
        assert first.answers().get(i).probabilities().equals(second.answers().get(i).probabilities())
                : "R2.6 — answer %d differs between identical requests".formatted(i);
    }
}

void r2_7Serialized() throws Exception {
    var fake = new FakeEncoder(1000);
    fake.delayMs = 3;
    var engine = new DecisionEngine("fake", fake, readout(HIDDEN), DecisionConfig.defaults());
    try (var pool = Executors.newFixedThreadPool(4)) {
        var futures = new ArrayList<Future<?>>();
        for (var i = 0; i < 8; i++) futures.add(pool.submit(() -> engine.decide(request())));
        for (var f : futures) f.get();
    }
    assert fake.overlaps == 0 : "R2.7 — %d overlapping decisions".formatted(fake.overlaps);
}

void r3_8Oversize() {
    var fake = new FakeEncoder(40);
    var engine = new DecisionEngine("fake", fake, readout(HIDDEN), DecisionConfig.defaults());
    try {
        engine.decide(request());
        throw new AssertionError("R3.8 — an oversize prompt must be refused");
    } catch (IllegalArgumentException e) {
        assert e.getMessage().contains("exceeds the limit of 40 tokens") && e.getMessage().contains("prompt of ")
                : "R3.8 — window and size not named: " + e.getMessage();
        assert fake.stateEncodes == 0 : "R3.8 — refused before any model work";
    }
}

void r3_9Unloaded() {
    var fake = new FakeEncoder(1000);
    var engine = new DecisionEngine("fake", fake, readout(HIDDEN), DecisionConfig.defaults());
    engine.close();
    try {
        engine.decide(request());
        throw new AssertionError("R3.9 — a decision without a loaded decider must be refused");
    } catch (IllegalStateException e) {
        assert e.getMessage().contains("no decider loaded") && e.getMessage().contains("fake")
                : "R3.9 — " + e.getMessage();
    }
}

void r5_1Unload() {
    var fake = new FakeEncoder(1000);
    var engine = new DecisionEngine("fake", fake, readout(HIDDEN), DecisionConfig.defaults());
    engine.close();
    engine.close();
    assert fake.closed == 1 : "R5.1 — decoder released %d times".formatted(fake.closed);
}

DecisionRequest request() {
    var questions = new LinkedHashMap<String, Question>();
    questions.put("urgent", new Question.Noul("Is it urgent?"));
    questions.put("team", new Question.Choice("Which team?", List.of("billing", "tech", "sales")));
    questions.put("anger", new Question.Score("How angry?", List.of("calm", "annoyed", "furious")));
    return new DecisionRequest("Payouts failing for 3 days!", questions);
}

// code k reads hidden dimension k mod HIDDEN
static Readout readout(int hidden) {
    var rows = new float[Codes.ALL.size()][hidden];
    for (var i = 0; i < rows.length; i++) rows[i][i % hidden] = 1f;
    return new Readout(rows);
}

static final class FakeEncoder implements Encoder {
    final int window;
    final Deque<float[]> hidden = new ArrayDeque<>();
    final List<Integer> truncations = new ArrayList<>();
    int stateEncodes, questionEncodes, closed, overlaps, delayMs;
    boolean bidirectional, busy;

    FakeEncoder(int window) {
        this.window = window;
    }

    @Override
    public int[] tokenize(String text) {
        return text.chars().toArray();
    }

    @Override
    public float[] encode(int[] tokens, boolean bidirectional) {
        if (busy) overlaps++;
        busy = true;
        try {
            if (delayMs > 0) Thread.sleep(delayMs);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        }
        this.bidirectional = bidirectional;
        busy = false;
        if (tokens.length > 0 && tokens[0] == Codes.BOS) {
            stateEncodes++;
            return new float[HIDDEN];
        }
        questionEncodes++;
        var next = hidden.poll();
        return next != null ? next : new float[HIDDEN];
    }

    @Override
    public void truncate(int keep) {
        truncations.add(keep);
    }

    @Override
    public void reset() {
    }

    @Override
    public int hiddenSize() {
        return HIDDEN;
    }

    @Override
    public int window() {
        return window;
    }

    @Override
    public void close() {
        closed++;
    }
}
