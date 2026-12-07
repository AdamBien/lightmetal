import org.json.JSONObject;

import lm.configuration.control.ZCfg;
import lm.decision.boundary.Decider;
import lm.decision.boundary.LightMetalDecision;
import lm.decision.control.Codes;
import lm.decision.control.DecisionConfig;
import lm.decision.control.DecisionEngine;
import lm.decision.control.DecisionProtocol;
import lm.decision.control.Encoder;
import lm.decision.control.Readout;

// R4 (in-process embedding) and R1.4, over a loader that hands out fake deciders.
static final String REQUEST = """
        {"state": "Payouts failing for 3 days!", "model": "%s",
         "questions": {"urgent": {"type": "noul", "instructions": "Is it urgent?"},
                       "team": {"type": "choice", "instructions": "Team?", "criteria": {"billing": null, "tech": null}}}}""";

void main() throws Exception {
    ZCfg.load("lightmetal-tests-no-such-file");
    r4_1Discoverable();
    r4_2ModelFromRequestOrConfiguration();
    r4_3NoModelNamed();
    r4_4AndR1_4SingleWarmDecider();
    r4_5SameShapeAsServed();
    r4_6Serialized();
    IO.println("[ok] LightMetalDecision");
}

void r4_1Discoverable() {
    var found = ServiceLoader.load(Function.class).stream()
            .map(ServiceLoader.Provider::type)
            .anyMatch(LightMetalDecision.class::equals);
    assert found : "R4.1 — LightMetalDecision not discoverable via ServiceLoader<Function>; check META-INF/services/java.util.function.Function";
    var provider = ServiceLoader.load(Function.class).stream()
            .filter(p -> LightMetalDecision.class.equals(p.type()))
            .findFirst().orElseThrow().get();
    assert provider instanceof AutoCloseable : "R4.1 — hosts release the decider through AutoCloseable";
}

void r4_2ModelFromRequestOrConfiguration() {
    var loads = new ArrayList<Path>();
    var embedded = new LightMetalDecision(gguf -> { loads.add(gguf); return fakeDecider(); });
    embedded.apply(REQUEST.formatted("from-request.gguf"));
    assert loads.size() == 1 && loads.get(0).getFileName().toString().equals("from-request.gguf")
            : "R4.2 — the request's model wins: " + loads;

    System.setProperty("model", "from-config.gguf");
    ZCfg.load("lightmetal-tests-no-such-file");
    try {
        embedded.apply(REQUEST.formatted("strands-decider-latest"));
        assert loads.size() == 2 && loads.get(1).getFileName().toString().equals("from-config.gguf")
                : "R4.2 — the protocol's placeholder falls back to configuration: " + loads;
    } finally {
        System.clearProperty("model");
        ZCfg.load("lightmetal-tests-no-such-file");
    }
}

void r4_3NoModelNamed() {
    var embedded = new LightMetalDecision(gguf -> fakeDecider());
    try {
        embedded.apply(REQUEST.formatted("strands-decider-latest"));
        throw new AssertionError("R4.3 — a request without a decider must fail");
    } catch (IllegalStateException e) {
        assert e.getMessage().contains("`model`") && e.getMessage().contains("app.properties")
                : "R4.3 — both places not named: " + e.getMessage();
    }
}

void r4_4AndR1_4SingleWarmDecider() {
    var deciders = new ArrayList<Decider>();
    var encoders = new ArrayList<FakeEncoder>();
    var embedded = new LightMetalDecision(gguf -> {
        var encoder = new FakeEncoder();
        encoders.add(encoder);
        var decider = new Decider(new DecisionEngine(gguf.getFileName().toString(), encoder, readout(), DecisionConfig.defaults()));
        deciders.add(decider);
        return decider;
    });
    embedded.apply(REQUEST.formatted("a.gguf"));
    embedded.apply(REQUEST.formatted("a.gguf"));
    assert deciders.size() == 1 : "R4.4 — the same decider is reused warm, loaded %d times".formatted(deciders.size());
    embedded.apply(REQUEST.formatted("b.gguf"));
    assert deciders.size() == 2 : "R4.4 — a different decider swaps in";
    assert encoders.get(0).closed == 1 : "R1.4 — one decider per process: the old one is unloaded on swap";
    assert encoders.get(1).closed == 0 : "R4.4 — the new one stays loaded";
    embedded.close();
    assert encoders.get(1).closed == 1 : "R5.1 — close releases the loaded decider";
}

void r4_5SameShapeAsServed() {
    var decider = fakeDecider();
    var embedded = new LightMetalDecision(gguf -> decider);
    var embeddedJson = new JSONObject(embedded.apply(REQUEST.formatted("a.gguf")));
    var served = DecisionProtocol.toJson(decider.decide(DecisionProtocol.parse(REQUEST.formatted("a.gguf"))));
    assert embeddedJson.getJSONObject("answers").toString().equals(served.getJSONObject("answers").toString())
            : "R4.5 — embedded answers %s differ from served %s".formatted(embeddedJson, served);
    assert embeddedJson.keySet().equals(served.keySet()) : "R4.5 — same top-level fields";
    assert embeddedJson.getJSONObject("usage").toString().equals(served.getJSONObject("usage").toString()) : "R4.5 — usage";
}

void r4_6Serialized() throws Exception {
    var encoder = new FakeEncoder();
    encoder.delayMs = 3;
    var decider = new Decider(new DecisionEngine("a", encoder, readout(), DecisionConfig.defaults()));
    var embedded = new LightMetalDecision(gguf -> decider);
    try (var pool = Executors.newFixedThreadPool(4)) {
        var futures = new ArrayList<Future<?>>();
        for (var i = 0; i < 8; i++) futures.add(pool.submit(() -> embedded.apply(REQUEST.formatted("a.gguf"))));
        for (var f : futures) f.get();
    }
    assert encoder.overlaps == 0 : "R4.6 — %d overlapping embedded invocations".formatted(encoder.overlaps);
}

static Decider fakeDecider() {
    return new Decider(new DecisionEngine("fake", new FakeEncoder(), readout(), DecisionConfig.defaults()));
}

static Readout readout() {
    var rows = new float[Codes.ALL.size()][4];
    for (var i = 0; i < rows.length; i++) rows[i][i % 4] = 1f;
    return new Readout(rows);
}

static final class FakeEncoder implements Encoder {
    int closed, overlaps, delayMs;
    boolean busy;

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
        busy = false;
        return new float[]{0, 60, 0, 0};
    }

    @Override
    public void truncate(int keep) {
    }

    @Override
    public void reset() {
    }

    @Override
    public int hiddenSize() {
        return 4;
    }

    @Override
    public int window() {
        return 4096;
    }

    @Override
    public void close() {
        closed++;
    }
}
