import module java.net.http;

import org.json.JSONObject;

import lm.configuration.control.ZCfg;
import lm.decision.boundary.Decider;
import lm.decision.control.Codes;
import lm.decision.control.DecisionConfig;
import lm.decision.control.DecisionEngine;
import lm.decision.control.Encoder;
import lm.decision.control.Readout;
import lm.http.boundary.HttpAPI;

// http R5 — the decider resources, served over a fake decoder: one token per character and a
// flat hidden state, so every answer is a valid one without a model.
static final int HIDDEN = 4;
static final int WINDOW = 1000;
static final String REQUEST = """
        {"state": "Help! My payouts have been failing for 3 days.",
         "questions": {
           "urgent": {"type": "noul", "instructions": "Does this convey urgency?"},
           "team": {"type": "choice", "instructions": "Which team?", "criteria": {"billing": "payouts", "technical": "outages"}}}}""";

final HttpClient client = HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(2)).build();

void main() throws Exception {
    ZCfg.load("lightmetal-tests-no-such-file");
    var fake = new FakeEncoder();
    try (var decider = new Decider(new DecisionEngine("fake-decider", fake, readout(), DecisionConfig.defaults()));
         var api = HttpAPI.start(decider, 0)) {
        var base = "http://localhost:" + api.port();
        r5_1Resources(api, base);
        r5_2NoGeneratorResources(base);
        r5_3Answers(base);
        r5_4DecisionAlias(base);
        r5_5DecisionNeedsPost(base);
        r5_6Refusal(base);
        r5_7MalformedBody(base);
        r5_8Failure(base, fake);
        r5_9Health(base);
        r5_10HealthAlias(base);
        r5_11HealthNeedsGet(base);
    }
    IO.println("[ok] http decider resources");
}

void r5_1Resources(HttpAPI api, String base) throws Exception {
    assert api.port() > 0 : "R5.1 — the bound port is reported, got " + api.port();
    record Case(String method, String path, String body) {}
    var cases = List.of(new Case("POST", "/v1/systemone", REQUEST), new Case("GET", "/health", null), new Case("GET", "/", null));
    for (var c : cases) {
        var status = send(c.method(), base + c.path(), c.body()).statusCode();
        assert status == 200 : "R5.1 — %s %s must be served, got %d".formatted(c.method(), c.path(), status);
    }
}

void r5_2NoGeneratorResources(String base) throws Exception {
    record Case(String method, String path) {}
    var cases = List.of(new Case("POST", "/v1/messages"), new Case("POST", "/v1/chat/completions"),
            new Case("GET", "/v1/models"), new Case("GET", "/api/v1/models"));
    for (var c : cases) {
        var status = send(c.method(), base + c.path(), "POST".equals(c.method()) ? "{}" : null).statusCode();
        assert status == 404 : "R5.2 — a decider must not serve %s %s, got %d".formatted(c.method(), c.path(), status);
    }
}

void r5_3Answers(String base) throws Exception {
    var response = send("POST", base + "/v1/systemone", REQUEST);
    assert response.statusCode() == 200 : "R5.3 — status %d: %s".formatted(response.statusCode(), response.body());
    assert response.headers().firstValue("content-type").orElse("").startsWith("application/json")
            : "R5.3 — content type " + response.headers().firstValue("content-type");
    var body = new JSONObject(response.body());
    assert body.getString("model").equals("fake-decider") : "R5.3 — model: " + body;
    var answers = body.getJSONObject("answers");
    assert answers.keySet().equals(Set.of("urgent", "team")) : "R5.3 — one answer per question: " + answers.keySet();
    var urgent = answers.getJSONObject("urgent");
    assert urgent.getString("type").equals("noul") && urgent.getDouble("noul") >= 0 && urgent.getDouble("noul") <= 1
            : "R5.3 — noul answer: " + urgent;
    var team = answers.getJSONObject("team");
    assert team.getString("type").equals("choice") && Set.of("billing", "technical").contains(team.getString("choice"))
            : "R5.3 — choice answer: " + team;
    assert team.getJSONObject("probabilities").keySet().equals(Set.of("billing", "technical")) && team.has("confidence")
            : "R5.3 — choice probabilities and confidence: " + team;
    assert body.getJSONObject("usage").getInt("input_tokens") > 0 && body.has("latency_ms") : "R5.3 — usage and latency: " + body;
}

void r5_4DecisionAlias(String base) throws Exception {
    for (var path : List.of("/v1/systemone", "/invocations")) {
        var response = send("POST", base + path, REQUEST);
        assert response.statusCode() == 200 && new JSONObject(response.body()).has("answers")
                : "R5.4 — %s must decide, got %d: %s".formatted(path, response.statusCode(), response.body());
    }
}

void r5_5DecisionNeedsPost(String base) throws Exception {
    for (var method : List.of("GET", "PUT", "DELETE")) {
        var response = send(method, base + "/v1/systemone", "PUT".equals(method) ? REQUEST : null);
        assert response.statusCode() == 405 : "R5.5 — %s must be method-not-allowed, got %d".formatted(method, response.statusCode());
        assert new JSONObject(response.body()).has("detail") : "R5.5 — the reason is under detail: " + response.body();
    }
}

void r5_6Refusal(String base) throws Exception {
    var response = send("POST", base + "/v1/systemone", """
            {"state": " ", "questions": {"urgent": {"type": "noul", "instructions": "Urgent?"}}}""");
    assert response.statusCode() == 422 : "R5.6 — a refused request is unprocessable, got " + response.statusCode();
    var detail = new JSONObject(response.body()).getString("detail");
    assert detail.contains("state") : "R5.6 — the reason of the refusal is under detail: " + detail;
}

void r5_7MalformedBody(String base) throws Exception {
    var response = send("POST", base + "/v1/systemone", "not json");
    assert response.statusCode() == 422 : "R5.7 — a body that is not JSON is unprocessable, got " + response.statusCode();
    var detail = new JSONObject(response.body()).getString("detail");
    assert detail.contains("malformed JSON") : "R5.7 — the reason is under detail: " + detail;
}

void r5_8Failure(String base, FakeEncoder fake) throws Exception {
    fake.broken = true;
    try {
        var response = send("POST", base + "/v1/systemone", REQUEST);
        assert response.statusCode() == 500 : "R5.8 — a failed decision is a server error, got " + response.statusCode();
        var detail = new JSONObject(response.body()).getString("detail");
        assert detail.contains("decoder broke") : "R5.8 — the reason is under detail: " + detail;
    } finally {
        fake.broken = false;
    }
}

void r5_9Health(String base) throws Exception {
    var response = send("GET", base + "/health", null);
    assert response.statusCode() == 200 : "R5.9 — health status " + response.statusCode();
    var body = new JSONObject(response.body());
    assert body.getString("status").equals("ok") : "R5.9 — status: " + body;
    assert body.getString("model").equals("fake-decider") : "R5.9 — the name of the loaded decider: " + body;
    assert body.getInt("max_length") == WINDOW : "R5.9 — the context window: " + body;
}

void r5_10HealthAlias(String base) throws Exception {
    for (var path : List.of("/health", "/ping")) {
        var response = send("GET", base + path, null);
        assert response.statusCode() == 200 && new JSONObject(response.body()).getString("status").equals("ok")
                : "R5.10 — %s must report health, got %d: %s".formatted(path, response.statusCode(), response.body());
    }
}

void r5_11HealthNeedsGet(String base) throws Exception {
    var response = send("POST", base + "/health", "{}");
    assert response.statusCode() == 405 : "R5.11 — POST must be method-not-allowed, got " + response.statusCode();
}

HttpResponse<String> send(String method, String url, String body) throws Exception {
    var publisher = body == null ? HttpRequest.BodyPublishers.noBody() : HttpRequest.BodyPublishers.ofString(body);
    var request = HttpRequest.newBuilder(URI.create(url)).timeout(Duration.ofSeconds(2)).method(method, publisher).build();
    return client.send(request, HttpResponse.BodyHandlers.ofString());
}

static Readout readout() {
    var rows = new float[Codes.ALL.size()][HIDDEN];
    for (var i = 0; i < rows.length; i++) rows[i][i % HIDDEN] = 1f;
    return new Readout(rows);
}

static final class FakeEncoder implements Encoder {
    volatile boolean broken;

    @Override
    public int[] tokenize(String text) {
        return text.chars().toArray();
    }

    @Override
    public float[] encode(int[] tokens, boolean bidirectional) {
        if (broken) throw new IllegalStateException("decoder broke");
        return new float[HIDDEN];
    }

    @Override
    public void truncate(int keep) {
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
        return WINDOW;
    }

    @Override
    public void close() {
    }
}
