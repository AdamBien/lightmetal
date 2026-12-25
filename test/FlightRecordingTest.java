import module java.net.http;
import module jdk.jfr;

import lm.configuration.control.ZCfg;
import lm.decision.boundary.Decider;
import lm.decision.control.Codes;
import lm.decision.control.DecisionConfig;
import lm.decision.control.DecisionEngine;
import lm.decision.control.Encoder;
import lm.decision.control.Readout;
import lm.decision.entity.DecisionEvent;
import lm.decision.entity.PassEvent;
import lm.http.boundary.HttpAPI;
import lm.http.entity.RequestEvent;

// The JFR events of a served decider, read back from a recording. One token per character.
static final int HIDDEN = 4;
static final String SECRET = "payouts-of-jane-doe";
static final String REQUEST = """
        {"state": "%s",
         "questions": {
           "urgent": {"type": "noul", "instructions": "Does this convey urgency?"},
           "team": {"type": "choice", "instructions": "Which team?", "criteria": {"billing": "a", "technical": "b"}}}}"""
        .formatted(SECRET);

HttpClient client = HttpClient.newHttpClient();

void main() throws Exception {
    ZCfg.load("lightmetal-tests-no-such-file");
    decisionNestsItsPassesInTheRequest();
    refusedAndUnknownRequestsKeepTheirStatus();
    waitingRequestReportsItsQueueTime();
    IO.println("[ok] flight recording");
}

void decisionNestsItsPassesInTheRequest() throws Exception {
    var events = record(0, base -> send(base + "/invocations", REQUEST));
    var request = only(events, RequestEvent.NAME);
    var decision = only(events, DecisionEvent.NAME);
    var passes = named(events, PassEvent.NAME);

    assert request.getString("method").equals("POST") && request.getString("resource").equals("/invocations")
            && request.getInt("status") == 200 : request;
    assert decision.getString("model").equals("fake-decider") && decision.getString("encoder").equals("FakeEncoder")
            && decision.getInt("questions") == 2 : decision;
    assert passes.stream().map(p -> p.getString("subject")).toList().equals(List.of("state", "noul", "choice")) : passes;

    var stateTokens = passes.getFirst().getInt("tokens");
    assert passes.stream().map(p -> p.getInt("rememberedTokens")).toList().equals(List.of(0, stateTokens, stateTokens)) : passes;
    assert decision.getInt("inputTokens") == passes.stream().mapToInt(p -> p.getInt("tokens")).sum() : decision;
    assert contains(request, decision) && passes.stream().allMatch(p -> contains(decision, p)) : events;

    assert events.stream().noneMatch(e -> e.toString().contains(SECRET)) : "an event carries the state: " + events;
}

void refusedAndUnknownRequestsKeepTheirStatus() throws Exception {
    var refused = record(0, base -> send(base + "/v1/systemone", "not json"));
    assert only(refused, RequestEvent.NAME).getInt("status") == 422 : refused;
    assert named(refused, DecisionEvent.NAME).isEmpty() : refused;

    var unknown = record(0, base -> send(base + "/" + SECRET, "{}"));
    assert only(unknown, RequestEvent.NAME).getInt("status") == 404 : unknown;
    assert only(unknown, RequestEvent.NAME).getString("resource").equals("/") : unknown;
}

void waitingRequestReportsItsQueueTime() throws Exception {
    var events = record(100, base -> {
        var first = Thread.ofVirtual().start(() -> send(base + "/v1/systemone", REQUEST));
        var second = Thread.ofVirtual().start(() -> send(base + "/v1/systemone", REQUEST));
        join(first);
        join(second);
    });
    var waits = named(events, RequestEvent.NAME).stream().map(e -> e.getDuration("queueTime").toMillis()).sorted().toList();
    // three passes of 100 ms each hold the second request back
    assert waits.size() == 2 && waits.getFirst() < 100 && waits.getLast() >= 200 : waits;
}

List<RecordedEvent> record(int passMillis, Consumer<String> traffic) throws Exception {
    var file = Files.createTempFile("lightmetal", ".jfr");
    try (var recording = new Recording();
         var decider = new Decider(new DecisionEngine("fake-decider", new FakeEncoder(passMillis), readout(), DecisionConfig.defaults()))) {
        recording.start();
        // the server closes before the dump: a request is recorded after its response is sent
        var api = HttpAPI.start(decider, 0);
        try {
            traffic.accept("http://localhost:" + api.port());
            Thread.sleep(100);
        } finally {
            api.close();
        }
        recording.stop();
        recording.dump(file);
        return RecordingFile.readAllEvents(file).stream()
                .filter(e -> e.getEventType().getName().startsWith("lm."))
                .sorted(Comparator.comparing(RecordedEvent::getStartTime))
                .toList();
    } finally {
        Files.deleteIfExists(file);
    }
}

List<RecordedEvent> named(List<RecordedEvent> events, String name) {
    return events.stream().filter(e -> e.getEventType().getName().equals(name)).toList();
}

RecordedEvent only(List<RecordedEvent> events, String name) {
    var found = named(events, name);
    assert found.size() == 1 : "expected one " + name + " but recorded " + events;
    return found.getFirst();
}

boolean contains(RecordedEvent outer, RecordedEvent inner) {
    return !inner.getStartTime().isBefore(outer.getStartTime()) && !inner.getEndTime().isAfter(outer.getEndTime())
            && inner.getThread().getJavaThreadId() == outer.getThread().getJavaThreadId();
}

void send(String uri, String body) {
    try {
        client.send(HttpRequest.newBuilder(URI.create(uri)).POST(HttpRequest.BodyPublishers.ofString(body)).build(),
                HttpResponse.BodyHandlers.ofString());
    } catch (IOException | InterruptedException e) {
        throw new IllegalStateException(e);
    }
}

void join(Thread thread) {
    try {
        thread.join();
    } catch (InterruptedException e) {
        throw new IllegalStateException(e);
    }
}

Readout readout() {
    var rows = new float[Codes.ALL.size()][HIDDEN];
    for (var i = 0; i < rows.length; i++) rows[i][i % HIDDEN] = 1f;
    return new Readout(rows);
}

record FakeEncoder(int passMillis) implements Encoder {

    @Override
    public int[] tokenize(String text) {
        return text.chars().toArray();
    }

    @Override
    public float[] encode(int[] tokens, boolean bidirectional) {
        try {
            Thread.sleep(passMillis);
        } catch (InterruptedException e) {
            throw new IllegalStateException(e);
        }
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
        return 1000;
    }

    @Override
    public void close() {
    }
}
