import org.json.JSONArray;
import org.json.JSONObject;

import lm.configuration.control.ZCfg;
import lm.decision.boundary.Decider;
import lm.decision.control.DecisionProtocol;

// The published golden vectors of a decider checkpoint against a converted decider, through the
// configured encoder. It needs a model of several GB, so without arguments it does nothing:
//
//   java -ea -Ddecision.encoder=java -cp zbo/lightmetal.jar test/DeciderConformanceTest.java \
//        models/<decider>.gguf <checkpoint>/golden_vectors.jsonl 40
//
// The third argument is the number of requests, taken evenly from those that fit the limit of
// STATE_TOKENS. Requests with images are left out, lightmetal decides on text only, and so are
// those with an empty state, which it refuses (R3.1) and the reference answers.
static final int DEFAULT_REQUESTS = 40;
static final int WARM_UP = 3;
static final int STATE_TOKENS = 300;
// the reference ran in bf16, and a readout value in bf16 moves in steps: near a tie the order may turn
static final double TOLERANCE = 0.05;

void main(String... args) throws IOException {
    if (args.length < 2) {
        IO.println("[skipped] decider conformance: no decoder and golden vectors given");
        return;
    }
    ZCfg.load("lightmetal");
    var requests = args.length > 2 ? Integer.parseInt(args[2]) : DEFAULT_REQUESTS;
    var vectors = vectors(Path.of(args[1]), requests);
    try (var decider = Decider.load(Path.of(args[0]))) {
        vectors.stream().limit(WARM_UP).forEach(vector -> decider.decide(DecisionProtocol.parse(vector.getJSONObject("request"))));
        var differences = new ArrayList<Double>();
        var latencies = new ArrayList<Double>();
        var tokens = 0;
        for (var vector : vectors) {
            var decision = decider.decide(DecisionProtocol.parse(vector.getJSONObject("request")));
            assert decision.inputTokens() == tokens(vector)
                    : "%d input tokens, the reference has %d: %s".formatted(decision.inputTokens(), tokens(vector), vector.get("request"));
            for (var answer : decision.answers()) {
                var expected = doubles(vector.getJSONObject("questions").getJSONObject(answer.name()).getJSONArray("probabilities"));
                differences.add(IntStream.range(0, expected.length)
                        .mapToDouble(i -> Math.abs(expected[i] - answer.probabilities().get(i))).max().orElseThrow());
                assert differences.getLast() < TOLERANCE
                        : "%s: %s, the reference has %s".formatted(answer.name(), answer.probabilities(), Arrays.toString(expected));
            }
            latencies.add(decision.latencyMs());
            tokens += decision.inputTokens();
        }
        var seconds = latencies.stream().mapToDouble(Double::doubleValue).sum() / 1000;
        IO.println("[ok] decider conformance: %d requests, %d answers, largest difference per answer: median %.4f, maximum %.4f"
                .formatted(vectors.size(), differences.size(), median(differences), Collections.max(differences)));
        IO.println("[latency] median %.0f ms per request, %.0f tokens/s".formatted(median(latencies), tokens / seconds));
    }
}

List<JSONObject> vectors(Path file, int requests) throws IOException {
    try (var lines = Files.lines(file)) {
        var usable = lines.map(JSONObject::new)
                .filter(vector -> vector.getJSONArray("images").isEmpty())
                .filter(vector -> !DecisionProtocol.parse(vector.getJSONObject("request")).state().isBlank())
                .filter(vector -> vector.getJSONArray("state_ids").length() <= STATE_TOKENS)
                .toList();
        assert !usable.isEmpty() : "no usable vector in " + file;
        var step = Math.max(1, usable.size() / requests);
        return IntStream.iterate(0, i -> i < usable.size(), i -> i + step).limit(requests).mapToObj(usable::get).toList();
    }
}

int tokens(JSONObject vector) {
    var questions = vector.getJSONObject("questions");
    return vector.getJSONArray("state_ids").length() + questions.keySet().stream()
            .mapToInt(name -> questions.getJSONObject(name).getJSONArray("question_ids").length()).sum();
}

double[] doubles(JSONArray values) {
    return IntStream.range(0, values.length()).mapToDouble(values::getDouble).toArray();
}

double median(List<Double> values) {
    return values.stream().sorted().skip(values.size() / 2).findFirst().orElseThrow();
}
