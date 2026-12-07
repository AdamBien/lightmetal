import org.json.JSONObject;

import lm.decision.control.DecisionProtocol;
import lm.decision.entity.Answer;
import lm.decision.entity.Decision;
import lm.decision.entity.Question;

// The Strands Decider wire shape: requests parsed with their types inferred and structured
// content rendered, answers emitted with the chosen value, confidence and probabilities (R2.2
// at the wire; R4.5 relies on this one mapping for the served and the embedded path).
void main() {
    parsesTypesAndCriteria();
    infersTypes();
    rejectsMalformed();
    emitsAnswers();
    IO.println("[ok] decision protocol");
}

void parsesTypesAndCriteria() {
    var request = DecisionProtocol.parse("""
            {"state": "  Help!  ", "model": "strands-decider-latest",
             "questions": {
               "urgent": {"type": "noul", "instructions": "Urgent?", "criteria": {"true": "needs an answer today", "false": null}},
               "team":   {"type": "choice", "instructions": "Team?", "criteria": {"billing": "money", "tech": null}},
               "anger":  {"type": "score", "instructions": "Anger?", "criteria": ["calm", "furious"]}}}""");
    assert request.state().equals("Help!") : "state stripped: '" + request.state() + "'";
    assert new ArrayList<>(request.questions().keySet()).equals(List.of("urgent", "team", "anger"))
            : "request order kept: " + request.questions().keySet();
    var urgent = (Question.Noul) request.questions().get("urgent");
    assert urgent.descriptions().equals(List.of("", "needs an answer today")) : "noul criteria: " + urgent.descriptions();
    var team = (Question.Choice) request.questions().get("team");
    assert team.options().equals(List.of("billing", "tech")) && team.descriptions().equals(List.of("money", ""))
            : "choice: " + team;
    var anger = (Question.Score) request.questions().get("anger");
    assert anger.options().equals(List.of("0", "1")) && anger.levels().equals(List.of("calm", "furious")) : "score: " + anger;
    assert DecisionProtocol.model("{\"model\":\"strands-decider-latest\"}").isEmpty() : "the placeholder names no decider";
    assert DecisionProtocol.model("{\"model\":\"x.gguf\"}").orElseThrow().equals("x.gguf") : "a real model name is kept";
}

void infersTypes() {
    var request = DecisionProtocol.parse("""
            {"state": {"order": 1, "items": ["a", "b"]},
             "questions": {
               "n": {"instructions": "x"},
               "n2": {"instructions": "x", "criteria": {"true": "t"}},
               "c": {"instructions": "x", "criteria": {"a": null, "b": null}},
               "s": {"instructions": "x", "criteria": ["lo", "hi"]}}}""");
    assert request.state().equals("{\n  \"order\": 1,\n  \"items\": [\n    \"a\",\n    \"b\"\n  ]\n}")
            : "structured state rendered like json.dumps(indent=2): " + request.state();
    assert request.questions().get("n") instanceof Question.Noul : "no criteria → noul";
    assert request.questions().get("n2") instanceof Question.Noul : "true/false criteria → noul";
    assert request.questions().get("c") instanceof Question.Choice : "object criteria → choice";
    assert request.questions().get("s") instanceof Question.Score : "list criteria → score";
}

void rejectsMalformed() {
    record Case(String req, String body, String mention) {}
    var cases = List.of(
            new Case("wire", "not json", "malformed JSON"),
            new Case("wire", """
                    {"state": "x", "questions": []}""", "named questions"),
            // R3.3 — a type other than noul, choice or score is refused, naming the question and the type
            new Case("R3.3", """
                    {"state": "x", "questions": {"q": {"type": "maybe", "instructions": "x"}}}""",
                    "question 'q': type must be noul, choice or score, not 'maybe'"),
            new Case("wire", """
                    {"state": "x", "questions": {"q": {"type": "score", "instructions": "x", "criteria": {"a": 1}}}}""",
                    "list of levels"),
            new Case("wire", """
                    {"state": "x", "questions": {"q": {"type": "choice", "instructions": "x", "criteria": ["a"]}}}""",
                    "object of option"),
            new Case("wire", """
                    {"state": "x", "audio": "...", "questions": {}}""", "audio"));
    for (var c : cases) {
        try {
            DecisionProtocol.parse(c.body());
            throw new AssertionError(c.req() + " — expected a rejection for " + c.body());
        } catch (IllegalArgumentException e) {
            assert e.getMessage().contains(c.mention()) : "%s — '%s' should mention '%s'".formatted(c.req(), e.getMessage(), c.mention());
        }
    }
}

void emitsAnswers() {
    var noul = new Answer("urgent", new Question.Noul("Urgent?"), List.of(0.00339, 0.99661));
    var choice = new Answer("team", new Question.Choice("Team?", List.of("returns", "fraud", "shipping")),
            List.of(0.96327, 0.00084, 0.03589));
    var score = new Answer("anger", new Question.Score("Anger?", List.of("calm", "annoyed", "angry", "furious")),
            List.of(0.0016, 0.0050, 0.7957, 0.1977));
    var decision = new Decision("decider-x", List.of(noul, choice, score), 86, 1033.7249);
    var json = DecisionProtocol.toJson(decision);

    // R2.2 — type, chosen value, confidence
    assert noul.value().equals("true") && noul.confidence() > 0.99 : "R2.2 — noul " + noul.value() + " " + noul.confidence();
    assert choice.value().equals("returns") : "R2.2 — choice value " + choice.value();
    assert score.confidence() > 0 && score.confidence() <= 1 : "R2.2 — score confidence " + score.confidence();

    var answers = json.getJSONObject("answers");
    assert answers.getJSONObject("urgent").getDouble("noul") == 0.9966 : "noul rounded: " + answers.getJSONObject("urgent");
    var team = answers.getJSONObject("team");
    assert team.getString("choice").equals("returns") : team.toString();
    assert team.getJSONObject("probabilities").getDouble("returns") == 0.9633 : team.toString();
    assert team.getDouble("confidence") == 0.9449 : "choice confidence (3*0.96327-1)/2 → " + team.getDouble("confidence");
    var anger = answers.getJSONObject("anger");
    assert anger.getJSONObject("legend").getString("2").equals("angry") : anger.toString();
    assert anger.getDouble("score") > 2.18 && anger.getDouble("score") < 2.20 : "expected level ~2.19, got " + anger.getDouble("score");
    assert anger.getJSONObject("probabilities").has("3") : anger.toString();
    assert new ArrayList<>(answers.keySet()).equals(List.of("urgent", "team", "anger")) : "R2.3 — order on the wire " + answers.keySet();
    assert json.getJSONObject("usage").getInt("input_tokens") == 86 && json.getJSONObject("usage").getInt("output_tokens") == 3
            : "usage " + json.getJSONObject("usage");
    assert json.getDouble("latency_ms") == 1033.72 : "latency " + json.getDouble("latency_ms");
    assert json.getString("model").equals("decider-x") : json.getString("model");
    assert DecisionProtocol.error("boom").toString().equals("{\"detail\":\"boom\"}") : DecisionProtocol.error("boom");
}
