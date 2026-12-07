import lm.decision.control.RequestValidation;
import lm.decision.entity.DecisionRequest;
import lm.decision.entity.Question;

// R3.1–R3.7: Reject an invalid request — one row per statement; every row runs through the
// validation the boundary applies before anything touches the model.
void main() {
    record Case(String req, DecisionRequest request, List<String> expectedMentions) {}
    var ok = new Question.Noul("Is it urgent?");
    var cases = List.of(
            new Case("R3.1", new DecisionRequest("   ", List.of(ok)), List.of("state")),
            new Case("R3.2", new DecisionRequest("a ticket", List.of()), List.of("at least one question")),
            new Case("R3.4", new DecisionRequest("a ticket", List.of(new Question.Noul(""))),
                    List.of("question 'noul_0'", "instructions")),
            new Case("R3.5", named("a ticket", "team", new Question.Choice("Which team?", List.of("billing"))),
                    List.of("question 'team'", "at least 2")),
            new Case("R3.5", named("a ticket", "team", new Question.Choice("Which team?", labels(256))),
                    List.of("question 'team'", "at most 255")),
            new Case("R3.5", named("a ticket", "team", new Question.Choice("Which team?", List.of("billing", " "))),
                    List.of("question 'team'", "empty")),
            new Case("R3.5", named("a ticket", "team", new Question.Choice("Which team?", List.of("billing", "billing"))),
                    List.of("question 'team'", "duplicate")),
            new Case("R3.6", named("a ticket", "anger", new Question.Score("How angry?", List.of("calm"))),
                    List.of("question 'anger'", "at least 2")),
            new Case("R3.6", named("a ticket", "anger", new Question.Score("How angry?", labels(256))),
                    List.of("question 'anger'", "at most 255")),
            new Case("R3.6", named("a ticket", "anger", new Question.Score("How angry?", List.of("calm", ""))),
                    List.of("question 'anger'", "empty")),
            new Case("R3.6", named("a ticket", "anger", new Question.Score("How angry?", List.of("calm", "calm"))),
                    List.of("question 'anger'", "duplicate")),
            // R3.7 — every invalid question is named, none is answered
            new Case("R3.7", new DecisionRequest("a ticket", List.of(
                    ok, new Question.Noul(" "), new Question.Choice("Which?", List.of("x")))),
                    List.of("question 'noul_1'", "question 'choice_2'")));

    for (var c : cases) {
        try {
            RequestValidation.validate(c.request());
            throw new AssertionError(c.req() + " — expected a rejection, got none");
        } catch (IllegalArgumentException rejection) {
            for (var mention : c.expectedMentions()) {
                assert rejection.getMessage().contains(mention)
                        : "%s — rejection '%s' does not name '%s'".formatted(c.req(), rejection.getMessage(), mention);
            }
        }
    }

    // R3.3 — an unknown type never reaches validation: the protocol refuses it (DecisionProtocolTest);
    // a valid request passes every rule
    RequestValidation.validate(new DecisionRequest("a ticket", List.of(
            ok,
            new Question.Choice("Which team?", List.of("billing", "sales")),
            new Question.Score("How angry?", List.of("calm", "annoyed", "furious")))));

    IO.println("[ok] decision request validation");
}

DecisionRequest named(String state, String name, Question question) {
    return new DecisionRequest(state, Map.of(name, question));
}

List<String> labels(int n) {
    var out = new ArrayList<String>(n);
    for (var i = 0; i < n; i++) out.add("label-" + i);
    return out;
}
