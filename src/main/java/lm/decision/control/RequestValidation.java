package lm.decision.control;

import module java.base;

import lm.decision.entity.DecisionRequest;
import lm.decision.entity.Question;

// Every rule of R3.1–R3.7: collects every problem first and rejects once, naming all of
// them, so a client fixes a request in one round trip.
public final class RequestValidation {

    private RequestValidation() {
    }

    public static void validate(DecisionRequest request) {
        var problems = problems(request);
        if (!problems.isEmpty()) {
            throw new IllegalArgumentException(String.join("; ", problems));
        }
    }

    public static List<String> problems(DecisionRequest request) {
        var problems = new ArrayList<String>();
        if (request.state() == null || request.state().isBlank()) {
            problems.add("state must not be empty");
        }
        if (request.questions().isEmpty()) {
            problems.add("questions must contain at least one question");
        }
        request.questions().forEach((name, question) -> problems.addAll(problems(name, question)));
        return problems;
    }

    static List<String> problems(String name, Question question) {
        var problems = new ArrayList<String>();
        var label = "question '" + name + "'";
        if (question.text() == null || question.text().isBlank()) {
            problems.add(label + ": instructions must not be empty");
        }
        switch (question) {
            case Question.Noul _ -> { }
            case Question.Choice c -> problems.addAll(values(label, "options", "option", c.options()));
            case Question.Score s -> problems.addAll(values(label, "levels", "level", s.levels()));
        }
        return problems;
    }

    static List<String> values(String label, String plural, String singular, List<String> values) {
        var problems = new ArrayList<String>();
        if (values.size() < Question.MIN_OPTIONS) {
            problems.add(label + ": " + plural + " must contain at least " + Question.MIN_OPTIONS + " entries");
        }
        if (values.size() > Question.MAX_OPTIONS) {
            problems.add(label + ": " + plural + " must contain at most " + Question.MAX_OPTIONS + " entries");
        }
        if (values.stream().anyMatch(v -> v == null || v.isBlank())) {
            problems.add(label + ": " + singular + " labels must not be empty");
        }
        var duplicates = values.stream()
                .filter(Objects::nonNull)
                .collect(Collectors.groupingBy(v -> v, LinkedHashMap::new, Collectors.counting()))
                .entrySet().stream()
                .filter(e -> e.getValue() > 1)
                .map(Map.Entry::getKey)
                .toList();
        if (!duplicates.isEmpty()) {
            problems.add(label + ": duplicate " + singular + " labels " + duplicates);
        }
        return problems;
    }
}
