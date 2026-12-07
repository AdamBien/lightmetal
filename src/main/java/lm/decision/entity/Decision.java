package lm.decision.entity;

import java.util.List;

// One answered request: an answer per question in question order, the tokens the state and
// the questions consumed, and the wall-clock time the request took.
public record Decision(String model, List<Answer> answers, int inputTokens, double latencyMs) {

    public Decision {
        answers = List.copyOf(answers);
    }
}
