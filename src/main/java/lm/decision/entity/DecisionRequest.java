package lm.decision.entity;

import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

// A state and the named questions asked about it, in request order.
public record DecisionRequest(String state, Map<String, Question> questions) {

    public DecisionRequest {
        questions = questions == null ? Map.of() : new LinkedHashMap<>(questions);
    }

    public DecisionRequest(String state, List<Question> questions) {
        this(state, named(questions));
    }

    static Map<String, Question> named(List<Question> questions) {
        var out = new LinkedHashMap<String, Question>();
        if (questions == null) return out;
        for (var q : questions) out.put(q.type() + "_" + out.size(), q);
        return out;
    }
}
