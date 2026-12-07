package lm.decision.control;

import module java.base;

import org.json.JSONArray;
import org.json.JSONObject;
import org.json.JSONTokener;

import lm.decision.entity.Answer;
import lm.decision.entity.Decision;
import lm.decision.entity.DecisionRequest;
import lm.decision.entity.Question;

// The Strands Decider client protocol: a state with named questions in, named answers with
// probabilities, usage and latency out, errors as {"detail": …}. Values are rounded to four
// places as the reference serves them.
public final class DecisionProtocol {

    static final String DEFAULT_MODEL = "strands-decider-latest";

    private DecisionProtocol() {
    }

    public static DecisionRequest parse(String json) {
        JSONObject root;
        try {
            root = new JSONObject(new JSONTokener(json));
        } catch (RuntimeException e) {
            throw new IllegalArgumentException("malformed JSON: " + e.getMessage());
        }
        return parse(root);
    }

    public static DecisionRequest parse(JSONObject root) {
        if (root.has("audio") && !root.isNull("audio")) {
            throw new IllegalArgumentException("audio input is not supported");
        }
        if (root.has("images") && root.optJSONArray("images") != null && !root.getJSONArray("images").isEmpty()) {
            throw new IllegalArgumentException("images are not supported by this decider");
        }
        var state = content(root.opt("state"));
        var questions = new LinkedHashMap<String, Question>();
        var qs = root.optJSONObject("questions");
        if (qs == null) {
            if (root.has("questions")) throw new IllegalArgumentException("questions must be an object of named questions");
        } else {
            for (var name : qs.keySet()) {
                var q = qs.optJSONObject(name);
                if (q == null) throw new IllegalArgumentException("question '" + name + "' must be an object");
                questions.put(name, question(name, q));
            }
        }
        return new DecisionRequest(state, questions);
    }

    // the model a request names, when it names one other than the protocol's placeholder
    public static Optional<String> model(String json) {
        try {
            var root = new JSONObject(new JSONTokener(json));
            var model = root.optString("model", "");
            return model.isBlank() || DEFAULT_MODEL.equals(model) ? Optional.empty() : Optional.of(model);
        } catch (RuntimeException e) {
            return Optional.empty();
        }
    }

    static Question question(String name, JSONObject q) {
        var criteria = q.opt("criteria");
        var type = q.has("type") ? q.optString("type", "") : inferType(name, criteria);
        var instructions = content(q.opt("instructions"));
        return switch (type) {
            case "noul" -> noul(name, instructions, criteria);
            case "choice" -> choice(name, instructions, criteria);
            case "score" -> score(name, instructions, criteria);
            default -> throw new IllegalArgumentException(
                    "question '" + name + "': type must be noul, choice or score, not '" + type + "'");
        };
    }

    static String inferType(String name, Object criteria) {
        if (criteria == null || JSONObject.NULL.equals(criteria)) return "noul";
        if (criteria instanceof JSONObject o) {
            return Question.Noul.OPTIONS.containsAll(o.keySet()) ? "noul" : "choice";
        }
        if (criteria instanceof JSONArray) return "score";
        throw new IllegalArgumentException("question '" + name + "': cannot tell the type from its criteria; give `type`");
    }

    static Question noul(String name, String instructions, Object criteria) {
        var overrides = new LinkedHashMap<String, String>();
        if (criteria instanceof JSONObject o) {
            for (var key : o.keySet()) {
                if (!Question.Noul.OPTIONS.contains(key)) {
                    throw new IllegalArgumentException("question '" + name + "': noul criteria keys must be true or false, not '" + key + "'");
                }
                overrides.put(key, content(o.opt(key)));
            }
        } else if (criteria != null && !JSONObject.NULL.equals(criteria)) {
            throw new IllegalArgumentException("question '" + name + "': noul criteria must be an object");
        }
        return new Question.Noul(instructions, overrides);
    }

    static Question choice(String name, String instructions, Object criteria) {
        if (!(criteria instanceof JSONObject o)) {
            throw new IllegalArgumentException("question '" + name + "': choice criteria must be an object of option descriptions");
        }
        var options = new ArrayList<String>();
        var descriptions = new ArrayList<String>();
        for (var key : o.keySet()) {
            options.add(key);
            descriptions.add(content(o.opt(key)));
        }
        return new Question.Choice(instructions, options, descriptions);
    }

    static Question score(String name, String instructions, Object criteria) {
        if (!(criteria instanceof JSONArray a)) {
            throw new IllegalArgumentException("question '" + name + "': score criteria must be a list of levels, lowest first");
        }
        var levels = new ArrayList<String>();
        for (var i = 0; i < a.length(); i++) {
            var level = a.opt(i);
            if (!(level instanceof String s)) {
                throw new IllegalArgumentException("question '" + name + "': score levels must be strings");
            }
            levels.add(s);
        }
        return new Question.Score(instructions, levels);
    }

    // a string stripped; structured content as indented JSON in its own key order; null empty
    static String content(Object value) {
        if (value == null || JSONObject.NULL.equals(value)) return "";
        if (value instanceof String s) return PythonText.strip(s);
        if (value instanceof JSONObject || value instanceof JSONArray) return PythonJson.dumps(value);
        throw new IllegalArgumentException("content must be a string, an object or an array, not " + value.getClass().getSimpleName());
    }

    public static JSONObject toJson(Decision decision) {
        var answers = new JSONObject();
        for (var a : decision.answers()) answers.put(a.name(), toJson(a));
        return new JSONObject()
                .put("model", decision.model())
                .put("answers", answers)
                .put("usage", new JSONObject()
                        .put("input_tokens", decision.inputTokens())
                        .put("output_tokens", decision.answers().size()))
                .put("latency_ms", round(decision.latencyMs(), 2));
    }

    public static JSONObject toJson(Answer a) {
        var json = new JSONObject().put("type", a.type());
        switch (a.question()) {
            case Question.Noul _ -> json.put("noul", round(a.probabilityOf("true"), 4));
            case Question.Choice c -> {
                var probabilities = new JSONObject();
                for (var i = 0; i < c.options().size(); i++) {
                    probabilities.put(c.options().get(i), round(a.probabilities().get(i), 4));
                }
                json.put("choice", c.options().get(a.chosenIndex()))
                        .put("probabilities", probabilities)
                        .put("confidence", round(a.confidence(), 4));
            }
            case Question.Score s -> {
                var legend = new JSONObject();
                var probabilities = new JSONObject();
                for (var i = 0; i < s.levels().size(); i++) {
                    legend.put(Integer.toString(i), s.levels().get(i));
                    probabilities.put(Integer.toString(i), round(a.probabilities().get(i), 4));
                }
                json.put("score", round(a.score(), 4))
                        .put("legend", legend)
                        .put("probabilities", probabilities)
                        .put("confidence", round(a.confidence(), 4));
            }
        }
        return json;
    }

    public static JSONObject error(String detail) {
        return new JSONObject().put("detail", detail);
    }

    static double round(double value, int places) {
        return BigDecimal.valueOf(value).setScale(places, RoundingMode.HALF_EVEN).doubleValue();
    }
}
