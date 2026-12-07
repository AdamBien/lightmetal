package lm.decision.entity;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;

// One typed ask about a state, normalised to its options in code order and their
// descriptions: a noul question offers false then true, a choice question its labels in
// request order, a score question the level indices "0".."L-1" described by the levels.
public sealed interface Question permits Question.Noul, Question.Choice, Question.Score {

    int MAX_OPTIONS = 255;
    int MIN_OPTIONS = 2;

    String text();

    String type();

    // the answer values in code order
    List<String> options();

    // one description per option, "" for a bare label
    List<String> descriptions();

    record Noul(String text, Map<String, String> criteria) implements Question {

        public static final List<String> OPTIONS = List.of("false", "true");
        public static final Map<String, String> DEFAULT_CRITERIA = Map.of(
                "false", "the statement does not hold for this state",
                "true", "the statement holds for this state");

        public Noul(String text) {
            this(text, Map.of());
        }

        public Noul {
            criteria = criteria == null ? Map.of() : Map.copyOf(criteria);
        }

        @Override
        public String type() {
            return "noul";
        }

        @Override
        public List<String> options() {
            return OPTIONS;
        }

        @Override
        public List<String> descriptions() {
            return OPTIONS.stream()
                    .map(k -> criteria.containsKey(k) ? criteria.get(k) : DEFAULT_CRITERIA.get(k))
                    .toList();
        }
    }

    record Choice(String text, List<String> options, List<String> descriptions) implements Question {

        public Choice(String text, List<String> options) {
            this(text, options, null);
        }

        public Choice {
            options = options == null ? List.of() : new ArrayList<>(options);
            if (descriptions == null || descriptions.size() != options.size()) {
                descriptions = options.stream().map(_ -> "").toList();
            } else {
                descriptions = descriptions.stream().map(d -> d == null ? "" : d).toList();
            }
        }

        @Override
        public String type() {
            return "choice";
        }
    }

    record Score(String text, List<String> levels) implements Question {

        public Score {
            levels = levels == null ? List.of() : new ArrayList<>(levels);
        }

        @Override
        public String type() {
            return "score";
        }

        @Override
        public List<String> options() {
            var out = new ArrayList<String>(levels.size());
            for (var i = 0; i < levels.size(); i++) out.add(Integer.toString(i));
            return out;
        }

        @Override
        public List<String> descriptions() {
            return levels.stream().map(l -> l == null ? "" : l).toList();
        }
    }
}
