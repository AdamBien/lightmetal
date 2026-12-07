package lm.decision.entity;

import java.util.List;

import lm.decision.control.Confidence;

// One question's answer: the probability of each option in code order, and what the decider
// concludes from it — the chosen value and how sure it is, both between 0 and 1 for the
// confidence.
public record Answer(String name, Question question, List<Double> probabilities) {

    public Answer {
        probabilities = List.copyOf(probabilities);
    }

    public String type() {
        return question.type();
    }

    public double probabilityOf(String option) {
        var i = question.options().indexOf(option);
        return i < 0 ? 0.0 : probabilities.get(i);
    }

    public int chosenIndex() {
        var best = 0;
        for (var i = 1; i < probabilities.size(); i++) {
            if (probabilities.get(i) > probabilities.get(best)) best = i;
        }
        return best;
    }

    // the chosen value: "true"/"false", the option label, or the expected level of a score
    public String value() {
        return switch (question) {
            case Question.Noul _ -> probabilityOf("true") >= 0.5 ? "true" : "false";
            case Question.Choice _ -> question.options().get(chosenIndex());
            case Question.Score _ -> Double.toString(score());
        };
    }

    public double score() {
        var sum = 0.0;
        for (var i = 0; i < probabilities.size(); i++) sum += i * probabilities.get(i);
        return sum;
    }

    public double confidence() {
        return switch (question) {
            case Question.Noul _ -> Math.max(probabilityOf("true"), probabilityOf("false"));
            case Question.Choice _ -> Confidence.ofChoice(probabilities);
            case Question.Score _ -> Confidence.ofScore(probabilities);
        };
    }
}
