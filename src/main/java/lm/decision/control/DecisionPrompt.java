package lm.decision.control;

import module java.base;

import lm.decision.entity.Question;

// The strands-chat prompt: Gemma 4's user turn carrying the state, then one question per
// prompt inside the same turn, closed by the model turn whose last token the readout reads.
// Control tokens go by id; every run of text between them is tokenized as plain text, so a
// state that spells a control token stays text.
public final class DecisionPrompt {

    public sealed interface Piece permits Control, Text {}
    public record Control(int id) implements Piece {}
    public record Text(String text) implements Piece {}

    static final Map<String, String> HEADERS = Map.of(
            "noul", "Decide whether the statement is true of the state.",
            "choice", "Select exactly one option.",
            "score", "Rate the state against the ordered levels below (lowest first).");

    private DecisionPrompt() {
    }

    public static List<Piece> statePart(String state) {
        var pieces = new ArrayList<Piece>();
        pieces.add(new Control(Codes.BOS));
        pieces.add(new Control(Codes.TURN_OPEN));
        pieces.add(new Text("user\n<state>\n"));
        if (state != null && !state.isEmpty()) pieces.add(new Text(state + "\n"));
        pieces.add(new Text("</state>\n"));
        return pieces;
    }

    public static List<Piece> questionPart(Question question) {
        var pieces = new ArrayList<Piece>();
        var kind = question.type();
        pieces.add(new Text("<question type=\"" + kind + "\">\n" + HEADERS.get(kind) + "\n"));
        var instructions = question.text() == null ? "" : question.text();
        if (!instructions.isEmpty()) pieces.add(new Text(instructions + "\n"));
        pieces.add(new Text("<options>\n"));
        var options = question.options();
        var descriptions = question.descriptions();
        for (var i = 0; i < options.size(); i++) {
            pieces.add(new Text(optionLine(Codes.ALL.get(i), options.get(i), descriptions.get(i))));
        }
        pieces.add(new Text("</options>\n"));
        pieces.add(new Text("Answer with the code of one option.\n</question>"));
        pieces.add(new Control(Codes.TURN_CLOSE));
        pieces.add(new Text("\n"));
        pieces.add(new Control(Codes.TURN_OPEN));
        pieces.add(new Text("model\n"));
        return pieces;
    }

    // "A. name — description", each collapsed to one line
    static String optionLine(String code, String name, String description) {
        var n = collapse(name);
        var d = collapse(description);
        return code + "."
                + (n.isEmpty() ? "" : " " + n)
                + (d.isEmpty() ? "" : " — " + d)
                + "\n";
    }

    static String collapse(String s) {
        return PythonText.collapse(s);
    }

    // the prompt as text, control tokens spelled out — for logs and golden comparisons
    public static String text(List<Piece> pieces) {
        var out = new StringBuilder();
        for (var p : pieces) {
            switch (p) {
                case Text t -> out.append(t.text());
                case Control c -> out.append(switch (c.id()) {
                    case Codes.BOS -> "<bos>";
                    case Codes.TURN_OPEN -> "<|turn>";
                    case Codes.TURN_CLOSE -> "<turn|>";
                    default -> "<" + c.id() + ">";
                });
            }
        }
        return out.toString();
    }

    // control ids as given; each maximal run of text in one plain-text tokenizer call
    public static int[] encode(List<Piece> pieces, Function<String, int[]> tokenizer) {
        var ids = new ArrayList<Integer>();
        var run = new StringBuilder();
        for (var p : pieces) {
            switch (p) {
                case Text t -> run.append(t.text());
                case Control c -> {
                    flush(run, tokenizer, ids);
                    ids.add(c.id());
                }
            }
        }
        flush(run, tokenizer, ids);
        return ids.stream().mapToInt(Integer::intValue).toArray();
    }

    static void flush(StringBuilder run, Function<String, int[]> tokenizer, List<Integer> ids) {
        if (run.isEmpty()) return;
        for (var id : tokenizer.apply(run.toString())) ids.add(id);
        run.setLength(0);
    }
}
