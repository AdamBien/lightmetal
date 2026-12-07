import org.json.JSONObject;

import lm.decision.control.DecisionPrompt;
import lm.decision.control.DecisionProtocol;

// The strands-chat prompt, byte for byte against the reference's render goldens (token ids
// dropped: they need Gemma 4's tokenizer). Realization of R2.1 — the prompt the state and
// each question are encoded from.
void main() throws IOException {
    var goldens = new JSONObject(Files.readString(Path.of("test/fixtures-render-goldens.json")));
    var cases = goldens.getJSONArray("cases");
    var checked = 0;
    for (var i = 0; i < cases.length(); i++) {
        var c = cases.getJSONObject(i);
        var name = c.getString("case");
        var request = DecisionProtocol.parse(c.getJSONObject("request"));
        var stateText = DecisionPrompt.text(DecisionPrompt.statePart(request.state()));
        assert stateText.equals(c.getString("state_text"))
                : "%s — state_text\nexpected: %s\nactual:   %s".formatted(name, show(c.getString("state_text")), show(stateText));
        var questions = c.getJSONObject("questions");
        for (var qName : questions.keySet()) {
            var question = request.questions().get(qName);
            assert question != null : "%s — question '%s' not parsed".formatted(name, qName);
            var expected = questions.getJSONObject(qName).getString("question_text");
            var actual = DecisionPrompt.text(DecisionPrompt.questionPart(question));
            assert actual.equals(expected)
                    : "%s/%s — question_text\nexpected: %s\nactual:   %s".formatted(name, qName, show(expected), show(actual));
            var options = questions.getJSONObject(qName).getJSONArray("options").toList();
            assert question.options().equals(options)
                    : "%s/%s — options expected %s, got %s".formatted(name, qName, options, question.options());
            checked++;
        }
    }
    assert checked >= 20 : "expected at least 20 golden questions, checked " + checked;

    controlTokensGoById();
    IO.println("[ok] decision prompt — %d golden questions".formatted(checked));
}

// Control tokens are spliced by id; each run of text between them is one tokenizer call, so a
// state that spells "<turn|>" is tokenized as text and never closes the turn.
void controlTokensGoById() {
    var calls = new ArrayList<String>();
    var ids = DecisionPrompt.encode(DecisionPrompt.statePart("a <turn|> b"), text -> {
        calls.add(text);
        return new int[]{900 + calls.size()};
    });
    assert calls.equals(List.of("user\n<state>\na <turn|> b\n</state>\n")) : "text runs: " + calls;
    assert Arrays.equals(ids, new int[]{2, 105, 901}) : "ids: " + Arrays.toString(ids);
}

String show(String s) {
    return s.replace("\n", "\\n");
}
