package lm.decision.control;

// What a decider needs from a decoder: plain tokenization, the last token's final hidden
// state for tokens appended to the sequence, and control over the kept prefix.
public interface Encoder extends AutoCloseable {

    int[] tokenize(String text);

    // decode the tokens after the kept prefix; the hidden state of the last one
    float[] encode(int[] tokens, boolean bidirectional);

    // decode the tokens after the kept prefix without reading any of them, for a state that only
    // the questions behind it look at
    default void remember(int[] tokens) {
        encode(tokens, true);
    }

    // keep the first `keep` tokens of the sequence, drop the rest
    void truncate(int keep);

    // drop the whole sequence
    void reset();

    int hiddenSize();

    // the most tokens one prompt (state plus one question) may hold
    int window();

    @Override
    void close();
}
