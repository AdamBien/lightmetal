package lm.conversion.entity;

import module java.base;

// A tokenizer as a GGUF states it: every token with its type, the BPE merges, the special
// token ids and the chat templates. `statedSize` counts the base vocabulary plus every
// added token, the row count an embedding table is cut to.
public record Vocabulary(List<String> tokens, int[] types, List<String> merges, Map<String, Long> specialTokens,
                         Map<String, Boolean> addsSpecialToken, Map<String, String> chatTemplates, int statedSize) {

    public static final int NORMAL = 1;
    public static final int CONTROL = 3;
    public static final int USER_DEFINED = 4;
    public static final int BYTE = 6;
    public static final String DEFAULT_TEMPLATE = "default";

    static final float SCORE = -1000.0f;
    static final Map<String, String> ID_KEYS = Map.of(
            "bos", "tokenizer.ggml.bos_token_id",
            "eos", "tokenizer.ggml.eos_token_id",
            "unk", "tokenizer.ggml.unknown_token_id",
            "sep", "tokenizer.ggml.seperator_token_id",
            "pad", "tokenizer.ggml.padding_token_id",
            "mask", "tokenizer.ggml.mask_token_id");
    static final Map<String, String> ADD_KEYS = Map.of(
            "bos", "tokenizer.ggml.add_bos_token",
            "eos", "tokenizer.ggml.add_eos_token",
            "sep", "tokenizer.ggml.add_sep_token");

    // tokens that must stay visible in the output become user-defined instead of control
    public Vocabulary withUserDefined(Set<String> visible) {
        var adjusted = types.clone();
        for (var i = 0; i < adjusted.length; i++) {
            if (visible.contains(tokens.get(i))) adjusted[i] = USER_DEFINED;
        }
        return new Vocabulary(tokens, adjusted, merges, specialTokens, addsSpecialToken, chatTemplates, statedSize);
    }

    public void describe(String model, Metadata metadata) {
        metadata.text("tokenizer.ggml.model", model)
                .texts("tokenizer.ggml.tokens", tokens)
                .f32s("tokenizer.ggml.scores", scores())
                .i32s("tokenizer.ggml.token_type", types)
                .texts("tokenizer.ggml.merges", merges);
        specialTokens.entrySet().stream()
                .filter(token -> ID_KEYS.containsKey(token.getKey()))
                .forEach(token -> metadata.u32(ID_KEYS.get(token.getKey()), token.getValue()));
        addsSpecialToken.entrySet().stream()
                .filter(token -> ADD_KEYS.containsKey(token.getKey()))
                .forEach(token -> metadata.bool(ADD_KEYS.get(token.getKey()), token.getValue()));
        describeChatTemplates(metadata);
    }

    void describeChatTemplates(Metadata metadata) {
        var named = chatTemplates.keySet().stream()
                .filter(name -> !DEFAULT_TEMPLATE.equals(name))
                .toList();
        named.forEach(name -> metadata.text("tokenizer.chat_template." + name, chatTemplates.get(name)));
        if (!named.isEmpty()) {
            metadata.texts("tokenizer.chat_templates", named);
        }
        if (chatTemplates.containsKey(DEFAULT_TEMPLATE)) {
            metadata.text("tokenizer.chat_template", chatTemplates.get(DEFAULT_TEMPLATE));
        }
    }

    float[] scores() {
        var scores = new float[tokens.size()];
        Arrays.fill(scores, SCORE);
        return scores;
    }
}
