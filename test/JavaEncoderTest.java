import lm.configuration.control.ZCfg;
import lm.decision.boundary.Decider;
import lm.decision.control.Codes;
import lm.decision.control.JavaEncoder;
import lm.decision.entity.DecisionRequest;
import lm.decision.entity.Question;

// The Java encoder on a crafted Gemma 4 decoder: four layers, the last two reading the keys of the
// first two, random weights. The expected hidden states come from Reference below, the same model
// written as naively as possible in double precision.
static final int HIDDEN = 32;
static final int HEADS = 2;
static final int FULL_HEAD = 32;
static final int SLIDING_HEAD = 16;
static final int LAYER_INPUT = 32;
static final int LAYERS = 4;
static final int OWN_KEYS = 2;
static final int BF16 = 30;
static final int Q8_0 = 8;
static final double TOLERANCE = 2e-3;

void main() throws IOException {
    var dir = Files.createTempDirectory("java-encoder");
    for (var type : List.of(BF16, Q8_0)) {
        var model = new Model(type);
        var gguf = model.write(dir.resolve("crafted-" + type + ".gguf"));
        hiddenStates(gguf, new Reference(model), type);
    }
    var gguf = dir.resolve("crafted-" + BF16 + ".gguf");
    tokenizer(gguf);
    refusals(dir);
    decider(gguf);
    IO.println("[ok] java encoder");
}

void hiddenStates(Path gguf, Reference reference, int type) {
    var encoder = JavaEncoder.load(gguf, 1000);
    var random = new Random(7);
    var state = random.ints(5, 0, Model.VOCABULARY).toArray();
    var question = random.ints(3, 0, Model.VOCABULARY).toArray();
    // longer than one slab of 256 tokens, and not a multiple of it
    var longState = random.ints(300, 0, Model.VOCABULARY).toArray();

    same("type %d: one token".formatted(type), encoder.encode(new int[]{42}, true), reference.encode(new int[]{42}));
    for (var prefix : List.of(state, longState)) {
        var label = "type %d: %d state tokens".formatted(type, prefix.length);
        encoder.reset();
        encoder.remember(prefix);
        var first = encoder.encode(question, true);
        same(label, first, reference.encode(prefix, question));
        encoder.truncate(prefix.length);
        encoder.encode(state, true);
        encoder.truncate(prefix.length);
        assert Arrays.equals(first, encoder.encode(question, true)) : label + ": a question in between changed the next one";
    }
}

void same(String label, float[] actual, double[] expected) {
    assert actual.length == expected.length : label + ": width " + actual.length;
    for (var i = 0; i < actual.length; i++) {
        assert Math.abs(actual[i] - expected[i]) < TOLERANCE
                : "%s: feature %d is %f, expected %f".formatted(label, i, actual[i], expected[i]);
    }
}

void tokenizer(Path gguf) {
    var encoder = JavaEncoder.load(gguf, 1000);
    record Case(String text, List<String> pieces) {
    }
    for (var c : List.of(
            new Case("AB", List.of("AB")),
            new Case("ABC", List.of("AB", "C")),
            // the merge ranked first wins over the one further left
            new Case("CAB", List.of("C", "AB")),
            new Case("A B", List.of("A", " ", "B")),
            // no character token: one token per UTF-8 byte
            new Case("ä", List.of("<0xC3>", "<0xA4>")),
            // a control token spelled out stays text
            new Case("<bos>", List.of("<0x3C>", "<0x62>", "<0x6F>", "<0x73>", "<0x3E>")),
            new Case("", List.of()))) {
        var pieces = IntStream.of(encoder.tokenize(c.text())).mapToObj(encoder::piece).toList();
        assert pieces.equals(c.pieces()) : "'%s' became %s, expected %s".formatted(c.text(), pieces, c.pieces());
    }
}

void refusals(Path dir) throws IOException {
    var experts = new Model(BF16);
    experts.metadata.put("gemma4.expert_count", 8);
    refused(experts.write(dir.resolve("experts.gguf")), "experts");
    var otherArchitecture = new Model(BF16);
    otherArchitecture.metadata.put("general.architecture", "llama");
    refused(otherArchitecture.write(dir.resolve("llama.gguf")), "architecture llama");
    var incomplete = new Model(BF16);
    incomplete.tensors.remove("blk.3.ffn_up.weight");
    refused(incomplete.write(dir.resolve("incomplete.gguf")), "blk.3.ffn_up.weight");
    refused(Files.writeString(dir.resolve("text.gguf"), "no GGUF at all, only text"), "not a GGUF file");
    var whole = new Model(BF16).write(dir.resolve("truncated.gguf"));
    try (var channel = FileChannel.open(whole, StandardOpenOption.WRITE)) {
        channel.truncate(channel.size() / 2);
    }
    refused(whole, "ends inside tensor");
}

void refused(Path gguf, String reason) {
    try {
        JavaEncoder.load(gguf, 1000);
    } catch (IllegalStateException e) {
        assert e.getMessage().contains(gguf.toString()) && e.getMessage().contains(reason)
                : "R1.5 — file and reason '%s' not named: %s".formatted(reason, e.getMessage());
        return;
    }
    throw new AssertionError("R1.5 — a decoder must be refused: " + reason);
}

// the whole path from a file to answers, on a machine without libllama
void decider(Path gguf) throws IOException {
    writeReadout(Path.of(gguf.toString().replace(".gguf", ".readout.safetensors")));
    System.setProperty(Decider.ENCODER, "java");
    ZCfg.load("lightmetal-tests-no-such-file");
    try (var decider = Decider.load(gguf)) {
        var both = new LinkedHashMap<String, Question>();
        both.put("urgent", new Question.Noul("URGENT"));
        both.put("team", new Question.Choice("TEAM", List.of("A", "B", "C")));
        var together = decider.decide(new DecisionRequest("STATE", both)).answers();
        var alone = decider.decide(new DecisionRequest("STATE", Map.of("team", both.get("team")))).answers();
        assert together.get(1).probabilities().equals(alone.get(0).probabilities())
                : "R2.1 — an answer depends on the other questions: %s, alone %s".formatted(together.get(1), alone.get(0));
        assert together.equals(decider.decide(new DecisionRequest("STATE", both)).answers())
                : "R2.6 — the same request gave another answer";
    }
    System.setProperty(Decider.ENCODER, "gpu");
    ZCfg.load("lightmetal-tests-no-such-file");
    try {
        Decider.load(gguf);
        throw new AssertionError("an unknown encoder must be refused");
    } catch (IllegalStateException e) {
        assert e.getMessage().contains("decision.encoder") && e.getMessage().contains("gpu") : e.getMessage();
    }
}

void writeReadout(Path file) throws IOException {
    var random = new Random(3);
    var bytes = Codes.ALL.size() * HIDDEN * Float.BYTES;
    var header = "{\"weight\":{\"dtype\":\"F32\",\"shape\":[%d,%d],\"data_offsets\":[0,%d]}}"
            .formatted(Codes.ALL.size(), HIDDEN, bytes).getBytes(StandardCharsets.UTF_8);
    var buffer = ByteBuffer.allocate(8 + header.length + bytes).order(ByteOrder.LITTLE_ENDIAN);
    buffer.putLong(header.length).put(header);
    while (buffer.hasRemaining()) buffer.putFloat((float) random.nextGaussian());
    Files.write(file, buffer.array());
}

// ---------------------------------------------------------------------------------------------

record Weights(int type, int rows, int columns, double[][] values) {
}

// the crafted decoder: its metadata, and its weights as the file can represent them
static final class Model {
    static final List<String> TOKENS = tokens();
    static final int VOCABULARY = TOKENS.size();

    final Map<String, Object> metadata = new LinkedHashMap<>();
    final Map<String, Weights> tensors = new LinkedHashMap<>();
    final Random random = new Random(1);

    Model(int type) {
        metadata.put("general.architecture", "gemma4");
        metadata.put("general.name", "Crafted");
        metadata.put("gemma4.block_count", LAYERS);
        metadata.put("gemma4.embedding_length", HIDDEN);
        metadata.put("gemma4.embedding_length_per_layer_input", LAYER_INPUT);
        metadata.put("gemma4.attention.head_count", HEADS);
        metadata.put("gemma4.attention.head_count_kv", 1);
        metadata.put("gemma4.attention.shared_kv_layers", LAYERS - OWN_KEYS);
        metadata.put("gemma4.attention.key_length", FULL_HEAD);
        metadata.put("gemma4.attention.key_length_swa", SLIDING_HEAD);
        metadata.put("gemma4.attention.layer_norm_rms_epsilon", 1e-6f);
        metadata.put("gemma4.attention.sliding_window_pattern", List.of(true, false, true, false));
        metadata.put("gemma4.feed_forward_length", List.of(64, 64, 96, 96));
        metadata.put("gemma4.rope.freq_base", 1_000_000f);
        metadata.put("gemma4.rope.freq_base_swa", 10_000f);
        metadata.put("tokenizer.ggml.tokens", TOKENS);
        metadata.put("tokenizer.ggml.merges", Codes.ALL.stream().filter(c -> c.length() == 2)
                .map(c -> c.charAt(0) + " " + c.charAt(1)).toList());
        var divisors = new double[1][FULL_HEAD / 2];
        for (var i = 0; i < FULL_HEAD / 2; i++) divisors[0][i] = i < FULL_HEAD / 8 ? 1 : 1e30f;
        tensors.put("rope_freqs.weight", new Weights(0, 1, FULL_HEAD / 2, divisors));
        matrix("token_embd.weight", type, VOCABULARY, HIDDEN);
        matrix("per_layer_token_embd.weight", type, VOCABULARY, LAYERS * LAYER_INPUT);
        matrix("per_layer_model_proj.weight", type, LAYERS * LAYER_INPUT, HIDDEN);
        vector("per_layer_proj_norm.weight", LAYER_INPUT);
        vector("output_norm.weight", HIDDEN);
        for (var layer = 0; layer < LAYERS; layer++) {
            var block = "blk." + layer + ".";
            var head = layer % 2 == 0 ? SLIDING_HEAD : FULL_HEAD;
            var width = layer < OWN_KEYS ? 64 : 96;
            for (var norm : List.of("attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm", "post_norm")) {
                vector(block + norm + ".weight", HIDDEN);
            }
            vector(block + "attn_q_norm.weight", head);
            vector(block + "attn_k_norm.weight", head);
            vector(block + "layer_output_scale.weight", 1);
            matrix(block + "attn_q.weight", type, HEADS * head, HIDDEN);
            matrix(block + "attn_k.weight", type, head, HIDDEN);
            matrix(block + "attn_v.weight", type, head, HIDDEN);
            matrix(block + "attn_output.weight", type, HIDDEN, HEADS * head);
            matrix(block + "ffn_gate.weight", type, width, HIDDEN);
            matrix(block + "ffn_up.weight", type, width, HIDDEN);
            matrix(block + "ffn_down.weight", type, HIDDEN, width);
            matrix(block + "inp_gate.weight", type, LAYER_INPUT, HIDDEN);
            matrix(block + "proj.weight", type, HIDDEN, LAYER_INPUT);
        }
    }

    // Gemma 4's control ids, every byte, and the letters and answer codes as single tokens
    static List<String> tokens() {
        var tokens = new ArrayList<String>(List.of("<pad>", "<eos>", "<bos>", "▁"));
        Codes.ALL.stream().limit(Codes.TURN_OPEN - tokens.size()).forEach(tokens::add);
        tokens.add("<|turn>");
        tokens.add("<turn|>");
        Codes.ALL.stream().filter(code -> !tokens.contains(code)).toList().forEach(tokens::add);
        for (var b = 0; b < 256; b++) tokens.add("<0x%02X>".formatted(b));
        return List.copyOf(tokens);
    }

    void vector(String name, int length) {
        var values = new double[1][length];
        for (var i = 0; i < length; i++) values[0][i] = 0.5f + random.nextFloat();
        tensors.put(name, new Weights(0, 1, length, values));
    }

    void matrix(String name, int type, int rows, int columns) {
        var values = new double[rows][columns];
        for (var row : values) {
            for (var i = 0; i < columns; i++) row[i] = random.nextGaussian() / Math.sqrt(columns);
            if (type == BF16) for (var i = 0; i < columns; i++) row[i] = Float.intBitsToFloat(bf16(row[i]) << 16);
            else for (var from = 0; from < columns; from += 32) quantize(row, from);
        }
        tensors.put(name, new Weights(type, rows, columns, values));
    }

    static short bf16(double value) {
        return (short) (Float.floatToRawIntBits((float) value) >>> 16);
    }

    static float scale(double[] row, int from) {
        var largest = IntStream.range(from, from + 32).mapToDouble(i -> Math.abs(row[i])).max().orElseThrow();
        return Float.float16ToFloat(Float.floatToFloat16((float) (largest / 127)));
    }

    static void quantize(double[] row, int from) {
        var scale = scale(row, from);
        for (var i = from; i < from + 32; i++) row[i] = Math.clamp(Math.round(row[i] / scale), -127, 127) * (double) scale;
    }

    Path write(Path file) throws IOException {
        var out = ByteBuffer.allocate(8 << 20).order(ByteOrder.LITTLE_ENDIAN);
        out.put("GGUF".getBytes(StandardCharsets.US_ASCII)).putInt(3).putLong(tensors.size()).putLong(metadata.size());
        metadata.forEach((key, value) -> {
            text(out, key);
            out.putInt(type(value));
            value(out, value);
        });
        var data = ByteBuffer.allocate(8 << 20).order(ByteOrder.LITTLE_ENDIAN);
        tensors.forEach((name, weights) -> {
            text(out, name);
            out.putInt(2).putLong(weights.columns()).putLong(weights.rows()).putInt(weights.type()).putLong(data.position());
            for (var row : weights.values()) encode(data, weights.type(), row);
            while (data.position() % 32 != 0) data.put((byte) 0);
        });
        while (out.position() % 32 != 0) out.put((byte) 0);
        out.put(data.flip()).flip();
        try (var channel = FileChannel.open(file, StandardOpenOption.CREATE, StandardOpenOption.WRITE)) {
            channel.write(out);
        }
        return file;
    }

    static void encode(ByteBuffer data, int type, double[] row) {
        if (type == 0) for (var value : row) data.putFloat((float) value);
        if (type == BF16) for (var value : row) data.putShort(bf16(value));
        if (type != Q8_0) return;
        for (var from = 0; from < row.length; from += 32) {
            // the largest value of a quantized block is 127 steps, so the scale is found again
            var scale = scale(row, from);
            data.putShort(Float.floatToFloat16(scale));
            for (var i = from; i < from + 32; i++) data.put((byte) Math.round(row[i] / scale));
        }
    }

    static int type(Object value) {
        return switch (value) {
            case Integer _ -> 5;
            case Float _ -> 6;
            case Boolean _ -> 7;
            case String _ -> 8;
            default -> 9;
        };
    }

    static void value(ByteBuffer out, Object value) {
        switch (value) {
            case Integer number -> out.putInt(number);
            case Float number -> out.putFloat(number);
            case Boolean flag -> out.put((byte) (flag ? 1 : 0));
            case String text -> text(out, text);
            case List<?> list -> {
                out.putInt(type(list.getFirst())).putLong(list.size());
                list.forEach(element -> value(out, element));
            }
            default -> throw new IllegalArgumentException("no GGUF type for " + value);
        }
    }

    static void text(ByteBuffer out, String text) {
        var bytes = text.getBytes(StandardCharsets.UTF_8);
        out.putLong(bytes.length).put(bytes);
    }
}

// Gemma 4's text decoder after transformers' modeling_gemma4.py: every token through every layer,
// one value at a time. A state never sees the question behind it.
static final class Reference {
    final Map<String, Weights> tensors;

    Reference(Model model) {
        this.tensors = model.tensors;
    }

    double[] encode(int[] tokens) {
        return encode(new int[0], tokens);
    }

    double[] encode(int[] state, int[] question) {
        var tokens = IntStream.concat(IntStream.of(state), IntStream.of(question)).toArray();
        var embeddings = new double[tokens.length][];
        for (var t = 0; t < tokens.length; t++) embeddings[t] = scaled(row("token_embd.weight", tokens[t]), Math.sqrt(HIDDEN));
        var hidden = embeddings.clone();
        var keys = new double[LAYERS][][];
        var values = new double[LAYERS][][];
        for (var layer = 0; layer < LAYERS; layer++) {
            var block = "blk." + layer + ".";
            var full = layer % 2 == 1;
            var head = full ? FULL_HEAD : SLIDING_HEAD;
            var normed = new double[tokens.length][];
            for (var t = 0; t < tokens.length; t++) normed[t] = norm(hidden[t], block + "attn_norm.weight");
            if (layer < OWN_KEYS) {
                keys[layer] = new double[tokens.length][];
                values[layer] = new double[tokens.length][];
                for (var t = 0; t < tokens.length; t++) {
                    keys[layer][t] = rotated(norm(times(block + "attn_k.weight", normed[t]), block + "attn_k_norm.weight"), t, full);
                    values[layer][t] = norm(times(block + "attn_v.weight", normed[t]), null);
                }
            }
            var source = layer < OWN_KEYS ? layer : layer - OWN_KEYS;
            var next = new double[tokens.length][];
            for (var t = 0; t < tokens.length; t++) {
                var queries = times(block + "attn_q.weight", normed[t]);
                var visible = t < state.length ? state.length : tokens.length;
                var mixed = new double[HEADS * head];
                for (var h = 0; h < HEADS; h++) {
                    var query = Arrays.copyOfRange(queries, h * head, (h + 1) * head);
                    var weights = new double[visible];
                    query = rotated(norm(query, block + "attn_q_norm.weight"), t, full);
                    for (var k = 0; k < visible; k++) weights[k] = Math.exp(dot(query, keys[source][k]));
                    var sum = DoubleStream.of(weights).sum();
                    for (var k = 0; k < visible; k++) {
                        for (var i = 0; i < head; i++) mixed[h * head + i] += weights[k] / sum * values[source][k][i];
                    }
                }
                var x = plus(hidden[t], norm(times(block + "attn_output.weight", mixed), block + "post_attention_norm.weight"));
                var in = norm(x, block + "ffn_norm.weight");
                var fed = product(gelu(times(block + "ffn_gate.weight", in)), times(block + "ffn_up.weight", in));
                x = plus(x, norm(times(block + "ffn_down.weight", fed), block + "post_ffw_norm.weight"));
                var layerInput = product(gelu(times(block + "inp_gate.weight", x)), layerInput(tokens[t], embeddings[t], layer));
                x = plus(x, norm(times(block + "proj.weight", layerInput), block + "post_norm.weight"));
                next[t] = scaled(x, tensors.get(block + "layer_output_scale.weight").values()[0][0]);
            }
            hidden = next;
        }
        return norm(hidden[tokens.length - 1], "output_norm.weight");
    }

    double[] layerInput(int token, double[] embedding, int layer) {
        var from = layer * LAYER_INPUT;
        var projected = scaled(times("per_layer_model_proj.weight", embedding), 1 / Math.sqrt(HIDDEN));
        var context = norm(Arrays.copyOfRange(projected, from, from + LAYER_INPUT), "per_layer_proj_norm.weight");
        var own = Arrays.copyOfRange(row("per_layer_token_embd.weight", token), from, from + LAYER_INPUT);
        return scaled(plus(context, scaled(own, Math.sqrt(LAYER_INPUT))), Math.sqrt(0.5));
    }

    double[] rotated(double[] x, int position, boolean full) {
        var half = x.length / 2;
        var result = x.clone();
        for (var i = 0; i < half; i++) {
            // a full-attention layer rotates the first quarter of its feature pairs only
            if (full && i >= half / 4) break;
            var angle = position / Math.pow(full ? 1_000_000 : 10_000, 2.0 * i / x.length);
            result[i] = x[i] * Math.cos(angle) - x[i + half] * Math.sin(angle);
            result[i + half] = x[i + half] * Math.cos(angle) + x[i] * Math.sin(angle);
        }
        return result;
    }

    double[] norm(double[] x, String weight) {
        var rms = Math.sqrt(dot(x, x) / x.length + 1e-6);
        var result = scaled(x, 1 / rms);
        return weight == null ? result : product(result, tensors.get(weight).values()[0]);
    }

    double[] row(String name, int row) {
        return tensors.get(name).values()[row];
    }

    double[] times(String name, double[] x) {
        return Stream.of(tensors.get(name).values()).mapToDouble(row -> dot(row, x)).toArray();
    }

    static double dot(double[] a, double[] b) {
        var sum = 0.0;
        for (var i = 0; i < a.length; i++) sum += a[i] * b[i];
        return sum;
    }

    static double[] gelu(double[] x) {
        return DoubleStream.of(x).map(v -> 0.5 * v * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (v + 0.044715 * v * v * v)))).toArray();
    }

    static double[] plus(double[] a, double[] b) {
        return IntStream.range(0, a.length).mapToDouble(i -> a[i] + b[i]).toArray();
    }

    static double[] product(double[] a, double[] b) {
        return IntStream.range(0, a.length).mapToDouble(i -> a[i] * b[i]).toArray();
    }

    static double[] scaled(double[] a, double factor) {
        return DoubleStream.of(a).map(v -> v * factor).toArray();
    }
}
