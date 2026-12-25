import module java.base;
import module jdk.jfr;

import lm.conversion.boundary.Converter;
import lm.conversion.entity.ConversionEvent;
import lm.inspection.boundary.Inspector;

// Conversion of a crafted Gemma 4 checkpoint: two layers, a ten-token byte-fallback BPE
// tokenizer, one vision tensor, an embedding table with one row more than the tokenizer states.
void main() throws IOException {
    r1ConvertCheckpoint();
    r1Refusals();
    r2Tokenizer();
    conversionIsRecorded();
    IO.println("[ok] Converter tests");
}

static final String CONFIG = """
        {"architectures": ["Gemma4ForConditionalGeneration"], "eos_token_id": [1, 9],
         "text_config": {"num_hidden_layers": 2, "hidden_size": 4, "intermediate_size": 8,
           "num_attention_heads": 2, "num_key_value_heads": 1, "num_global_key_value_heads": 2,
           "head_dim": 2, "global_head_dim": 8, "max_position_embeddings": 64, "rms_norm_eps": 1e-06,
           "final_logit_softcapping": 30.0, "sliding_window": 16, "num_kv_shared_layers": 0,
           "hidden_size_per_layer_input": 0, "layer_types": ["sliding_attention", "full_attention"],
           "rope_parameters": {"full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 1000000.0,
             "rope_type": "proportional"}, "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"}}}}
        """;

static final String TOKENIZER = """
        {"added_tokens": [
           {"id": 0, "content": "<pad>", "special": true}, {"id": 1, "content": "<eos>", "special": true},
           {"id": 2, "content": "<bos>", "special": true}, {"id": 8, "content": "<|channel>", "special": true},
           {"id": 9, "content": "<turn|>", "special": false}],
         "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "\\u2581"},
         "post_processor": {"type": "TemplateProcessing", "single": [{"Sequence": {"id": "A", "type_id": 0}}],
           "pair": [{"Sequence": {"id": "A", "type_id": 0}}, {"Sequence": {"id": "B", "type_id": 1}}]},
         "decoder": {"type": "Sequence", "decoders": []},
         "model": {"type": "BPE", "byte_fallback": true, "ignore_merges": false,
           "vocab": {"<pad>": 0, "<eos>": 1, "<bos>": 2, "<unk>": 3, "<0x41>": 4, "a": 5, "b": 6, "ab": 7,
                     "<|channel>": 8, "<turn|>": 9},
           "merges": [["a", "b"], ["a b", "c"]]}}
        """;

static final String TOKENIZER_CONFIG = """
        {"bos_token": "<bos>", "eos_token": "<eos>", "pad_token": "<pad>", "eot_token": "<turn|>",
         "chat_template": "{{ messages }}"}
        """;

/// R1: Convert a checkpoint — names, order, types, hyperparameters, partial file.
void r1ConvertCheckpoint() throws IOException {
    var checkpoint = checkpoint("gemma-4-crafted", CONFIG, tensors());
    var gguf = checkpoint.resolveSibling("crafted-bf16.gguf");
    var conversion = Converter.convert(checkpoint, gguf, (done, total) -> {});
    var metadata = Inspector.inspect(gguf);
    var header = new String(Files.readAllBytes(gguf), StandardCharsets.ISO_8859_1);

    // R1.1: generated frequencies first, then the language model in checkpoint order
    var expectedOrder = List.of("rope_freqs.weight", "token_embd.weight", "blk.0.layer_output_scale.weight",
            "blk.0.ffn_down.weight", "blk.1.attn_k_norm.weight", "blk.1.attn_q.weight", "output_norm.weight");
    var positions = expectedOrder.stream().map(header::indexOf).toList();
    assert positions.stream().allMatch(p -> p > 0) && positions.equals(positions.stream().sorted().toList())
            : "R1.1 tensor names in order, positions " + positions;
    assert conversion.tensors() == 7 && metadata.tensorCount() == 7 : "R1.1 tensor count " + conversion;
    // R1.2: the vision tensor stays out
    assert !header.contains("vision") : "R1.2 vision tensor written";
    // R1.3 and R2.5: 4 F32 frequencies, 15x4 bf16 embeddings (the stated size is
    // 10 tokens plus 5 added ones, the 16th row is cut), F32 scalar, 4x8 bf16, 2 F32 norms, 4x4 bf16,
    // 4 F32 norms
    assert conversion.bytes() == 16 + 120 + 4 + 64 + 8 + 32 + 16 : "R1.3 tensor bytes " + conversion.bytes();
    var tail = ByteBuffer.wrap(Files.readAllBytes(gguf)).order(ByteOrder.LITTLE_ENDIAN);
    var norm = tail.capacity() - 32;
    assert tail.getFloat(norm) == 1.0f && tail.getFloat(norm + 12) == 4.0f && tail.getFloat(norm + 16) == 0f
            : "R1.3 output_norm as F32 at the end of the file";
    // R1.4: hyperparameters
    record Key(String key, Object expected) {}
    var keys = List.of(
            new Key("general.architecture", "gemma4"),
            new Key("general.name", "Gemma 4 Crafted"),
            new Key("general.file_type", 32L),
            new Key("gemma4.block_count", 2L),
            new Key("gemma4.context_length", 64L),
            new Key("gemma4.attention.key_length", 8L),
            new Key("gemma4.attention.key_length_swa", 2L),
            new Key("gemma4.attention.sliding_window", 16L),
            new Key("gemma4.rope.dimension_count", 8L),
            new Key("gemma4.rope.freq_base_swa", 10000.0f),
            new Key("gemma4.final_logit_softcapping", 30.0f));
    for (var key : keys) {
        assert key.expected().equals(metadata.kvs().get(key.key()))
                : "R1.4 %s: expected %s, got %s".formatted(key.key(), key.expected(), metadata.kvs().get(key.key()));
    }
    assert Arrays.equals(new Object[]{true, false}, (Object[]) metadata.kvs().get("gemma4.attention.sliding_window_pattern"))
            : "R1.4 sliding window pattern";
    assert Arrays.equals(new Object[]{1, 2}, (Object[]) metadata.kvs().get("gemma4.attention.head_count_kv"))
            : "R1.4 key-value heads per layer";
    // R1.10: nothing partial is left behind
    assert !Files.exists(gguf.resolveSibling(gguf.getFileName() + ".part")) : "R1.10 partial file left";
}

/// R1.6 – R1.8, R2.6: refusals, one row per statement.
void r1Refusals() throws IOException {
    record Case(String req, String config, String tokenizer, Map<String, float[][]> tensors, String expectedError) {}
    var unmapped = new LinkedHashMap<>(tensors());
    unmapped.put("model.language_model.layers.0.mystery.weight", new float[][]{{1f}});
    var cases = List.of(
            new Case("R1.6", CONFIG.replace("Gemma4ForConditionalGeneration", "LlamaForCausalLM"), TOKENIZER, tensors(), "unsupported architecture LlamaForCausalLM"),
            new Case("R1.7", CONFIG, TOKENIZER, unmapped, "cannot map tensor model.layers.0.mystery.weight"),
            new Case("R1.8", CONFIG.replace("\"sliding_window\": 16", "\"sliding_window\": 16, \"n_group\": 2"), TOKENIZER, tensors(), "[n_group]"),
            new Case("R2.6", CONFIG, TOKENIZER.replace("\"byte_fallback\": true", "\"byte_fallback\": false"), tensors(), "byte-fallback BPE"));
    for (var c : cases) {
        var checkpoint = checkpoint("refused-" + c.req(), c.config(), c.tensors());
        Files.writeString(checkpoint.resolve("tokenizer.json"), c.tokenizer());
        var gguf = checkpoint.resolveSibling(c.req() + ".gguf");
        try {
            Converter.convert(checkpoint, gguf, (done, total) -> {});
            assert false : c.req() + " must be refused";
        } catch (IllegalStateException | IllegalArgumentException refusal) {
            assert refusal.getMessage().contains(c.expectedError()) : c.req() + ": " + refusal.getMessage();
        }
        assert !Files.exists(gguf) : c.req() + " left a GGUF behind";
    }
}

/// R2: Describe the tokenizer.
void r2Tokenizer() throws IOException {
    var checkpoint = checkpoint("gemma-4-vocabulary", CONFIG, tensors());
    var gguf = checkpoint.resolveSibling("vocabulary-bf16.gguf");
    Converter.convert(checkpoint, gguf, (done, total) -> {});
    var kvs = Inspector.inspect(gguf).kvs();

    // R2.1: control, control, control, normal, byte, normal x3, user-defined (visible marker), control (named)
    assert Arrays.equals(new Object[]{3, 3, 3, 1, 6, 1, 1, 1, 4, 3}, (Object[]) kvs.get("tokenizer.ggml.token_type"))
            : "R2.1 token types " + Arrays.toString((Object[]) kvs.get("tokenizer.ggml.token_type"));
    assert "<0x41>".equals(((Object[]) kvs.get("tokenizer.ggml.tokens"))[4]) : "R2.1 tokens in id order";
    // R2.2: the space inside "a b" is encoded
    assert Arrays.equals(new Object[]{"a b", "aĠb c"}, (Object[]) kvs.get("tokenizer.ggml.merges"))
            : "R2.2 merges " + Arrays.toString((Object[]) kvs.get("tokenizer.ggml.merges"));
    // R2.3: ids by name from the tokenizer config; the model config's eos list is not an id
    assert Long.valueOf(2).equals(kvs.get("tokenizer.ggml.bos_token_id")) : "R2.3 bos";
    assert Long.valueOf(1).equals(kvs.get("tokenizer.ggml.eos_token_id")) : "R2.3 eos";
    assert Long.valueOf(0).equals(kvs.get("tokenizer.ggml.padding_token_id")) : "R2.3 pad";
    assert Boolean.TRUE.equals(kvs.get("tokenizer.ggml.add_bos_token")) : "R2.3 add bos";
    assert Boolean.FALSE.equals(kvs.get("tokenizer.ggml.add_space_prefix")) : "R2.3 space prefix";
    assert "gemma4".equals(kvs.get("tokenizer.ggml.model")) : "R2.3 tokenizer model";
    // R2.4
    assert "{{ messages }}".equals(kvs.get("tokenizer.chat_template")) : "R2.4 chat template";
}

// checkpoint names in an order that differs from their sorted order, to prove sorting
static Map<String, float[][]> tensors() {
    var tensors = new LinkedHashMap<String, float[][]>();
    tensors.put("model.language_model.norm.weight", new float[][]{{1f, 2f, 3f, 4f}});
    tensors.put("model.vision_tower.patch_embedder.input_proj.weight", new float[2][2]);
    tensors.put("model.language_model.layers.1.self_attn.q_proj.weight", new float[4][4]);
    tensors.put("model.language_model.layers.1.self_attn.k_norm.weight", new float[][]{{1f, 1f}});
    tensors.put("model.language_model.layers.0.mlp.down_proj.weight", new float[4][8]);
    tensors.put("model.language_model.layers.0.layer_scalar", new float[][]{{0.5f}});
    tensors.put("model.language_model.embed_tokens.weight", new float[16][4]);
    return tensors;
}

static Path checkpoint(String name, String config, Map<String, float[][]> tensors) throws IOException {
    var dir = Files.createTempDirectory("lm-conversion").resolve(name);
    Files.createDirectories(dir);
    Files.writeString(dir.resolve("config.json"), config);
    Files.writeString(dir.resolve("tokenizer.json"), TOKENIZER);
    Files.writeString(dir.resolve("tokenizer_config.json"), TOKENIZER_CONFIG);
    Files.write(dir.resolve("model.safetensors"), safetensors(tensors));
    return dir;
}

// BF16 safetensors; a single-row matrix is stored as a vector
static byte[] safetensors(Map<String, float[][]> tensors) {
    var header = new StringBuilder("{\"__metadata__\":{\"format\":\"pt\"}");
    var data = new ByteArrayOutputStream();
    for (var tensor : tensors.entrySet()) {
        var rows = tensor.getValue();
        var begin = data.size();
        for (var row : rows) {
            for (var value : row) {
                var bits = Float.floatToRawIntBits(value) >>> 16;
                data.write(bits);
                data.write(bits >>> 8);
            }
        }
        var shape = rows.length == 1 ? "[%d]".formatted(rows[0].length) : "[%d,%d]".formatted(rows.length, rows[0].length);
        header.append(",\"%s\":{\"dtype\":\"BF16\",\"shape\":%s,\"data_offsets\":[%d,%d]}"
                .formatted(tensor.getKey(), shape, begin, data.size()));
    }
    var headerBytes = header.append('}').toString().getBytes(StandardCharsets.UTF_8);
    var file = ByteBuffer.allocate(8 + headerBytes.length + data.size()).order(ByteOrder.LITTLE_ENDIAN);
    file.putLong(headerBytes.length).put(headerBytes).put(data.toByteArray());
    return file.array();
}

void conversionIsRecorded() throws IOException {
    var checkpoint = checkpoint("gemma-4-recorded", CONFIG, tensors());
    var file = checkpoint.resolveSibling("recorded.jfr");
    try (var recording = new Recording()) {
        recording.start();
        var conversion = Converter.convert(checkpoint, checkpoint.resolveSibling("recorded.gguf"), (done, total) -> {});
        recording.stop();
        recording.dump(file);
        var events = RecordingFile.readAllEvents(file).stream()
                .filter(e -> e.getEventType().getName().equals(ConversionEvent.NAME)).toList();
        assert events.size() == 1 : "expected one conversion but recorded " + events;
        var event = events.getFirst();
        assert event.getString("checkpoint").equals(checkpoint.getFileName().toString())
                && event.getString("architecture").equals(conversion.architecture())
                && event.getInt("tensors") == conversion.tensors()
                && event.getLong("tensorBytes") == conversion.bytes() : event;
    }
}
