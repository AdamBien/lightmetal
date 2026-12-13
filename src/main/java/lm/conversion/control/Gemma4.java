package lm.conversion.control;

import module java.base;

import org.json.JSONObject;

import lm.conversion.entity.Checkpoint;
import lm.conversion.entity.Hyperparameters;
import lm.conversion.entity.Metadata;
import lm.conversion.entity.Tensor;
import lm.conversion.entity.TensorType;
import lm.conversion.entity.Vocabulary;

// The Gemma 4 language model as llama.cpp expects it in a GGUF: hyperparameter keys, tensor
// names and types, the generated RoPE frequencies. Follows llama.cpp's Gemma4Model converter
// (build 10310) statement by statement, so the general text-model defaults come first and the
// Gemma 3 and Gemma 4 refinements replace them in place.
public interface Gemma4 {

    String ARCHITECTURE = "gemma4";
    Set<String> ARCHITECTURES = Set.of("Gemma4ForConditionalGeneration", "Gemma4ForCausalLM",
            "Gemma4UnifiedForConditionalGeneration");
    String UNIFIED = "Gemma4UnifiedForConditionalGeneration";
    int BF16_FILE = 32;
    int QUANTIZATION_VERSION = 2;
    String ROPE_FREQUENCIES = "rope_freqs.weight";
    float UNROTATED = 1e30f;

    // always rendered, so that a chat parser can read them
    Set<String> VISIBLE_TOKENS = Set.of("<|channel>", "<channel|>", "<|tool_call>", "<tool_call|>",
            "<|tool_response>", "<tool_response|>", "<|\"|>");

    // settings the reference converter turns into keys this port does not write
    List<String> UNSUPPORTED = List.of("quantization_config", "attn_logit_softcapping", "n_group", "topk_group",
            "score_function", "scoring_func", "score_func", "moe_router_activation", "moe_router_activation_func",
            "expert_selection_fn", "rope_scaling");

    List<String> MULTIMODAL_PREFIXES = List.of("mlp", "vit.", "vpm.", "siglip2.", "conformer.", "merger.",
            "resampler.", "sound_encoder.", "sound_projection.", "speech_embeddings.");
    List<String> MULTIMODAL_FRAGMENTS = List.of("visual.", "vision.", "audio.", "talker.", "vision_", "audio_",
            "token2wav.", "code2wav.", "projector.", "pre_mm_projector_norm", "image_newline", "view_seperator",
            "patch_embed", "patch_embedding", "patch_merger.", "patch_merge_mlp.", "model.connector.");
    List<String> SKIPPED_SUFFIXES = List.of(".attention.masked_bias", ".attention.bias", ".rotary_emb.inv_freq");
    List<String> EXPERT_SUFFIXES = List.of(".weight", ".weight_scale", ".weight_scale_2", ".input_scale");
    List<String> MAPPED_SUFFIXES = List.of(".weight", ".bias");
    List<String> QUANTIZABLE_SUFFIXES = List.of(".weight", ".lora_a", ".lora_b");

    Pattern BLOCK = Pattern.compile("model\\.layers\\.(\\d+)\\.(.+)");
    Pattern NUMBER = Pattern.compile("\\d+");

    Map<String, String> MODEL_TENSORS = Map.of(
            "model.embed_tokens", "token_embd",
            "model.embed_tokens_per_layer", "per_layer_token_embd",
            "model.norm", "output_norm",
            "model.per_layer_model_projection", "per_layer_model_proj",
            "model.per_layer_projection_norm", "per_layer_proj_norm");

    Map<String, String> BLOCK_TENSORS = Map.ofEntries(
            Map.entry("input_layernorm", "attn_norm"),
            Map.entry("layer_scalar", "layer_output_scale"),
            Map.entry("mlp.down_proj", "ffn_down"),
            Map.entry("mlp.gate_proj", "ffn_gate"),
            Map.entry("mlp.up_proj", "ffn_up"),
            Map.entry("post_attention_layernorm", "post_attention_norm"),
            Map.entry("post_feedforward_layernorm", "post_ffw_norm"),
            Map.entry("pre_feedforward_layernorm", "ffn_norm"),
            Map.entry("self_attn.k_norm", "attn_k_norm"),
            Map.entry("self_attn.k_proj", "attn_k"),
            Map.entry("self_attn.o_proj", "attn_output"),
            Map.entry("self_attn.q_norm", "attn_q_norm"),
            Map.entry("self_attn.q_proj", "attn_q"),
            Map.entry("self_attn.v_proj", "attn_v"),
            Map.entry("per_layer_input_gate", "inp_gate"),
            Map.entry("per_layer_projection", "proj"),
            Map.entry("post_per_layer_input_norm", "post_norm"),
            Map.entry("experts.down_proj", "ffn_down_exps"),
            Map.entry("experts.gate_up_proj", "ffn_gate_up_exps"),
            Map.entry("post_feedforward_layernorm_1", "post_ffw_norm_1"),
            Map.entry("post_feedforward_layernorm_2", "post_ffw_norm_2"),
            Map.entry("pre_feedforward_layernorm_2", "pre_ffw_norm_2"),
            Map.entry("router.proj", "ffn_gate_inp"));

    static boolean converts(String architecture) {
        return ARCHITECTURES.contains(architecture);
    }

    static void describe(Checkpoint checkpoint, Metadata metadata) {
        var parameters = checkpoint.hyperparameters();
        requireSupported(parameters);
        describeTextModel(parameters, metadata);
        describeGemma3(parameters, metadata);
        describeGemma4(parameters, metadata);
        if (UNIFIED.equals(checkpoint.architecture())) {
            suppressedTokens(checkpoint.dir()).ifPresent(tokens -> metadata.i32s("tokenizer.ggml.suppress_tokens", tokens));
        }
        metadata.u32("general.quantization_version", QUANTIZATION_VERSION);
    }

    static void describe(Vocabulary vocabulary, Metadata metadata) {
        vocabulary.withUserDefined(VISIBLE_TOKENS).describe(ARCHITECTURE, metadata);
        metadata.bool("tokenizer.ggml.add_space_prefix", false)
                .bool("tokenizer.ggml.add_bos_token", true);
    }

    static void requireSupported(Hyperparameters parameters) {
        var unsupported = UNSUPPORTED.stream().filter(parameters::states).toList();
        if (!unsupported.isEmpty()) {
            throw new IllegalStateException("config.json states settings this converter does not support: " + unsupported);
        }
        if (Boolean.FALSE.equals(parameters.get("is_causal").orElse(null))) {
            throw new IllegalStateException("config.json states is_causal=false, which this converter does not support");
        }
        var rope = parameters.object("rope_parameters");
        if (rope.has("mrope_section") || !"proportional".equals(fullAttention(rope).optString("rope_type"))) {
            throw new IllegalStateException("config.json: only proportional RoPE on the full-attention layers is supported");
        }
    }

    static void describeTextModel(Hyperparameters parameters, Metadata metadata) {
        var rope = parameters.object("rope_parameters");
        metadata.u32(key("block_count"), blockCount(parameters));
        parameters.findNumber("max_position_embeddings", "n_ctx", "n_positions", "max_length", "max_sequence_length", "model_max_length")
                .ifPresent(length -> metadata.u32(key("context_length"), length.longValue()));
        parameters.findNumber("hidden_size", "n_embd", "dim")
                .ifPresent(length -> metadata.u32(key("embedding_length"), length.longValue()));
        parameters.findNumber("prefix_dense_intermediate_size", "dense_intermediate_size", "intermediate_size", "n_inner", "hidden_dim")
                .ifPresent(length -> metadata.u32(key("feed_forward_length"), length.longValue()));
        parameters.findNumber("num_attention_heads", "n_head", "n_heads")
                .ifPresent(count -> metadata.u32(key("attention.head_count"), count.longValue()));
        parameters.findNumber("num_key_value_heads", "n_kv_heads")
                .ifPresent(count -> metadata.u32(key("attention.head_count_kv"), count.longValue()));
        number(fullAttention(rope), "rope_theta")
                .ifPresent(theta -> metadata.f32(key("rope.freq_base"), theta.doubleValue()));
        number(rope.optJSONObject("sliding_attention", new JSONObject()), "rope_theta")
                .ifPresent(theta -> metadata.f32(key("rope.freq_base_swa"), theta.doubleValue()));
        parameters.findNumber("rms_norm_eps", "norm_eps")
                .ifPresent(epsilon -> metadata.f32(key("attention.layer_norm_rms_epsilon"), epsilon.doubleValue()));
        parameters.findNumber("layer_norm_eps", "layer_norm_epsilon", "norm_epsilon")
                .ifPresent(epsilon -> metadata.f32(key("attention.layer_norm_epsilon"), epsilon.doubleValue()));
        parameters.findNumber("num_local_experts", "num_experts", "n_routed_experts")
                .ifPresent(count -> metadata.u32(key("expert_count"), count.longValue()));
        parameters.findNumber("num_experts_per_tok", "num_experts_per_token", "top_k_experts")
                .ifPresent(count -> metadata.u32(key("expert_used_count"), count.longValue()));
        parameters.findNumber("head_dim").ifPresent(length -> metadata
                .u32(key("attention.key_length"), length.longValue())
                .u32(key("attention.value_length"), length.longValue()));
        metadata.u32("general.file_type", BF16_FILE);
    }

    static void describeGemma3(Hyperparameters parameters, Metadata metadata) {
        var headLength = parameters.number("head_dim", 256).longValue();
        var theta = number(fullAttention(parameters.object("rope_parameters")), "rope_theta").orElse(1_000_000.0);
        metadata.u32(key("context_length"), parameters.number("max_position_embeddings", 131072).longValue())
                .u32(key("attention.head_count"), parameters.number("num_attention_heads", 8).longValue())
                .f32(key("attention.layer_norm_rms_epsilon"), parameters.number("rms_norm_eps", 1e-6).doubleValue())
                .u32(key("attention.key_length"), headLength)
                .u32(key("attention.value_length"), headLength)
                .f32(key("rope.freq_base"), theta.doubleValue());
        var softcap = parameters.number("final_logit_softcapping", 0).doubleValue();
        if (softcap != 0) {
            metadata.f32(key("final_logit_softcapping"), softcap);
        }
        if (parameters.number("sliding_window_pattern", 0).longValue() != 1) {
            metadata.u32(key("attention.sliding_window"), parameters.number("sliding_window").longValue());
        }
        metadata.u32(key("attention.head_count_kv"), parameters.number("num_key_value_heads", 4).longValue());
    }

    static void describeGemma4(Hyperparameters parameters, Metadata metadata) {
        var blocks = (int) blockCount(parameters);
        var sharedKvLayers = parameters.number("num_kv_shared_layers").intValue();
        var sliding = slidingLayers(parameters);
        var fullHeadLength = parameters.number("global_head_dim").longValue();
        var slidingHeadLength = parameters.number("head_dim").longValue();
        metadata.u32(key("attention.shared_kv_layers"), sharedKvLayers)
                .u32(key("embedding_length_per_layer_input"), parameters.number("hidden_size_per_layer_input", 0).longValue())
                .bools(key("attention.sliding_window_pattern"), sliding)
                .u32(key("attention.key_length"), fullHeadLength)
                .u32(key("attention.value_length"), fullHeadLength)
                .u32(key("attention.key_length_swa"), slidingHeadLength)
                .u32(key("attention.value_length_swa"), slidingHeadLength);
        parameters.findNumber("expert_intermediate_size", "moe_intermediate_size")
                .ifPresent(length -> metadata.u32(key("expert_feed_forward_length"), length.longValue()));
        if (Boolean.TRUE.equals(parameters.get("use_double_wide_mlp").orElse(false))) {
            var width = parameters.number("intermediate_size").intValue();
            var firstShared = blocks - sharedKvLayers;
            metadata.i32s(key("feed_forward_length"),
                    IntStream.range(0, blocks).map(block -> block < firstShared ? width : width * 2).toArray());
        }
        if (parameters.states("num_global_key_value_heads") && parameters.states("num_key_value_heads")) {
            var fullHeads = parameters.number("num_global_key_value_heads").intValue();
            var slidingHeads = parameters.number("num_key_value_heads").intValue();
            metadata.i32s(key("attention.head_count_kv"),
                    IntStream.range(0, blocks).map(block -> sliding[block] ? slidingHeads : fullHeads).toArray());
        }
        var slidingRotaryFactor = number(parameters.object("rope_parameters"), "partial_rotary_factor").orElse(1.0);
        metadata.u32(key("rope.dimension_count"), fullHeadLength)
                .u32(key("rope.dimension_count_swa"), (long) (slidingHeadLength * slidingRotaryFactor.doubleValue()));
    }

    static boolean[] slidingLayers(Hyperparameters parameters) {
        var types = parameters.array("layer_types");
        var sliding = new boolean[types.length()];
        for (var i = 0; i < sliding.length; i++) {
            sliding[i] = "sliding_attention".equals(types.getString(i));
        }
        return sliding;
    }

    static Optional<int[]> suppressedTokens(Path dir) {
        var generationConfig = dir.resolve("generation_config.json");
        if (!Files.isRegularFile(generationConfig)) return Optional.empty();
        var tokens = CheckpointReader.json(generationConfig).optJSONArray("suppress_tokens");
        if (tokens == null || tokens.isEmpty()) return Optional.empty();
        return Optional.of(IntStream.range(0, tokens.length()).map(tokens::getInt).toArray());
    }

    // the generated RoPE frequencies first, then the language model's tensors in checkpoint order
    static List<Tensor> tensors(Checkpoint checkpoint, int vocabularySize) {
        var parameters = checkpoint.hyperparameters();
        var blocks = blockCount(parameters);
        var named = new LinkedHashMap<String, Tensor>();
        for (var tensor : checkpoint.tensors()) {
            languageModelName(tensor.name())
                    .filter(Gemma4::isKept)
                    .ifPresent(name -> named.put(name, tensor));
        }
        var tensors = new ArrayList<Tensor>();
        tensors.add(ropeFrequencies(parameters));
        named.forEach((name, tensor) -> tensors.add(converted(name, tensor, blocks, vocabularySize)));
        return List.copyOf(tensors);
    }

    // Full-attention layers rotate only the leading quarter of each head ("proportional" RoPE).
    // ggml cannot leave dimensions unrotated, so their frequencies are divided by a huge factor.
    static Tensor ropeFrequencies(Hyperparameters parameters) {
        var headLength = parameters.number("global_head_dim").intValue();
        var rotaryFactor = number(fullAttention(parameters.object("rope_parameters")), "partial_rotary_factor")
                .orElseThrow(() -> new IllegalStateException("config.json states no partial_rotary_factor for full attention"));
        var rotated = (int) (headLength * rotaryFactor.doubleValue() / 2);
        var values = new float[headLength / 2];
        Arrays.fill(values, 0, rotated, 1.0f);
        Arrays.fill(values, rotated, values.length, UNROTATED);
        return Tensor.computed(ROPE_FREQUENCIES, values);
    }

    // the name the converter works with, absent for vision, audio and other non-text tensors
    static Optional<String> languageModelName(String name) {
        if (name.endsWith("per_dim_scale") || name.endsWith("layer_scalar")) {
            name += ".weight";
        }
        if (name.contains(".experts.") && EXPERT_SUFFIXES.stream().noneMatch(name::endsWith)) {
            name += ".weight";
        }
        if (isMultimodal(name)) return Optional.empty();
        return Optional.of(name.replace("language_model.", ""));
    }

    static boolean isMultimodal(String name) {
        return MULTIMODAL_PREFIXES.stream().anyMatch(name::startsWith)
                || MULTIMODAL_FRAGMENTS.stream().anyMatch(name::contains);
    }

    static boolean isKept(String name) {
        return SKIPPED_SUFFIXES.stream().noneMatch(name::endsWith);
    }

    static Tensor converted(String name, Tensor tensor, long blocks, int vocabularySize) {
        var ggufName = ggufName(name, blocks);
        var source = name.contains("embed_tokens.weight") ? tensor.firstRows(vocabularySize) : tensor;
        return source.named(ggufName).as(type(ggufName, source.dimensions()));
    }

    static String ggufName(String name, long blocks) {
        var block = block(name);
        if (block.isPresent() && name.endsWith("router.scale")) {
            return "blk.%d.ffn_gate_inp.scale".formatted(block.getAsLong());
        }
        if (block.isPresent() && name.contains(".per_expert_scale")) {
            return "blk.%d.ffn_down_exps.scale".formatted(block.getAsLong());
        }
        var suffix = MAPPED_SUFFIXES.stream().filter(name::endsWith).findFirst().orElse("");
        var stem = name.substring(0, name.length() - suffix.length());
        var inBlock = BLOCK.matcher(stem);
        if (inBlock.matches() && Long.parseLong(inBlock.group(1)) < blocks && BLOCK_TENSORS.containsKey(inBlock.group(2))) {
            return "blk.%s.%s%s".formatted(inBlock.group(1), BLOCK_TENSORS.get(inBlock.group(2)), suffix);
        }
        if (MODEL_TENSORS.containsKey(stem)) {
            return MODEL_TENSORS.get(stem) + suffix;
        }
        throw new IllegalStateException("cannot map tensor " + name + " to a Gemma 4 GGUF tensor");
    }

    // the first all-digit part of the name is its block
    static OptionalLong block(String name) {
        return Stream.of(name.split("\\."))
                .filter(part -> NUMBER.matcher(part).matches())
                .mapToLong(Long::parseLong)
                .findFirst();
    }

    // vectors, norms, the expert router and anything that is not a weight stay F32, as llama.cpp reads them
    static TensorType type(String ggufName, int dimensions) {
        var keepsPrecision = dimensions <= 1
                || ggufName.endsWith("_norm.weight")
                || ggufName.endsWith(".ffn_gate_inp.weight")
                || QUANTIZABLE_SUFFIXES.stream().noneMatch(ggufName::endsWith);
        return keepsPrecision ? TensorType.F32 : TensorType.BF16;
    }

    static long blockCount(Hyperparameters parameters) {
        return parameters.findNumber("n_layers", "num_hidden_layers", "n_layer", "num_layers")
                .orElseThrow(() -> new IllegalStateException("config.json states no layer count"))
                .longValue();
    }

    static JSONObject fullAttention(JSONObject rope) {
        return rope.optJSONObject("full_attention", rope);
    }

    static Optional<Number> number(JSONObject object, String key) {
        return object.opt(key) instanceof Number number ? Optional.of(number) : Optional.empty();
    }

    static String key(String name) {
        return ARCHITECTURE + "." + name;
    }
}
