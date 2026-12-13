package lm.conversion.control;

import module java.base;

import org.json.JSONArray;
import org.json.JSONObject;

import lm.conversion.entity.Vocabulary;

// Reads a Hugging Face byte-fallback BPE tokenizer (tokenizer.json, tokenizer_config.json,
// chat template files) the way llama.cpp's converter does for its `llama` family vocabularies.
public interface VocabularyReader {

    String TOKENIZER = "tokenizer.json";
    String TOKENIZER_CONFIG = "tokenizer_config.json";
    List<String> SPECIAL_TOKEN_TYPES = List.of("bos", "eos", "unk", "sep", "pad", "cls", "mask");
    List<String> SPECIAL_TOKEN_LISTS = List.of("additional_special_tokens", "extra_special_tokens");
    Pattern BYTE_TOKEN = Pattern.compile("<0x[0-9A-Fa-f]{2}>");
    // merges are stored space-separated, so a space inside a merge part is shifted out of the way
    char ENCODED_SPACE = (char) (' ' + 256);

    static Vocabulary read(Path dir, JSONObject config) {
        var tokenizerFile = dir.resolve(TOKENIZER);
        if (!Files.isRegularFile(tokenizerFile)) {
            throw new IllegalStateException("no " + TOKENIZER + " in " + dir);
        }
        var tokenizer = CheckpointReader.json(tokenizerFile);
        var model = tokenizer.getJSONObject("model");
        requireByteFallbackBpe(tokenizer, model);
        requirePlainPostProcessing(tokenizer);
        requirePlainNormalizer(tokenizer.optJSONObject("normalizer"));
        var tokenizerConfig = optionalJson(dir.resolve(TOKENIZER_CONFIG));
        var base = model.getJSONObject("vocab");
        var added = tokenizer.optJSONArray("added_tokens", new JSONArray());
        var tokens = tokens(base, added);
        var special = specialIds(base, added, tokenizerConfig);
        var types = new int[tokens.size()];
        for (var id = 0; id < types.length; id++) {
            types[id] = type(id, tokens.get(id), id < base.length(), special);
        }
        return new Vocabulary(tokens, types, merges(model), specialTokens(added, tokenizerConfig, config),
                addsSpecialToken(tokenizerConfig), chatTemplates(dir, tokenizerConfig), base.length() + added.length());
    }

    static void requireByteFallbackBpe(JSONObject tokenizer, JSONObject model) {
        var decoder = tokenizer.optJSONObject("decoder", new JSONObject());
        var supported = "BPE".equals(model.optString("type"))
                && model.optBoolean("byte_fallback", false)
                && "Sequence".equals(decoder.optString("type"));
        if (!supported) {
            throw new IllegalStateException(TOKENIZER + " is not a byte-fallback BPE tokenizer with a sequence decoder");
        }
    }

    // a post-processor that adds special tokens would change the add-bos/eos/sep flags; not ported
    static void requirePlainPostProcessing(JSONObject tokenizer) {
        var postProcessor = tokenizer.optJSONObject("post_processor");
        if (postProcessor == null) return;
        var processors = postProcessor.optJSONArray("processors", new JSONArray().put(postProcessor));
        for (var i = 0; i < processors.length(); i++) {
            var processor = processors.getJSONObject(i);
            if (addsSpecialTokens(processor)) {
                throw new IllegalStateException("unsupported " + TOKENIZER + " post-processor: " + processor.optString("type")
                        + " adding special tokens");
            }
        }
    }

    static boolean addsSpecialTokens(JSONObject processor) {
        return switch (processor.optString("type")) {
            case "RobertaProcessing" -> true;
            case "TemplateProcessing" -> processor.optJSONArray("single", new JSONArray()).length() > 1
                    || processor.optJSONArray("pair", new JSONArray()).length() > 2;
            default -> false;
        };
    }

    static void requirePlainNormalizer(JSONObject normalizer) {
        if (normalizer == null) return;
        var type = normalizer.optString("type");
        if (Set.of("Lowercase", "StripAccents", "BertNormalizer").contains(type)) {
            throw new IllegalStateException("unsupported " + TOKENIZER + " normalizer: " + type);
        }
        var nested = normalizer.optJSONArray("normalizers", new JSONArray());
        for (var i = 0; i < nested.length(); i++) {
            requirePlainNormalizer(nested.getJSONObject(i));
        }
    }

    // the base vocabulary by id, then the added tokens beyond it by id
    static List<String> tokens(JSONObject base, JSONArray added) {
        var tokens = new String[base.length()];
        for (var token : base.keySet()) {
            var id = base.getInt(token);
            if (id < 0 || id >= tokens.length || tokens[id] != null) {
                throw new IllegalStateException(TOKENIZER + ": token ids of the vocabulary are not contiguous at " + id);
            }
            tokens[id] = token;
        }
        var all = new ArrayList<>(List.of(tokens));
        beyond(base, added).values().forEach(all::add);
        return List.copyOf(all);
    }

    static SortedMap<Integer, String> beyond(JSONObject base, JSONArray added) {
        var beyond = new TreeMap<Integer, String>();
        for (var i = 0; i < added.length(); i++) {
            var token = added.getJSONObject(i);
            if (token.getInt("id") >= base.length()) {
                beyond.put(token.getInt("id"), token.getString("content"));
            }
        }
        if (!beyond.isEmpty() && beyond.lastKey() != base.length() + beyond.size() - 1) {
            throw new IllegalStateException(TOKENIZER + ": ids of the added tokens are not contiguous");
        }
        return beyond;
    }

    // the ids a tokenizer treats as special: added tokens flagged special, and every token
    // the tokenizer config names in a *_token entry or a special-token list
    static Set<Integer> specialIds(JSONObject base, JSONArray added, Optional<JSONObject> tokenizerConfig) {
        var ids = new HashSet<Integer>();
        var addedIds = new HashMap<String, Integer>();
        for (var i = 0; i < added.length(); i++) {
            var token = added.getJSONObject(i);
            addedIds.putIfAbsent(token.getString("content"), token.getInt("id"));
            if (token.optBoolean("special", false)) ids.add(token.getInt("id"));
        }
        tokenizerConfig.map(VocabularyReader::namedSpecialTokens).orElse(List.of()).stream()
                .map(name -> addedIds.containsKey(name) ? addedIds.get(name) : base.opt(name))
                .filter(Integer.class::isInstance)
                .map(Integer.class::cast)
                .forEach(ids::add);
        return ids;
    }

    static List<String> namedSpecialTokens(JSONObject tokenizerConfig) {
        var names = new ArrayList<String>();
        for (var key : tokenizerConfig.keySet()) {
            var value = tokenizerConfig.opt(key);
            if (key.endsWith("_token")) {
                content(value).ifPresent(names::add);
            } else if (SPECIAL_TOKEN_LISTS.contains(key) && value instanceof JSONArray list) {
                list.forEach(entry -> content(entry).ifPresent(names::add));
            } else if (SPECIAL_TOKEN_LISTS.contains(key) && value instanceof JSONObject named) {
                named.keySet().forEach(name -> content(named.opt(name)).ifPresent(names::add));
            }
        }
        return names;
    }

    static Optional<String> content(Object entry) {
        return switch (entry) {
            case String text -> Optional.of(text);
            case JSONObject token when token.opt("content") instanceof String text -> Optional.of(text);
            case null, default -> Optional.empty();
        };
    }

    static int type(int id, String token, boolean inBase, Set<Integer> special) {
        if (inBase && BYTE_TOKEN.matcher(token).matches()) return Vocabulary.BYTE;
        if (special.contains(id)) return Vocabulary.CONTROL;
        return inBase ? Vocabulary.NORMAL : Vocabulary.USER_DEFINED;
    }

    static List<String> merges(JSONObject model) {
        var merges = model.optJSONArray("merges");
        if (merges == null || merges.isEmpty()) {
            throw new IllegalStateException(TOKENIZER + " has no BPE merges");
        }
        var joined = new ArrayList<String>(merges.length());
        for (var i = 0; i < merges.length(); i++) {
            joined.add(merge(merges.get(i)));
        }
        return List.copyOf(joined);
    }

    static String merge(Object merge) {
        return switch (merge) {
            case String pair -> pair;
            case JSONArray pair when pair.length() == 2 ->
                    encodeSpaces(pair.getString(0)) + ' ' + encodeSpaces(pair.getString(1));
            default -> throw new IllegalStateException(TOKENIZER + ": unknown merges format");
        };
    }

    static String encodeSpaces(String part) {
        return part.replace(' ', ENCODED_SPACE);
    }

    // per special token type the first id found: tokenizer config by name, then config.json by id
    static Map<String, Long> specialTokens(JSONArray added, Optional<JSONObject> tokenizerConfig, JSONObject config) {
        var ids = new LinkedHashMap<String, Long>();
        for (var type : SPECIAL_TOKEN_TYPES) {
            tokenizerConfig.flatMap(tokenizer -> content(tokenizer.opt(type + "_token")))
                    .flatMap(name -> addedId(added, name))
                    .ifPresent(id -> ids.putIfAbsent(type, id));
        }
        var text = config.optJSONObject("text_config", new JSONObject());
        for (var type : SPECIAL_TOKEN_TYPES) {
            var key = type + "_token_id";
            var id = config.isNull(key) ? text.opt(key) : config.opt(key);
            if (id instanceof Integer || id instanceof Long) {
                ids.putIfAbsent(type, ((Number) id).longValue());
            }
        }
        return ids;
    }

    static Optional<Long> addedId(JSONArray added, String content) {
        for (var i = 0; i < added.length(); i++) {
            var token = added.getJSONObject(i);
            if (content.equals(token.optString("content"))) return Optional.of(token.getLong("id"));
        }
        return Optional.empty();
    }

    static Map<String, Boolean> addsSpecialToken(Optional<JSONObject> tokenizerConfig) {
        var flags = new LinkedHashMap<String, Boolean>();
        for (var type : SPECIAL_TOKEN_TYPES) {
            tokenizerConfig.map(tokenizer -> tokenizer.opt("add_" + type + "_token"))
                    .filter(Boolean.class::isInstance)
                    .map(Boolean.class::cast)
                    .ifPresent(flag -> flags.put(type, flag));
        }
        return flags;
    }

    // the tokenizer config's template wins over chat_template.jinja (with its additional
    // templates) and chat_template.json; without a tokenizer config no template is read
    static Map<String, String> chatTemplates(Path dir, Optional<JSONObject> tokenizerConfig) {
        if (tokenizerConfig.isEmpty()) return Map.of();
        var config = tokenizerConfig.get();
        if (!config.has("chat_template")) return templateFiles(dir);
        return switch (config.get("chat_template")) {
            case String template -> Map.of(Vocabulary.DEFAULT_TEMPLATE, template);
            case JSONArray choices -> namedTemplates(choices);
            default -> Map.of();
        };
    }

    static Map<String, String> templateFiles(Path dir) {
        var jinja = dir.resolve("chat_template.jinja");
        var json = dir.resolve("chat_template.json");
        var templates = new LinkedHashMap<String, String>();
        if (Files.isRegularFile(jinja)) {
            templates.put(Vocabulary.DEFAULT_TEMPLATE, text(jinja));
            additionalTemplates(dir).forEach(file -> templates.put(templateName(stem(file)), text(file)));
        } else if (Files.isRegularFile(json) && CheckpointReader.json(json).opt("chat_template") instanceof String template) {
            templates.put(Vocabulary.DEFAULT_TEMPLATE, template);
        }
        return templates;
    }

    static List<Path> additionalTemplates(Path dir) {
        var additional = dir.resolve("additional_chat_templates");
        if (!Files.isDirectory(additional)) return List.of();
        try (var files = Files.list(additional)) {
            return files.filter(file -> file.toString().endsWith(".jinja")).sorted().toList();
        } catch (IOException e) {
            throw new UncheckedIOException("cannot list " + additional, e);
        }
    }

    static Map<String, String> namedTemplates(JSONArray choices) {
        var templates = new LinkedHashMap<String, String>();
        for (var i = 0; i < choices.length(); i++) {
            var choice = choices.getJSONObject(i);
            var name = templateName(choice.optString("name"));
            if (!name.isEmpty() && choice.opt("template") instanceof String template) {
                templates.put(name, template);
            }
        }
        return templates;
    }

    static String templateName(String name) {
        return name.replaceAll("[^A-Za-z0-9]", "_");
    }

    static String stem(Path file) {
        var name = file.getFileName().toString();
        return name.substring(0, name.lastIndexOf('.'));
    }

    static String text(Path file) {
        try {
            // universal newlines, as the reference converter reads templates
            return Files.readString(file).replace("\r\n", "\n").replace('\r', '\n');
        } catch (IOException e) {
            throw new UncheckedIOException("cannot read " + file, e);
        }
    }

    static Optional<JSONObject> optionalJson(Path file) {
        return Files.isRegularFile(file) ? Optional.of(CheckpointReader.json(file)) : Optional.empty();
    }
}
