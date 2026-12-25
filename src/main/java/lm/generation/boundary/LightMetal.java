package lm.generation.boundary;

import module java.base;
import lm.backend.control.Context;
import lm.backend.control.Model;
import lm.configuration.control.ZCfg;
import lm.configuration.entity.ContextParams;
import lm.configuration.entity.GenerationConfig;
import lm.configuration.entity.Token;
import lm.generation.control.TokenAccumulator;
import lm.generation.entity.ModelLoadEvent;
import lm.generation.entity.Response;
import lm.prompting.entity.Turn;
import lm.prompting.entity.UserText;
import lm.inspection.boundary.Inspector;
import lm.inspection.entity.GGUFMetadata;
import lm.logging.control.Log;
import lm.prompting.control.ChatTemplate;
import lm.prompting.control.ModelFamily;
import lm.tools.entity.Tool;

public final class LightMetal implements AutoCloseable {

    static final String INSPECTOR_PREFIX = "[inspector]";
    static final int STRING_PREVIEW_LIMIT = 80;

    private final Model model;
    private final Context ctx;
    private final GGUFMetadata metadata;
    private final boolean addBos;

    private LightMetal(Model model, Context ctx, GGUFMetadata metadata) {
        this.model = model;
        this.ctx = ctx;
        this.metadata = metadata;
        this.addBos = metadata.addBosToken().orElse(true);
    }

    public static LightMetal load(Path gguf) {
        var event = new ModelLoadEvent();
        event.begin();
        var metadata = readMetadata(gguf);
        logMetadata(metadata);
        var model = new Model(gguf);
        var ctx = model.newContext(contextParams());
        Log.progressDone();
        event.model = gguf.getFileName().toString();
        event.architecture = metadata.architecture().orElse(null);
        event.contextLength = ctx.contextLength();
        event.batchSize = ctx.batchSize();
        event.commit();
        return new LightMetal(model, ctx, metadata);
    }

    public GGUFMetadata metadata() {
        return metadata;
    }

    public Stream<Token> generate(String userPrompt, GenerationConfig cfg) {
        return generate("", userPrompt, cfg);
    }

    public Stream<Token> generate(String systemPrompt, String userPrompt, GenerationConfig cfg) {
        var template = template();
        var rendered = template.render(systemPrompt, List.of(),
                List.of(new UserText(userPrompt)));
        return template.tagChannels(complete(rendered, cfg));
    }

    public Response chat(String userPrompt, GenerationConfig cfg) {
        return chat("", List.of(), List.of(new UserText(userPrompt)), cfg);
    }

    public Response chat(String system, List<Tool> tools, List<Turn> turns, GenerationConfig cfg) {
        var template = template();
        var prompt = template.render(system, tools, turns);
        var effective = cfg.withStopSequences(template.stopSequences());
        Log.debug("[prompt template=" + template.getClass().getSimpleName() + "]\n" + prompt + "\n[/prompt]");
        var acc = new TokenAccumulator();
        synchronized (this) {
            reset();
            try (var stream = complete(prompt, effective)) {
                stream.forEach(acc);
            }
        }
        return Response.from(template.parse(acc.text()), acc.count(), cfg.maxTokens(), estimateTokens(prompt));
    }

    static int estimateTokens(String prompt) {
        if (prompt == null || prompt.isEmpty()) return 0;
        return Math.max(1, prompt.length() / 4);
    }

    public Stream<Token> complete(String formattedPrompt, GenerationConfig cfg) {
        var promptTokens = ctx.tokenize(formattedPrompt, addBos);
        return ctx.generate(promptTokens, cfg);
    }

    public ChatTemplate template() {
        return ModelFamily.from(metadata)
                .orElseThrow(() -> new IllegalStateException(
                        "no ModelFamily entry for GGUF name=" + metadata.name().orElse("?")
                                + " — add it to lm.prompting.control.ModelFamily"))
                .template();
    }

    public void reset() {
        ctx.resetKvCache();
    }

    @Override
    public void close() {
        ctx.close();
        model.close();
    }

    private static GGUFMetadata readMetadata(Path gguf) {
        try {
            return Inspector.inspect(gguf);
        } catch (RuntimeException e) {
            Log.system("%s could not read metadata: %s — using built-in defaults"
                    .formatted(INSPECTOR_PREFIX, e.getMessage()));
            return GGUFMetadata.empty();
        }
    }

    static void logMetadata(GGUFMetadata meta) {
        Log.system("%s arch=%s, name=%s, GGUF v%d, %d kv pairs".formatted(
                INSPECTOR_PREFIX,
                meta.architecture().orElse("?"),
                meta.name().orElse("?"),
                meta.version(),
                meta.kvs().size()));
        for (var key : new TreeSet<>(meta.kvs().keySet())) {
            Log.debug("%s   %s = %s".formatted(INSPECTOR_PREFIX, key, formatValue(meta.kvs().get(key))));
        }
    }

    static String formatValue(Object value) {
        return switch (value) {
            case null -> "null";
            case String s when s.length() > STRING_PREVIEW_LIMIT -> "<string, " + s.length() + " chars>";
            case String s -> s.replace("\n", "\\n");
            case Object[] arr -> "<array of " + arr.length + " entries>";
            default -> String.valueOf(value);
        };
    }

    // context.length is NOT auto-bumped from the GGUF metadata: the GGUF reports
    // what the model SUPPORTS, not what fits the user's RAM. Auto-applying gemma-4's
    // 262144 ctx on a 31B Q8 model swaps to disk and freezes the host.
    private static ContextParams contextParams() {
        var d = ContextParams.defaults();
        return new ContextParams(
                ZCfg.integer("context.length", d.contextLength()),
                ZCfg.integer("context.batch.size", d.batchSize()));
    }
}
