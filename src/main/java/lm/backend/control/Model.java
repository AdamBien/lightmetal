package lm.backend.control;

import static lm.backend.ffm.llama_h.llama_h.*;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.nio.file.Path;
import java.util.Map;
import java.util.concurrent.atomic.AtomicBoolean;

import lm.backend.ffm.llama_h.llama_model_params;
import lm.configuration.entity.ContextParams;
import lm.logging.control.Log;

public final class Model implements AutoCloseable {

    private static final AtomicBoolean INITIALIZED = new AtomicBoolean();

    private final Arena modelArena = Arena.ofShared();
    final MemorySegment handle;
    final MemorySegment vocab;
    final String fileName;

    public Model(Path gguf) {
        this(gguf, Map.of());
    }

    // integerOverrides replace integer metadata keys of the GGUF at load time (llama.cpp's
    // kv overrides) — how a decider switches Gemma 4's sliding window off without a new file.
    public Model(Path gguf, Map<String, Long> integerOverrides) {
        ensureBackendInit();
        this.fileName = gguf.getFileName().toString();
        var pathSeg = modelArena.allocateFrom(gguf.toAbsolutePath().toString());
        var params = llama_model_default_params(modelArena);
        llama_model_params.n_gpu_layers(params, -1);
        if (!integerOverrides.isEmpty()) {
            llama_model_params.kv_overrides(params, KvOverrides.allocate(modelArena, integerOverrides));
        }
        this.handle = llama_model_load_from_file(pathSeg, params);
        if (MemorySegment.NULL.equals(handle)) {
            modelArena.close();
            throw new IllegalStateException("failed to load model: " + gguf);
        }
        this.vocab = llama_model_get_vocab(handle);
        logChatTemplate();
    }

    public Context newContext(ContextParams cfg) {
        return new Context(this, cfg);
    }

    public int vocabSize() {
        return llama_vocab_n_tokens(vocab);
    }

    public int contextLength() {
        return llama_model_n_ctx_train(handle);
    }

    @Override
    public void close() {
        llama_model_free(handle);
        modelArena.close();
    }

    private void logChatTemplate() {
        if (!Log.isDebugMode()) return;
        var tmplPtr = llama_model_chat_template(handle, MemorySegment.NULL);
        if (MemorySegment.NULL.equals(tmplPtr)) {
            Log.debug("[chat_template] (none stored in GGUF)");
            return;
        }
        var tmpl = tmplPtr.reinterpret(Long.MAX_VALUE).getString(0);
        Log.debug("[chat_template]\n" + tmpl + "\n[/chat_template]");
    }

    static void ensureBackendInit() {
        if (INITIALIZED.compareAndSet(false, true)) {
            LlamaLog.install();
            llama_backend_init();
            Runtime.getRuntime().addShutdownHook(new Thread(Model::shutdown));
        }
    }

    private static void shutdown() {
        llama_backend_free();
    }
}
