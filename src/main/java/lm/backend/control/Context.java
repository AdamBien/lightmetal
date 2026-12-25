package lm.backend.control;

import static lm.backend.ffm.llama_h.llama_h.*;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.List;
import java.util.stream.Stream;

import lm.backend.entity.GenerationEvent.Ending;
import lm.backend.ffm.llama_h.llama_context_params;
import lm.configuration.entity.ContextParams;
import lm.configuration.entity.GenerationConfig;
import lm.configuration.entity.Token;
import lm.logging.control.Log;
import lm.sampling.control.Sampler;
import lm.tokenization.control.Tokenizer;

public final class Context implements AutoCloseable {

    private static final int LAST_LOGITS_IDX = -1;

    private final Model model;
    private final MemorySegment ctx;
    private final Tokenizer tokenizer;
    private final int batchSize;

    Context(Model model, ContextParams cfg) {
        this.model = model;
        this.batchSize = cfg.batchSize();
        var nCtx = cfg.contextLength() > 0 ? cfg.contextLength() : llama_model_n_ctx_train(model.handle);
        try (var arena = Arena.ofConfined()) {
            var params = llama_context_default_params(arena);
            llama_context_params.n_ctx(params, nCtx);
            llama_context_params.n_batch(params, batchSize);
            llama_context_params.n_ubatch(params, batchSize);
            this.ctx = llama_new_context_with_model(model.handle, params);
        }
        if (MemorySegment.NULL.equals(ctx)) {
            throw new IllegalStateException("failed to create context");
        }
        this.tokenizer = new Tokenizer(model.vocab);
        Log.system("[ctx] n_ctx=" + llama_n_ctx(ctx) + " n_batch=" + batchSize + " n_ubatch=" + batchSize);
    }

    public int[] tokenize(String text, boolean addBos) {
        return tokenizer.tokenize(text, addBos, true);
    }

    public String detokenize(int[] tokens) {
        return tokenizer.detokenize(tokens, false);
    }

    // plain text: no BOS, and a special token spelled out in the text stays text
    public int[] tokenizePlain(String text) {
        return tokenizer.tokenize(text, false, false);
    }

    public String piece(int token) {
        return tokenizer.tokenToPiece(token, true);
    }

    public Stream<Token> generate(int[] promptTokens, GenerationConfig cfg) {
        var recording = GenerationRecording.start(model.fileName, promptTokens.length);
        try {
            decodePrompt(promptTokens);
        } catch (IllegalStateException e) {
            recording.end(Ending.DECODE_FAILURE);
            throw e;
        }
        return tokenStream(cfg, recording);
    }

    public void resetKvCache() {
        llama_memory_clear(llama_get_memory(ctx), true);
    }

    public int contextLength() {
        return llama_n_ctx(ctx);
    }

    public int batchSize() {
        return batchSize;
    }

    public int hiddenSize() {
        return llama_model_n_embd(model.handle);
    }

    // Encode tokens appended to the current sequence and return the final hidden state
    // (after the output norm, before any head) of the last token — the input a decider's
    // readout consumes. No sampler, no logits read. Bidirectional attention lets every
    // token of this call see every other; llama.cpp then requires the whole call to fit
    // one micro-batch, which is guarded here because the native side would abort instead.
    public float[] encode(int[] tokens, boolean bidirectional) {
        if (tokens.length == 0) {
            throw new IllegalArgumentException("encode: no tokens");
        }
        if (bidirectional && tokens.length > batchSize) {
            throw new IllegalStateException("encode: bidirectional attention needs all " + tokens.length
                    + " tokens in one batch, n_batch=" + batchSize);
        }
        llama_set_embeddings(ctx, true);
        llama_set_causal_attn(ctx, !bidirectional);
        try {
            decodePrompt(tokens);
            var embd = llama_get_embeddings_ith(ctx, LAST_LOGITS_IDX);
            if (MemorySegment.NULL.equals(embd)) {
                throw new IllegalStateException("encode: no hidden state for the last token");
            }
            var n = hiddenSize();
            var out = new float[n];
            MemorySegment.copy(embd.reinterpret((long) n * ValueLayout.JAVA_FLOAT.byteSize()),
                    ValueLayout.JAVA_FLOAT, 0, out, 0, n);
            return out;
        } finally {
            llama_set_causal_attn(ctx, true);
            llama_set_embeddings(ctx, false);
        }
    }

    // Drop every token from position `keep` onwards, so the next encode continues after
    // the kept prefix — how one encoded state serves several questions.
    public void truncate(int keep) {
        if (!llama_memory_seq_rm(llama_get_memory(ctx), 0, keep, -1)) {
            throw new IllegalStateException("truncate: cannot drop tokens from position " + keep);
        }
    }

    @Override
    public void close() {
        llama_free(ctx);
    }

    private void decodePrompt(int[] promptTokens) {
        try (var arena = Arena.ofConfined()) {
            var tokSeg = arena.allocate(ValueLayout.JAVA_INT, promptTokens.length);
            MemorySegment.copy(promptTokens, 0, tokSeg, ValueLayout.JAVA_INT, 0, promptTokens.length);
            for (var offset = 0; offset < promptTokens.length; offset += batchSize) {
                var chunk = Math.min(batchSize, promptTokens.length - offset);
                var slice = tokSeg.asSlice((long) offset * ValueLayout.JAVA_INT.byteSize(), chunk * ValueLayout.JAVA_INT.byteSize());
                var batch = llama_batch_get_one(arena, slice, chunk);
                if (llama_decode(ctx, batch) != 0) {
                    throw new IllegalStateException(
                            "prompt decode failed: tokens=" + promptTokens.length
                                    + " at offset=" + offset
                                    + " chunk=" + chunk
                                    + " n_batch=" + batchSize
                                    + " n_ctx=" + llama_n_ctx(ctx));
                }
            }
        }
    }

    private Stream<Token> tokenStream(GenerationConfig cfg, GenerationRecording recording) {
        var sampler = Sampler.create(cfg, model.vocab);
        var state = new GenState(cfg.maxTokens(), cfg.stopSequences());
        var guard = new RepeatGuard(cfg.repeatLimit());
        return Stream
                .generate(() -> recordedToken(sampler, state, guard, recording))
                .takeWhile(t -> t != null)
                .onClose(() -> recording.end(state.ending(Ending.CLOSED_EARLY)))
                .onClose(sampler::close);
    }

    private Token recordedToken(Sampler sampler, GenState state, RepeatGuard guard, GenerationRecording recording) {
        var entered = System.nanoTime();
        var token = nextToken(sampler, state, guard, recording);
        recording.stepped(entered, token != null);
        if (token == null) recording.end(state.ending(Ending.TOKEN_BUDGET));
        return token;
    }

    private Token nextToken(Sampler sampler, GenState state, RepeatGuard guard, GenerationRecording recording) {
        if (state.done()) return null;
        var id = sampler.sample(ctx, LAST_LOGITS_IDX);
        recording.sampled();
        if (llama_vocab_is_eog(model.vocab, id)) {
            state.stop(Ending.END_OF_GENERATION);
            return null;
        }
        if (guard.degenerate(id)) {
            Log.system("[warn] degenerate output: token " + id + " ("
                    + tokenizer.tokenToPiece(id, true) + ") repeated " + guard.run()
                    + " times — stopping after " + state.produced + " tokens");
            state.stop(Ending.REPEATED_TOKEN);
            return null;
        }
        var piece = tokenizer.tokenToPiece(id, true);
        state.advance();
        state.observe(piece);
        if (!state.done()) {
            feedBack(id, state);
        }
        return new Token(id, piece);
    }

    private void feedBack(int id, GenState state) {
        try (var arena = Arena.ofConfined()) {
            var tokSeg = arena.allocateFrom(ValueLayout.JAVA_INT, id);
            var batch = llama_batch_get_one(arena, tokSeg, 1);
            if (llama_decode(ctx, batch) != 0) state.stop(Ending.DECODE_FAILURE);
        }
    }

    private static final class GenState {
        private final int max;
        private final List<String> stops;
        private final int tailCap;
        private final StringBuilder tail;
        private int produced;
        private Ending ending;

        GenState(int max, List<String> stops) {
            this.max = max;
            this.stops = stops == null ? List.of() : stops;
            var longest = 0;
            for (var s : this.stops) longest = Math.max(longest, s.length());
            this.tailCap = longest;
            this.tail = longest == 0 ? null : new StringBuilder(longest * 2);
        }

        boolean done() {
            return ending != null || produced >= max;
        }

        void advance() {
            produced++;
        }

        void stop(Ending ending) {
            this.ending = ending;
        }

        Ending ending(Ending unstopped) {
            return ending == null ? unstopped : ending;
        }

        void observe(String piece) {
            if (tail == null || piece == null || piece.isEmpty()) return;
            tail.append(piece);
            if (tail.length() > tailCap * 2) {
                tail.delete(0, tail.length() - tailCap);
            }
            for (var s : stops) {
                if (endsWith(tail, s)) {
                    Log.debug("[stop] matched " + s + " after " + produced + " tokens");
                    stop(Ending.STOP_SEQUENCE);
                    return;
                }
            }
        }

        private static boolean endsWith(StringBuilder buf, String suffix) {
            var n = suffix.length();
            if (buf.length() < n) return false;
            var offset = buf.length() - n;
            for (var i = 0; i < n; i++) {
                if (buf.charAt(offset + i) != suffix.charAt(i)) return false;
            }
            return true;
        }
    }
}
