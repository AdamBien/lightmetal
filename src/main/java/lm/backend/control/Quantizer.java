package lm.backend.control;

import static lm.backend.ffm.llama_h.llama_h.*;

import java.lang.foreign.Arena;
import java.nio.file.Path;
import java.util.Locale;
import java.util.Map;
import java.util.OptionalInt;
import java.util.TreeSet;

import lm.backend.entity.QuantizationEvent;
import lm.backend.ffm.llama_h.llama_model_quantize_params;
import lm.logging.control.Log;

// Requantizes a GGUF through libllama's llama_model_quantize — what the llama-quantize tool
// wraps — so no external binary is involved.
public interface Quantizer {

    // llama.h's `enum llama_ftype` by the names llama-quantize accepts. The values are also
    // written into GGUFs as general.file_type, so they are stable. Types that are only usable
    // with an importance matrix (IQ1, IQ2, Q2_K_S) are left out.
    Map<String, Integer> FILE_TYPES = Map.ofEntries(
            Map.entry("F32", 0), Map.entry("F16", 1), Map.entry("BF16", 32),
            Map.entry("Q4_0", 2), Map.entry("Q4_1", 3), Map.entry("Q5_0", 8), Map.entry("Q5_1", 9),
            Map.entry("Q8_0", 7),
            Map.entry("Q2_K", 10),
            Map.entry("Q3_K_S", 11), Map.entry("Q3_K_M", 12), Map.entry("Q3_K_L", 13),
            Map.entry("Q4_K_S", 14), Map.entry("Q4_K_M", 15),
            Map.entry("Q5_K_S", 16), Map.entry("Q5_K_M", 17),
            Map.entry("Q6_K", 18),
            Map.entry("IQ3_XXS", 23), Map.entry("IQ3_XS", 22), Map.entry("IQ3_S", 26), Map.entry("IQ3_M", 27),
            Map.entry("IQ4_NL", 25), Map.entry("IQ4_XS", 30),
            Map.entry("TQ1_0", 36), Map.entry("TQ2_0", 37));

    static boolean supports(String type) {
        return fileType(type).isPresent();
    }

    static String supportedTypes() {
        return String.join(", ", new TreeSet<>(FILE_TYPES.keySet()));
    }

    // thread count and everything else stay at llama.cpp's defaults, as with a bare
    // `llama-quantize <input> <output> <type>`
    static void quantize(Path input, Path output, String type) {
        var fileType = fileType(type).orElseThrow(() -> new IllegalArgumentException(
                "unknown quantization '" + type + "', supported: " + supportedTypes()));
        var event = new QuantizationEvent();
        event.begin();
        Model.ensureBackendInit();
        try (var arena = Arena.ofConfined()) {
            var params = llama_model_quantize_default_params(arena);
            llama_model_quantize_params.ftype(params, fileType);
            var status = llama_model_quantize(
                    arena.allocateFrom(input.toAbsolutePath().toString()),
                    arena.allocateFrom(output.toAbsolutePath().toString()),
                    params);
            Log.progressDone();
            if (status != 0) {
                throw new IllegalStateException("failed to quantize " + input + " to " + type + " (status " + status + ")");
            }
        }
        event.input = input.getFileName().toString();
        event.type = type.toUpperCase(Locale.ROOT);
        event.inputBytes = input.toFile().length();
        event.outputBytes = output.toFile().length();
        event.commit();
    }

    static OptionalInt fileType(String type) {
        var value = FILE_TYPES.get(type.toUpperCase(Locale.ROOT));
        return value == null ? OptionalInt.empty() : OptionalInt.of(value);
    }
}
