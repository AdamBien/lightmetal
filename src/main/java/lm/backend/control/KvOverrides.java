package lm.backend.control;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.charset.StandardCharsets;
import java.util.Map;

// llama.cpp's `struct llama_model_kv_override` array, laid out by hand: an int tag, a
// 128-byte key, then an 8-aligned 128-byte union; the array ends with an empty key.
//
//   struct llama_model_kv_override {
//       enum llama_model_kv_override_type tag;   // 0 = int, 1 = float, 2 = bool, 3 = str
//       char key[128];
//       union { int64_t val_i64; double val_f64; bool val_bool; char val_str[128]; };
//   };
final class KvOverrides {

    static final int TAG_INT = 0;
    static final int KEY_OFFSET = 4;
    static final int KEY_SIZE = 128;
    static final int VALUE_OFFSET = 136;
    static final int ENTRY_SIZE = 264;

    private KvOverrides() {
    }

    static MemorySegment allocate(Arena arena, Map<String, Long> integerOverrides) {
        var entries = arena.allocate((long) ENTRY_SIZE * (integerOverrides.size() + 1), 8);
        var i = 0;
        for (var e : integerOverrides.entrySet()) {
            var base = (long) i++ * ENTRY_SIZE;
            var key = e.getKey().getBytes(StandardCharsets.UTF_8);
            if (key.length >= KEY_SIZE) {
                throw new IllegalArgumentException("kv override key too long: " + e.getKey());
            }
            entries.set(ValueLayout.JAVA_INT, base, TAG_INT);
            MemorySegment.copy(MemorySegment.ofArray(key), 0, entries, base + KEY_OFFSET, key.length);
            entries.set(ValueLayout.JAVA_LONG, base + VALUE_OFFSET, e.getValue());
        }
        return entries;
    }
}
