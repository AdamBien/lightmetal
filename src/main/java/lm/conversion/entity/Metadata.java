package lm.conversion.entity;

import module java.base;

// The typed key-value header of a GGUF, in writing order. Setting a key again replaces its
// value and keeps its position, so a refinement overrides a general default in place.
public final class Metadata {

    public sealed interface Value {
    }

    public record U32(long value) implements Value {
    }

    public record F32(float value) implements Value {
    }

    public record Bool(boolean value) implements Value {
    }

    public record Text(String value) implements Value {
    }

    public record Texts(List<String> values) implements Value {
    }

    public record I32s(int[] values) implements Value {
    }

    public record F32s(float[] values) implements Value {
    }

    public record Bools(boolean[] values) implements Value {
    }

    Map<String, Value> values = new LinkedHashMap<>();

    public Metadata u32(String key, long value) {
        return set(key, new U32(value));
    }

    public Metadata f32(String key, double value) {
        return set(key, new F32((float) value));
    }

    public Metadata bool(String key, boolean value) {
        return set(key, new Bool(value));
    }

    public Metadata text(String key, String value) {
        return set(key, new Text(value));
    }

    public Metadata texts(String key, List<String> values) {
        return set(key, new Texts(values));
    }

    public Metadata i32s(String key, int[] values) {
        return set(key, new I32s(values));
    }

    public Metadata f32s(String key, float[] values) {
        return set(key, new F32s(values));
    }

    public Metadata bools(String key, boolean[] values) {
        return set(key, new Bools(values));
    }

    public Map<String, Value> values() {
        return Collections.unmodifiableMap(values);
    }

    Metadata set(String key, Value value) {
        values.put(key, value);
        return this;
    }
}
