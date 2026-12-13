package lm.conversion.entity;

import module java.base;

// One tensor on its way from a checkpoint into a GGUF: read from a safetensors part or
// computed, in row-major order with the shape as the checkpoint states it.
public record Tensor(String name, TensorType type, long[] shape, Content content) {

    public sealed interface Content permits Stored, Computed {
    }

    public record Stored(Path file, long offset, TensorType type) implements Content {
    }

    public record Computed(float[] values) implements Content {
    }

    public static Tensor stored(String name, TensorType type, long[] shape, Path file, long offset) {
        return new Tensor(name, type, shape, new Stored(file, offset, type));
    }

    public static Tensor computed(String name, float[] values) {
        return new Tensor(name, TensorType.F32, new long[]{values.length}, new Computed(values));
    }

    public Tensor named(String name) {
        return new Tensor(name, type, shape, content);
    }

    public Tensor as(TensorType type) {
        return new Tensor(name, type, shape, content);
    }

    // the leading rows only — rows are contiguous, so the content stays where it is
    public Tensor firstRows(long rows) {
        if (shape.length == 0 || rows >= shape[0]) return this;
        var shortened = shape.clone();
        shortened[0] = rows;
        return new Tensor(name, type, shortened, content);
    }

    public int dimensions() {
        return shape.length;
    }

    public long elements() {
        return LongStream.of(shape).reduce(1, Math::multiplyExact);
    }

    public long bytes() {
        return Math.multiplyExact(elements(), type.width());
    }
}
