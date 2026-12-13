package lm.conversion.entity;

import module java.base;

// The float encodings a checkpoint stores and a GGUF takes, with ggml's type ids.
public enum TensorType {

    F32(0, Float.BYTES),
    F16(1, Short.BYTES),
    BF16(30, Short.BYTES);

    static final int QUIET_NAN = 64 << 16;

    int ggml;
    int width;

    TensorType(int ggml, int width) {
        this.ggml = ggml;
        this.width = width;
    }

    public static TensorType of(String safetensorsType) {
        return Stream.of(values())
                .filter(type -> type.name().equals(safetensorsType))
                .findFirst()
                .orElseThrow(() -> new IllegalStateException("unsupported tensor dtype " + safetensorsType));
    }

    public int ggml() {
        return ggml;
    }

    public int width() {
        return width;
    }

    public float read(ByteBuffer buffer) {
        return switch (this) {
            case F32 -> buffer.getFloat();
            case F16 -> Float.float16ToFloat(buffer.getShort());
            case BF16 -> Float.intBitsToFloat((buffer.getShort() & 0xFFFF) << 16);
        };
    }

    public void write(ByteBuffer buffer, float value) {
        switch (this) {
            case F32 -> buffer.putFloat(value);
            case F16 -> buffer.putShort(Float.floatToFloat16(value));
            case BF16 -> buffer.putShort(bfloat16(value));
        }
    }

    // ggml_compute_fp32_to_bf16: NaNs are quieted, everything else rounds to nearest even
    static short bfloat16(float value) {
        var bits = Float.floatToRawIntBits(value);
        if ((bits & 0x7FFFFFFF) > 0x7F800000) {
            bits = (bits & 0xFFFF0000) | QUIET_NAN;
        }
        var rounded = Integer.toUnsignedLong(bits) + 0x7FFF + ((bits >>> 16) & 1);
        return (short) (rounded >>> 16);
    }
}
