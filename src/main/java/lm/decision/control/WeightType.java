package lm.decision.control;

import module java.base;

// The ggml tensor encodings the Java decoder reads, each decoding a run of values to floats.
// The loops stay this plain on purpose: HotSpot turns them into SIMD code only in this shape.
public enum WeightType {

    F32(0, 1, Float.BYTES) {
        @Override
        void decode(ByteBuffer source, float[] target, int from, int count) {
            source.asFloatBuffer().get(target, from, count);
        }
    },
    Q8_0(8, 32, Short.BYTES + 32) {
        // blocks of 32 values: a half-precision scale, then one signed byte per value
        @Override
        void decode(ByteBuffer source, float[] target, int from, int count) {
            var block = new byte[bytesPerBlock];
            for (var i = from; i < from + count; i += valuesPerBlock) {
                source.get(block);
                scaled(block, Float.float16ToFloat((short) (block[0] & 0xFF | block[1] << 8)), target, i);
            }
        }
    },
    BF16(30, 1, Short.BYTES) {
        @Override
        void decode(ByteBuffer source, float[] target, int from, int count) {
            var encoded = source.asShortBuffer();
            var run = new short[Math.min(count, VALUES_PER_RUN)];
            for (var done = 0; done < count; done += run.length) {
                var length = Math.min(run.length, count - done);
                encoded.get(run, 0, length);
                expanded(run, length, target, from + done);
            }
        }
    };

    static final int VALUES_PER_RUN = 1536;

    int ggml;
    int valuesPerBlock;
    int bytesPerBlock;

    WeightType(int ggml, int valuesPerBlock, int bytesPerBlock) {
        this.ggml = ggml;
        this.valuesPerBlock = valuesPerBlock;
        this.bytesPerBlock = bytesPerBlock;
    }

    abstract void decode(ByteBuffer source, float[] target, int from, int count);

    static Optional<WeightType> of(int ggml) {
        return Stream.of(values()).filter(type -> type.ggml == ggml).findFirst();
    }

    int bytes(int values) {
        if (values % valuesPerBlock != 0) {
            throw new IllegalArgumentException("%s holds blocks of %d values, not %d".formatted(this, valuesPerBlock, values));
        }
        return values / valuesPerBlock * bytesPerBlock;
    }

    static void scaled(byte[] block, float scale, float[] target, int to) {
        for (var i = 0; i < 32; i++) target[to + i] = scale * block[Short.BYTES + i];
    }

    static void expanded(short[] encoded, int length, float[] target, int to) {
        for (var i = 0; i < length; i++) target[to + i] = Float.intBitsToFloat(encoded[i] << 16);
    }
}
