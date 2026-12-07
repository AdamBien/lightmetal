package lm.decision.control;

import module java.base;

import org.json.JSONObject;

// Reads a safetensors file into float tensors: an 8-byte little-endian header length, a
// JSON header mapping tensor names to dtype, shape and byte range, then the raw data.
// Only what a decider readout needs: BF16, F16 and F32, fully materialised as float[].
public final class SafeTensors {

    public record Tensor(String dtype, long[] shape, float[] data) {

        public int rows() {
            return shape.length == 0 ? 1 : (int) shape[0];
        }

        public int columns() {
            return shape.length < 2 ? data.length : (int) shape[1];
        }
    }

    private SafeTensors() {
    }

    public static Map<String, Tensor> read(Path file) {
        try (var channel = FileChannel.open(file, StandardOpenOption.READ)) {
            var buffer = channel.map(FileChannel.MapMode.READ_ONLY, 0, channel.size())
                    .order(ByteOrder.LITTLE_ENDIAN);
            var headerLength = buffer.getLong(0);
            if (headerLength <= 0 || headerLength > buffer.capacity() - 8) {
                throw new IllegalStateException("not a safetensors file: " + file);
            }
            var headerBytes = new byte[(int) headerLength];
            buffer.get(8, headerBytes);
            var header = new JSONObject(new String(headerBytes, StandardCharsets.UTF_8));
            var dataStart = 8 + (int) headerLength;
            var tensors = new LinkedHashMap<String, Tensor>();
            for (var name : header.keySet()) {
                if ("__metadata__".equals(name)) continue;
                var entry = header.getJSONObject(name);
                tensors.put(name, tensor(entry, buffer, dataStart));
            }
            return tensors;
        } catch (IOException e) {
            throw new IllegalStateException("cannot read " + file, e);
        }
    }

    static Tensor tensor(JSONObject entry, ByteBuffer buffer, int dataStart) {
        var dtype = entry.getString("dtype");
        var shapeArray = entry.getJSONArray("shape");
        var shape = new long[shapeArray.length()];
        for (var i = 0; i < shape.length; i++) shape[i] = shapeArray.getLong(i);
        var offsets = entry.getJSONArray("data_offsets");
        var begin = dataStart + offsets.getInt(0);
        var end = dataStart + offsets.getInt(1);
        var bytes = end - begin;
        var data = switch (dtype) {
            case "F32" -> floats(buffer, begin, bytes);
            case "BF16" -> bfloat16s(buffer, begin, bytes);
            case "F16" -> float16s(buffer, begin, bytes);
            default -> throw new IllegalStateException("unsupported safetensors dtype " + dtype);
        };
        return new Tensor(dtype, shape, data);
    }

    static float[] floats(ByteBuffer buffer, int begin, int bytes) {
        var out = new float[bytes / 4];
        for (var i = 0; i < out.length; i++) out[i] = buffer.getFloat(begin + i * 4);
        return out;
    }

    static float[] bfloat16s(ByteBuffer buffer, int begin, int bytes) {
        var out = new float[bytes / 2];
        for (var i = 0; i < out.length; i++) {
            out[i] = Float.intBitsToFloat((buffer.getShort(begin + i * 2) & 0xFFFF) << 16);
        }
        return out;
    }

    static float[] float16s(ByteBuffer buffer, int begin, int bytes) {
        var out = new float[bytes / 2];
        for (var i = 0; i < out.length; i++) out[i] = Float.float16ToFloat(buffer.getShort(begin + i * 2));
        return out;
    }
}
