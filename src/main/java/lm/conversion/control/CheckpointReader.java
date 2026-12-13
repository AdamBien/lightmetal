package lm.conversion.control;

import module java.base;

import org.json.JSONObject;

import lm.conversion.entity.Checkpoint;
import lm.conversion.entity.Hyperparameters;
import lm.conversion.entity.Tensor;
import lm.conversion.entity.TensorType;

// Indexes a checkpoint directory without reading tensor data: config.json plus the header of
// every weight part. A safetensors part is an 8-byte little-endian header length, a JSON
// header naming each tensor's dtype, shape and byte range, then the raw data.
public interface CheckpointReader {

    String CONFIG = "config.json";
    String PART_PREFIX = "model";
    String PART_SUFFIX = ".safetensors";
    String INDEX = "model.safetensors.index.json";
    String HEADER_METADATA = "__metadata__";

    static Checkpoint read(Path dir) {
        var config = json(dir.resolve(CONFIG));
        var tensors = new LinkedHashMap<String, Tensor>();
        var parts = parts(dir);
        if (parts.isEmpty()) {
            throw new IllegalStateException("no weight parts (%s*%s) in %s".formatted(PART_PREFIX, PART_SUFFIX, dir));
        }
        for (var part : parts) {
            index(dir.resolve(part)).forEach(tensor -> tensors.put(tensor.name(), tensor));
        }
        verifyIndex(dir, tensors.keySet());
        return new Checkpoint(dir, config, Hyperparameters.of(config), List.copyOf(tensors.values()));
    }

    static JSONObject config(Path dir) {
        return json(dir.resolve(CONFIG));
    }

    // the parts the weight map names, else every model*.safetensors file — both sorted by name
    static List<String> parts(Path dir) {
        var weightMap = weightMap(dir);
        if (weightMap.isPresent()) {
            var map = weightMap.get();
            return map.keySet().stream()
                    .map(map::getString)
                    .distinct()
                    .sorted()
                    .toList();
        }
        try (var files = Files.list(dir)) {
            return files.map(Path::getFileName)
                    .map(Path::toString)
                    .filter(CheckpointReader::isPart)
                    .sorted()
                    .toList();
        } catch (IOException e) {
            throw new UncheckedIOException("cannot list " + dir, e);
        }
    }

    static boolean isPart(String fileName) {
        return fileName.startsWith(PART_PREFIX) && fileName.endsWith(PART_SUFFIX);
    }

    static Optional<JSONObject> weightMap(Path dir) {
        var index = dir.resolve(INDEX);
        if (!Files.isRegularFile(index)) return Optional.empty();
        var weightMap = json(index).optJSONObject("weight_map");
        if (weightMap == null) {
            throw new IllegalStateException(INDEX + " in " + dir + " has no weight_map");
        }
        return Optional.of(weightMap);
    }

    // a part's tensors sorted by name, the order the tensors reach the GGUF in
    static List<Tensor> index(Path part) {
        try (var channel = FileChannel.open(part, StandardOpenOption.READ)) {
            var length = ByteBuffer.allocate(Long.BYTES).order(ByteOrder.LITTLE_ENDIAN);
            readFully(channel, length, 0);
            var headerLength = length.getLong(0);
            if (headerLength <= 0 || headerLength > Math.min(channel.size() - Long.BYTES, Integer.MAX_VALUE)) {
                throw new IllegalStateException("not a safetensors file: " + part);
            }
            var headerBytes = ByteBuffer.allocate((int) headerLength);
            readFully(channel, headerBytes, Long.BYTES);
            var header = new JSONObject(new String(headerBytes.array(), StandardCharsets.UTF_8));
            var dataStart = Long.BYTES + headerLength;
            var fileSize = channel.size();
            return header.keySet().stream()
                    .filter(name -> !HEADER_METADATA.equals(name))
                    .sorted()
                    .map(name -> tensor(name, header.getJSONObject(name), part, dataStart, fileSize))
                    .toList();
        } catch (IOException e) {
            throw new UncheckedIOException("cannot read " + part, e);
        }
    }

    static Tensor tensor(String name, JSONObject entry, Path part, long dataStart, long fileSize) {
        var dimensions = entry.getJSONArray("shape");
        var shape = new long[dimensions.length()];
        for (var i = 0; i < shape.length; i++) shape[i] = dimensions.getLong(i);
        var offsets = entry.getJSONArray("data_offsets");
        var begin = dataStart + offsets.getLong(0);
        var end = dataStart + offsets.getLong(1);
        var tensor = Tensor.stored(name, TensorType.of(entry.getString("dtype")), shape, part, begin);
        if (end - begin != tensor.bytes() || end > fileSize) {
            throw new IllegalStateException("tensor %s in %s: byte range %d-%d does not fit its shape or the file"
                    .formatted(name, part.getFileName(), begin, end));
        }
        return tensor;
    }

    static void verifyIndex(Path dir, Set<String> found) {
        var weightMap = weightMap(dir);
        if (weightMap.isEmpty()) return;
        var stated = weightMap.get().keySet();
        if (stated.equals(found)) return;
        var missing = new TreeSet<>(stated);
        missing.removeAll(found);
        var extra = new TreeSet<>(found);
        extra.removeAll(stated);
        throw new IllegalStateException("weight parts in %s do not match %s — missing tensors: %s, extra tensors: %s"
                .formatted(dir, INDEX, missing, extra));
    }

    static JSONObject json(Path file) {
        try {
            return new JSONObject(Files.readString(file));
        } catch (IOException e) {
            throw new UncheckedIOException("cannot read " + file, e);
        }
    }

    static void readFully(FileChannel channel, ByteBuffer buffer, long position) throws IOException {
        while (buffer.hasRemaining()) {
            var read = channel.read(buffer, position + buffer.position());
            if (read < 0) throw new EOFException("unexpected end of file");
        }
    }
}
