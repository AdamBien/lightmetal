package lm.decision.control;

import module java.base;

import lm.inspection.control.GGUFReader;
import lm.inspection.entity.GGUFMetadata;

// The metadata and the tensors of a single-file GGUF, the tensor data mapped, not read.
record GGUFWeights(Path file, GGUFMetadata metadata, Map<String, WeightMatrix> tensors) {

    static final int DEFAULT_ALIGNMENT = 32;
    static final long WINDOW_BYTES = 1L << 30;

    record Entry(String name, long[] dimensions, int ggmlType, long offset) {
    }

    static GGUFWeights open(Path file) {
        try (var channel = FileChannel.open(file, StandardOpenOption.READ)) {
            var header = channel.map(FileChannel.MapMode.READ_ONLY, 0, Math.min(channel.size(), GGUFReader.MAX_HEADER_MAP))
                    .order(ByteOrder.LITTLE_ENDIAN);
            var metadata = GGUFReader.parse(header);
            var entries = new ArrayList<Entry>();
            for (var i = 0L; i < metadata.tensorCount(); i++) entries.add(entry(header));
            var alignment = metadata.integer("general.alignment").orElse(DEFAULT_ALIGNMENT);
            var dataStart = Math.ceilDiv(header.position(), alignment) * (long) alignment;
            var tensors = new HashMap<String, WeightMatrix>();
            for (var entry : entries) {
                // a type this decoder cannot read matters only once the tensor is asked for
                if (WeightType.of(entry.ggmlType()).isEmpty()) continue;
                tensors.put(entry.name(), map(channel, entry, dataStart));
            }
            return new GGUFWeights(file, metadata, Map.copyOf(tensors));
        } catch (IOException | RuntimeException e) {
            throw new IllegalStateException("cannot load decoder " + file + ": " + e.getMessage(), e);
        }
    }

    static Entry entry(ByteBuffer header) {
        var name = GGUFReader.readString(header);
        var dimensions = new long[header.getInt()];
        for (var i = 0; i < dimensions.length; i++) dimensions[i] = header.getLong();
        return new Entry(name, dimensions, header.getInt(), header.getLong());
    }

    // one buffer addresses at most 2 GB, so a large table is mapped in windows of whole rows
    static WeightMatrix map(FileChannel channel, Entry entry, long dataStart) throws IOException {
        var type = WeightType.of(entry.ggmlType()).orElseThrow();
        var columns = Math.toIntExact(entry.dimensions()[0]);
        var rows = Math.toIntExact(LongStream.of(entry.dimensions()).skip(1).reduce(1, Math::multiplyExact));
        var rowBytes = type.bytes(columns);
        var rowsPerWindow = (int) Math.min(rows, WINDOW_BYTES / rowBytes);
        var windows = new ArrayList<ByteBuffer>();
        for (var row = 0; row < rows; row += rowsPerWindow) {
            var position = dataStart + entry.offset() + (long) row * rowBytes;
            var size = (long) Math.min(rowsPerWindow, rows - row) * rowBytes;
            if (position + size > channel.size()) {
                throw new IllegalStateException("the file ends inside tensor " + entry.name());
            }
            windows.add(channel.map(FileChannel.MapMode.READ_ONLY, position, size));
        }
        return new WeightMatrix(entry.name(), type, rows, columns, rowsPerWindow, List.copyOf(windows));
    }

    WeightMatrix matrix(String name, int rows, int columns) {
        var matrix = tensors.get(name);
        if (matrix == null) {
            throw new IllegalStateException("cannot load decoder %s: no tensor %s of type %s"
                    .formatted(file, name, List.of(WeightType.values())));
        }
        if (matrix.rows() != rows || matrix.columns() != columns) {
            throw new IllegalStateException("cannot load decoder %s: tensor %s is %d x %d, expected %d x %d"
                    .formatted(file, name, matrix.rows(), matrix.columns(), rows, columns));
        }
        return matrix;
    }

    float[] vector(String name, int length) {
        return matrix(name, 1, length).row(0);
    }

    int number(String key) {
        return metadata.integer(key).orElseThrow(() -> new IllegalStateException(
                "cannot load decoder " + file + ": no metadata key " + key));
    }

    // a key that holds one value for all layers or one per layer
    int number(String key, int layer) {
        return metadata.get(key).orElse(null) instanceof Object[] perLayer
                ? ((Number) perLayer[layer]).intValue()
                : number(key);
    }

    float decimal(String key) {
        return metadata.get(key).filter(Number.class::isInstance).map(Number.class::cast)
                .orElseThrow(() -> new IllegalStateException("cannot load decoder " + file + ": no metadata key " + key))
                .floatValue();
    }

    Object[] array(String key) {
        if (metadata.get(key).orElse(null) instanceof Object[] values) return values;
        throw new IllegalStateException("cannot load decoder " + file + ": no metadata key " + key);
    }
}
