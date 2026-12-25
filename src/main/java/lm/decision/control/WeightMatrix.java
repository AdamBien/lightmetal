package lm.decision.control;

import module java.base;

// One weight matrix of a mapped GGUF. Rows stay encoded in the file mapping and are decoded for
// each product, so the heap holds activations, never the weights.
record WeightMatrix(String name, WeightType type, int rows, int columns, int rowsPerWindow, List<ByteBuffer> windows) {

    static final int ROWS_PER_PASS = 16;
    static final int TASKS_PER_THREAD = 4;
    static final int COLUMNS_PER_PASS = 64;

    float[] row(int row) {
        return row(row, 0, columns);
    }

    float[] row(int row, int fromColumn, int count) {
        var values = new float[count];
        decode(row, fromColumn, count, values, 0);
        return values;
    }

    void decode(int row, int fromColumn, int count, float[] target, int from) {
        var window = windows.get(row / rowsPerWindow);
        var offset = row % rowsPerWindow * type.bytes(columns) + type.bytes(fromColumn);
        type.decode(window.slice(offset, type.bytes(count)).order(ByteOrder.LITTLE_ENDIAN), target, from, count);
    }

    float[][] multiply(float[][] input, int tokens) {
        return multiply(input, tokens, 0, rows);
    }

    // the rows [fromRow, fromRow + count) times the input's tokens
    float[][] multiply(float[][] input, int tokens, int fromRow, int count) {
        var output = new float[count][tokens];
        var passes = Math.ceilDiv(count, ROWS_PER_PASS);
        var tasks = Math.min(passes, TASKS_PER_THREAD * ForkJoinPool.getCommonPoolParallelism() + 1);
        var single = tokens == 1 ? firstToken(input) : null;
        IntStream.range(0, tasks).parallel().forEach(task -> {
            var from = passes * task / tasks * ROWS_PER_PASS;
            var to = Math.min(passes * (task + 1) / tasks * ROWS_PER_PASS, count);
            if (tokens == 1) multiplyVector(single, output, fromRow, from, to);
            else multiplyRows(input, output, tokens, fromRow, from, to);
        });
        return output;
    }

    // a pass of rows is decoded once for all tokens, into a buffer the whole task reuses; the
    // columns go in passes that fit the L1 cache
    void multiplyRows(float[][] input, float[][] output, int tokens, int fromRow, int from, int to) {
        var decoded = new float[ROWS_PER_PASS * columns];
        for (var first = from; first < to; first += ROWS_PER_PASS) {
            var last = Math.min(first + ROWS_PER_PASS, to);
            for (var r = first; r < last; r++) decode(fromRow + r, 0, columns, decoded, (r - first) * columns);
            for (var column = 0; column < columns; column += COLUMNS_PER_PASS) {
                var end = Math.min(column + COLUMNS_PER_PASS, columns);
                for (var r = first; r < last; r++) {
                    Kernels.addProducts(output[r], decoded, (r - first) * columns, input, column, end, tokens);
                }
            }
        }
    }

    void multiplyVector(float[] vector, float[][] output, int fromRow, int from, int to) {
        var decoded = new float[columns];
        for (var r = from; r < to; r++) {
            decode(fromRow + r, 0, columns, decoded, 0);
            output[r][0] = Kernels.dot(decoded, vector, columns);
        }
    }

    static float[] firstToken(float[][] input) {
        var vector = new float[input.length];
        for (var f = 0; f < vector.length; f++) vector[f] = input[f][0];
        return vector;
    }
}
