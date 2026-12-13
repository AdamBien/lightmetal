package lm.conversion.control;

import module java.base;

import lm.conversion.entity.Metadata;
import lm.conversion.entity.Tensor;
import lm.conversion.entity.TensorType;

// Writes a GGUF v3 file: header, typed key-values, tensor infos, then the tensor data, each
// tensor aligned to 32 bytes. Tensor data is streamed from the checkpoint parts, never held
// in memory as a whole.
public interface GGUFWriter {

    byte[] MAGIC = {'G', 'G', 'U', 'F'};
    int VERSION = 3;
    int ALIGNMENT = 32;
    int U32 = 4;
    int I32 = 5;
    int F32 = 6;
    int BOOL = 7;
    int STRING = 8;
    int ARRAY = 9;
    int CHUNK_ELEMENTS = 1 << 20;
    long TRANSFER_CHUNK = 64L << 20;
    String PARTIAL_SUFFIX = ".part";

    // `written` receives the tensor bytes written so far, of `Tensor::bytes` summed over all tensors
    static void write(Path gguf, Metadata metadata, List<Tensor> tensors, LongConsumer written) {
        var partial = gguf.resolveSibling(gguf.getFileName() + PARTIAL_SUFFIX);
        try {
            Files.createDirectories(gguf.toAbsolutePath().getParent());
            try (var out = FileChannel.open(partial, StandardOpenOption.CREATE, StandardOpenOption.WRITE,
                    StandardOpenOption.TRUNCATE_EXISTING);
                 var sources = new Sources()) {
                writeFully(out, ByteBuffer.wrap(header(metadata, tensors)));
                pad(out);
                var done = 0L;
                for (var tensor : tensors) {
                    writeData(out, tensor, sources, written, done);
                    pad(out);
                    done += tensor.bytes();
                    written.accept(done);
                }
            }
            // a GGUF under its final name is always complete
            Files.move(partial, gguf, StandardCopyOption.REPLACE_EXISTING);
        } catch (IOException e) {
            throw new UncheckedIOException("cannot write " + gguf, e);
        }
    }

    static byte[] header(Metadata metadata, List<Tensor> tensors) {
        var header = new Header();
        header.bytes(MAGIC);
        header.u32(VERSION);
        header.u64(tensors.size());
        header.u64(metadata.values().size());
        metadata.values().forEach(header::keyValue);
        var offset = 0L;
        for (var tensor : tensors) {
            header.tensorInfo(tensor, offset);
            offset += aligned(tensor.bytes());
        }
        return header.toByteArray();
    }

    static long aligned(long size) {
        return (size + ALIGNMENT - 1) / ALIGNMENT * ALIGNMENT;
    }

    static void pad(FileChannel out) throws IOException {
        var position = out.position();
        writeFully(out, ByteBuffer.allocate((int) (aligned(position) - position)));
    }

    static void writeData(FileChannel out, Tensor tensor, Sources sources, LongConsumer written, long done) throws IOException {
        switch (tensor.content()) {
            case Tensor.Computed computed -> writeFully(out, floats(computed.values()));
            // BF16 stays bit-identical: the reference would only quiet signalling NaNs
            case Tensor.Stored stored when stored.type() == tensor.type() ->
                    copy(sources.channel(stored.file()), stored.offset(), tensor.bytes(), out, written, done);
            case Tensor.Stored stored ->
                    convert(sources.channel(stored.file()), stored, tensor, out, written, done);
        }
    }

    static ByteBuffer floats(float[] values) {
        var buffer = ByteBuffer.allocate(values.length * Float.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        buffer.asFloatBuffer().put(values);
        return buffer;
    }

    static void copy(FileChannel source, long offset, long bytes, FileChannel out, LongConsumer written, long done) throws IOException {
        var copied = 0L;
        while (copied < bytes) {
            var transferred = source.transferTo(offset + copied, Math.min(TRANSFER_CHUNK, bytes - copied), out);
            if (transferred <= 0) throw new EOFException("unexpected end of a weight part");
            copied += transferred;
            written.accept(done + copied);
        }
    }

    static void convert(FileChannel source, Tensor.Stored stored, Tensor tensor, FileChannel out, LongConsumer written, long done) throws IOException {
        var from = stored.type();
        var to = tensor.type();
        var in = ByteBuffer.allocate(CHUNK_ELEMENTS * from.width()).order(ByteOrder.LITTLE_ENDIAN);
        var converted = ByteBuffer.allocate(CHUNK_ELEMENTS * to.width()).order(ByteOrder.LITTLE_ENDIAN);
        var elements = tensor.elements();
        for (var element = 0L; element < elements; element += CHUNK_ELEMENTS) {
            var count = (int) Math.min(CHUNK_ELEMENTS, elements - element);
            in.clear().limit(count * from.width());
            CheckpointReader.readFully(source, in, stored.offset() + element * from.width());
            in.flip();
            converted.clear();
            for (var i = 0; i < count; i++) {
                to.write(converted, from.read(in));
            }
            writeFully(out, converted.flip());
            written.accept(done + (element + count) * to.width());
        }
    }

    static void writeFully(FileChannel out, ByteBuffer buffer) throws IOException {
        while (buffer.hasRemaining()) {
            out.write(buffer);
        }
    }

    // the open weight parts of one write
    final class Sources implements AutoCloseable {

        Map<Path, FileChannel> channels = new HashMap<>();

        FileChannel channel(Path file) throws IOException {
            var channel = channels.get(file);
            if (channel == null) {
                channel = FileChannel.open(file, StandardOpenOption.READ);
                channels.put(file, channel);
            }
            return channel;
        }

        @Override
        public void close() throws IOException {
            for (var channel : channels.values()) {
                channel.close();
            }
        }
    }

    // little-endian GGUF header bytes
    final class Header extends ByteArrayOutputStream {

        void bytes(byte[] bytes) {
            writeBytes(bytes);
        }

        void u32(long value) {
            for (var shift = 0; shift < Integer.SIZE; shift += Byte.SIZE) write((int) (value >>> shift));
        }

        void u64(long value) {
            for (var shift = 0; shift < Long.SIZE; shift += Byte.SIZE) write((int) (value >>> shift));
        }

        void string(String value) {
            var utf8 = value.getBytes(StandardCharsets.UTF_8);
            u64(utf8.length);
            writeBytes(utf8);
        }

        void bool(boolean value) {
            write(value ? 1 : 0);
        }

        void array(int elementType, int length) {
            if (length == 0) throw new IllegalStateException("a GGUF array cannot be empty");
            u32(ARRAY);
            u32(elementType);
            u64(length);
        }

        void keyValue(String key, Metadata.Value value) {
            string(key);
            switch (value) {
                case Metadata.U32 number -> {
                    u32(U32);
                    u32(number.value());
                }
                case Metadata.F32 number -> {
                    u32(F32);
                    u32(Float.floatToRawIntBits(number.value()));
                }
                case Metadata.Bool flag -> {
                    u32(BOOL);
                    bool(flag.value());
                }
                case Metadata.Text text -> {
                    u32(STRING);
                    string(text.value());
                }
                case Metadata.Texts texts -> {
                    array(STRING, texts.values().size());
                    texts.values().forEach(this::string);
                }
                case Metadata.I32s numbers -> {
                    array(I32, numbers.values().length);
                    for (var number : numbers.values()) u32(number);
                }
                case Metadata.F32s numbers -> {
                    array(F32, numbers.values().length);
                    for (var number : numbers.values()) u32(Float.floatToRawIntBits(number));
                }
                case Metadata.Bools flags -> {
                    array(BOOL, flags.values().length);
                    for (var flag : flags.values()) bool(flag);
                }
            }
        }

        // ggml lists dimensions innermost first, the reverse of the checkpoint's shape
        void tensorInfo(Tensor tensor, long offset) {
            string(tensor.name());
            var shape = tensor.shape();
            u32(shape.length);
            for (var i = shape.length - 1; i >= 0; i--) u64(shape[i]);
            u32(tensor.type().ggml());
            u64(offset);
        }
    }
}
