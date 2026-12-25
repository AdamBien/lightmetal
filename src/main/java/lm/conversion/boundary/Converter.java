package lm.conversion.boundary;

import module java.base;

import lm.backend.control.Quantizer;
import lm.conversion.control.CheckpointReader;
import lm.conversion.control.GGUFWriter;
import lm.conversion.control.Gemma4;
import lm.conversion.control.VocabularyReader;
import lm.conversion.entity.Checkpoint;
import lm.conversion.entity.ConversionEvent;
import lm.conversion.entity.Metadata;
import lm.conversion.entity.Tensor;

public interface Converter {

    record Conversion(String architecture, int tensors, long bytes) {
    }

    // the checkpoint's architecture, failing when it is not one this converter knows
    static String architecture(Path checkpoint) {
        var architecture = Checkpoint.architecture(CheckpointReader.config(checkpoint));
        if (!Gemma4.converts(architecture)) {
            throw new IllegalArgumentException("unsupported architecture %s in %s — supported: %s"
                    .formatted(architecture, checkpoint, new TreeSet<>(Gemma4.ARCHITECTURES)));
        }
        return architecture;
    }

    // `written` receives the tensor bytes written so far and their total
    static Conversion convert(Path checkpointDir, Path gguf, BiConsumer<Long, Long> written) {
        var event = new ConversionEvent();
        event.begin();
        var architecture = architecture(checkpointDir);
        var checkpoint = CheckpointReader.read(checkpointDir.toAbsolutePath().normalize());
        var vocabulary = VocabularyReader.read(checkpoint.dir(), checkpoint.config());
        var tensors = Gemma4.tensors(checkpoint, vocabulary.statedSize());
        var metadata = new Metadata()
                .text("general.architecture", Gemma4.ARCHITECTURE)
                .text("general.type", "model")
                .text("general.name", checkpoint.title());
        Gemma4.describe(checkpoint, metadata);
        Gemma4.describe(vocabulary, metadata);
        var total = tensors.stream().mapToLong(Tensor::bytes).sum();
        GGUFWriter.write(gguf, metadata, tensors, done -> written.accept(done, total));
        event.checkpoint = checkpoint.dir().getFileName().toString();
        event.architecture = architecture;
        event.tensors = tensors.size();
        event.tensorBytes = total;
        event.commit();
        return new Conversion(architecture, tensors.size(), total);
    }

    static boolean quantizes(String type) {
        return Quantizer.supports(type);
    }

    static String quantizations() {
        return Quantizer.supportedTypes();
    }

    static void quantize(Path input, Path output, String type) {
        Quantizer.quantize(input, output, type);
    }
}
