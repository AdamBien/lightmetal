package lm.decision.control;

import java.nio.file.Files;
import java.nio.file.Path;

// A decider is a decoder GGUF with companion files beside it, sharing its base name:
// `<base>.readout.safetensors` (required) and `<base>.decision_config.json` (optional).
public final class Companion {

    public static final String GGUF = ".gguf";
    public static final String READOUT = ".readout.safetensors";
    public static final String CONFIG = ".decision_config.json";

    private Companion() {
    }

    public static String base(Path gguf) {
        var name = gguf.getFileName().toString();
        return name.toLowerCase().endsWith(GGUF) ? name.substring(0, name.length() - GGUF.length()) : name;
    }

    public static Path readout(Path gguf) {
        return sibling(gguf, base(gguf) + READOUT);
    }

    public static Path config(Path gguf) {
        return sibling(gguf, base(gguf) + CONFIG);
    }

    // a GGUF with a readout beside it is a decider, not a generator
    public static boolean isDecider(Path gguf) {
        return Files.isRegularFile(readout(gguf));
    }

    static Path sibling(Path gguf, String name) {
        var parent = gguf.toAbsolutePath().getParent();
        return parent == null ? Path.of(name) : parent.resolve(name);
    }
}
