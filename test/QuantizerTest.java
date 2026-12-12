import lm.backend.control.Quantizer;

// Quantization type names, resolved without touching libllama.
void main() {
    assert Quantizer.supports("Q8_0") : "the default type";
    assert Quantizer.supports("q4_k_m") : "names are case-insensitive";
    assert !Quantizer.supports("Q9_9") : "an unknown type";
    assert Quantizer.supportedTypes().contains("Q6_K") : Quantizer.supportedTypes();

    try {
        Quantizer.quantize(Path.of("in.gguf"), Path.of("out.gguf"), "Q9_9");
        assert false : "an unknown type must fail";
    } catch (IllegalArgumentException expected) {
        assert expected.getMessage().contains("Q9_9") && expected.getMessage().contains("Q8_0") : expected.getMessage();
    }
    IO.println("QuantizerTest passed");
}
