import lm.decision.boundary.Decider;
import lm.decision.control.Companion;

// R1.1, R1.2 and R1.5 — the part of loading that happens before the native decoder: where
// the companion files are looked for, and what a missing file says. R1.3's fit check and the
// vocabulary check run in DecisionEngineTest and against a real model respectively.
void main() throws IOException {
    r1_1Companions();
    r1_2ReadoutMissing();
    r1_5DecoderMissing();
    IO.println("[ok] decider load");
}

void r1_1Companions() {
    var gguf = Path.of("models", "strands-decider-12B-gemma4-v2-2611-Q8_0.gguf");
    var readout = Companion.readout(gguf);
    assert readout.getFileName().toString().equals("strands-decider-12B-gemma4-v2-2611-Q8_0.readout.safetensors")
            : "R1.1 — readout companion: " + readout;
    assert readout.getParent().equals(gguf.toAbsolutePath().getParent()) : "R1.1 — beside the decoder: " + readout;
    assert Companion.config(gguf).getFileName().toString().equals("strands-decider-12B-gemma4-v2-2611-Q8_0.decision_config.json")
            : "R1.1 — config companion: " + Companion.config(gguf);
    assert !Companion.isDecider(gguf) : "R1.1 — without a readout a GGUF is a generator";
}

void r1_2ReadoutMissing() throws IOException {
    var dir = Files.createTempDirectory("decider");
    var gguf = Files.writeString(dir.resolve("m.gguf"), "not really");
    try {
        Decider.load(gguf);
        throw new AssertionError("R1.2 — loading without a readout must fail");
    } catch (IllegalStateException e) {
        assert e.getMessage().contains(dir.resolve("m.readout.safetensors").toString())
                : "R1.2 — the expected file is not named: " + e.getMessage();
    }
}

void r1_5DecoderMissing() {
    var gguf = Path.of("/no/such/dir/m.gguf");
    try {
        Decider.load(gguf);
        throw new AssertionError("R1.5 — a missing decoder must fail");
    } catch (IllegalStateException e) {
        assert e.getMessage().contains(gguf.toString()) : "R1.5 — the file is not named: " + e.getMessage();
    }
}
