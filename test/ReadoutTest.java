import lm.decision.control.Codes;
import lm.decision.control.DecisionConfig;
import lm.decision.control.Readout;
import lm.decision.control.SafeTensors;

// Readout math and the safetensors reader, on a crafted file shaped like the published ones:
// one BF16 tensor `weight` of [255 codes, hidden], here with hidden = 4.
void main() throws IOException {
    var file = crafted();
    var tensors = SafeTensors.read(file);
    var weight = tensors.get("weight");
    assert weight != null : "tensor names: " + tensors.keySet();
    assert weight.rows() == Codes.ALL.size() && weight.columns() == 4
            : "expected 255x4, got %dx%d".formatted(weight.rows(), weight.columns());
    assert weight.data()[5] == 1.0f : "row 1 column 1 should be 1.0, got " + weight.data()[5];

    var readout = Readout.read(file);
    assert readout.codes() == 255 : "codes " + readout.codes();
    assert readout.hiddenSize() == 4 : "hidden " + readout.hiddenSize();

    var config = DecisionConfig.defaults();
    // hidden state aligned with code B → B wins among two values
    var p = readout.probabilities(new float[]{0f, 60f, 0f, 0f}, 2, config);
    assert p.size() == 2 : "two values, got " + p.size();
    assert Math.abs(p.get(0) + p.get(1) - 1.0) < 1e-9 : "probabilities must sum to 1, got " + (p.get(0) + p.get(1));
    assert p.get(1) > 0.9 : "code B should dominate, got " + p.get(1);

    // the soft-cap bounds a logit at 30 and the temperature flattens: tanh(60/30)*30/1.5571 ≈ 18.56
    var expected = 1.0 / (1.0 + Math.exp(-Math.tanh(2.0) * 30 / 1.5571));
    assert Math.abs(p.get(1) - expected) < 1e-3 : "soft-cap and temperature: expected %.5f, got %.5f".formatted(expected, p.get(1));

    // the third code only participates when the question has three values
    var q = readout.probabilities(new float[]{0f, 0f, 60f, 0f}, 3, config);
    assert q.get(2) > 0.9 : "code C should dominate with three values, got " + q.get(2);

    // a flat hidden state is a flat distribution
    var flat = readout.probabilities(new float[4], 4, config);
    assert Math.abs(flat.get(0) - 0.25) < 1e-9 : "flat: " + flat;

    try {
        readout.probabilities(new float[4], 256, config);
        throw new AssertionError("more values than codes must be rejected");
    } catch (IllegalArgumentException expectedRejection) {
    }

    IO.println("[ok] readout");
}

// code k reads hidden dimension k mod 4, in BF16
Path crafted() throws IOException {
    var rows = Codes.ALL.size();
    var bytes = rows * 4 * 2;
    var header = "{\"__metadata__\":{\"format\":\"pt\"},\"weight\":{\"dtype\":\"BF16\",\"shape\":[%d,4],\"data_offsets\":[0,%d]}}"
            .formatted(rows, bytes);
    var headerBytes = header.getBytes(StandardCharsets.UTF_8);
    var buffer = ByteBuffer.allocate(8 + headerBytes.length + bytes).order(ByteOrder.LITTLE_ENDIAN);
    buffer.putLong(headerBytes.length).put(headerBytes);
    for (var row = 0; row < rows; row++) {
        for (var col = 0; col < 4; col++) {
            buffer.putShort(row % 4 == col ? (short) 0x3F80 : (short) 0); // BF16 1.0 / 0.0
        }
    }
    var file = Files.createTempFile("readout", ".safetensors");
    Files.write(file, buffer.array());
    file.toFile().deleteOnExit();
    return file;
}
