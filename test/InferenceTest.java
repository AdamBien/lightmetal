import module jdk.jfr;

import lm.backend.entity.GenerationEvent;
import lm.catalog.boundary.ModelCatalog;
import lm.configuration.control.ZCfg;
import lm.configuration.entity.GenerationConfig;
import lm.generation.boundary.LightMetal;
import lm.generation.entity.ModelLoadEvent;

void main() throws IOException {
    ZCfg.load("lightmetal");
    var fileName = ZCfg.string("model");
    if (fileName == null) {
        IO.println("[skip] no model configured");
        return;
    }
    var modelPath = ModelCatalog.resolve(fileName);
    if (!Files.exists(modelPath)) {
        IO.println("[skip] model not found at " + modelPath);
        return;
    }

    var cfg = new GenerationConfig(4, 0.0f, 1.0f, 1, 0.0f, 42L);
    var collected = new StringBuilder();
    var count = new int[1];
    var firstId = new int[]{Integer.MIN_VALUE};

    var recording = new Recording();
    recording.start();
    try (var lm = LightMetal.load(modelPath);
         var stream = lm.generate("Say hi.", cfg)) {
        stream.forEach(t -> {
            if (count[0] == 0) firstId[0] = t.id();
            count[0]++;
            collected.append(t.text());
        });
    }
    if (count[0] == 0)
        throw new AssertionError("expected at least one generated token, got 0");
    if (count[0] > cfg.maxTokens())
        throw new AssertionError("expected <= %d tokens, got %d".formatted(cfg.maxTokens(), count[0]));
    if (firstId[0] == Integer.MIN_VALUE)
        throw new AssertionError("expected a valid token id, got none");
    if (collected.toString().isEmpty())
        throw new AssertionError("expected non-empty detokenized output");

    recorded(recording, modelPath.getFileName().toString(), cfg.maxTokens());

    IO.println("[ok] %d tokens, firstId=%d, text=%s"
            .formatted(count[0], firstId[0], collected.toString().replace("\n", "\\n")));
}

void recorded(Recording recording, String model, int maxTokens) throws IOException {
    var file = Files.createTempFile("lightmetal", ".jfr");
    try (recording) {
        recording.stop();
        recording.dump(file);
        var load = only(file, ModelLoadEvent.NAME);
        assert load.getString("model").equals(model) && load.getInt("contextLength") > 0 : load;
        var generation = only(file, GenerationEvent.NAME);
        assert generation.getString("model").equals(model) && generation.getInt("promptTokens") > 0 : generation;
        // not compared with the stream's size: a chat template merges pieces while it looks for channel markers
        var generated = generation.getInt("generatedTokens");
        assert generated > 0 && generated <= maxTokens : generation;
        assert generation.getString("ending").equals(generated == maxTokens ? "TOKEN_BUDGET" : "END_OF_GENERATION") : generation;
        assert generation.getDuration("timeToFirstToken").plus(generation.getDuration("modelTime"))
                .compareTo(generation.getDuration()) <= 0 : generation;
    } finally {
        Files.deleteIfExists(file);
    }
}

RecordedEvent only(Path file, String name) throws IOException {
    var found = RecordingFile.readAllEvents(file).stream().filter(e -> e.getEventType().getName().equals(name)).toList();
    assert found.size() == 1 : "expected one " + name + " but recorded " + found;
    return found.getFirst();
}
