package lm.backend.control;

import lm.backend.entity.GenerationEvent;
import lm.backend.entity.GenerationEvent.Ending;

/// Fills one `GenerationEvent` while a token stream is read. The stream ends either by itself or
/// by its reader closing it, usually both; only the first end is recorded.
final class GenerationRecording {

    GenerationEvent event = new GenerationEvent();
    long started = System.nanoTime();
    long firstSampled;
    boolean ended;

    static GenerationRecording start(String model, int promptTokens) {
        var recording = new GenerationRecording();
        recording.event.model = model;
        recording.event.promptTokens = promptTokens;
        recording.event.begin();
        return recording;
    }

    void sampled() {
        if (firstSampled != 0) return;
        firstSampled = System.nanoTime();
        event.timeToFirstToken = firstSampled - started;
    }

    // the first step counts from its sampled token on: what came before is the time to first token
    void stepped(long entered, boolean generated) {
        if (generated) event.generatedTokens++;
        if (firstSampled != 0) event.modelTime += System.nanoTime() - Math.max(entered, firstSampled);
    }

    void end(Ending ending) {
        if (ended) return;
        ended = true;
        event.ending = ending.name();
        event.commit();
    }
}
