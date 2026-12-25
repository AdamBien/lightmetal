package lm.backend.entity;

import jdk.jfr.Category;
import jdk.jfr.Description;
import jdk.jfr.Event;
import jdk.jfr.Label;
import jdk.jfr.Name;
import jdk.jfr.Timespan;

@Name(GenerationEvent.NAME)
@Label("Generation")
@Category({"lightmetal", "backend"})
@Description("One prompt decoded and the tokens generated from it. The duration includes what the reader of the token stream does between two tokens")
public class GenerationEvent extends Event {

    public static final String NAME = "lm.backend.Generation";

    @Label("Model")
    @Description("GGUF file name")
    public String model;

    @Label("Prompt Tokens")
    public int promptTokens;

    @Label("Generated Tokens")
    public int generatedTokens;

    @Label("Time to First Token")
    @Description("From the start of the prompt until its first token is sampled")
    @Timespan(Timespan.NANOSECONDS)
    public long timeToFirstToken;

    @Label("Model Time")
    @Description("Spent in llama.cpp after the first token; the rest of the duration belongs to the reader of the stream")
    @Timespan(Timespan.NANOSECONDS)
    public long modelTime;

    @Label("Ending")
    @Description("What ended the generation")
    public String ending;

    public enum Ending { END_OF_GENERATION, STOP_SEQUENCE, TOKEN_BUDGET, REPEATED_TOKEN, DECODE_FAILURE, CLOSED_EARLY }
}
