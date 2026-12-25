package lm.decision.entity;

import jdk.jfr.Category;
import jdk.jfr.Description;
import jdk.jfr.Event;
import jdk.jfr.Label;
import jdk.jfr.Name;

@Name(DecisionEvent.NAME)
@Label("Decision")
@Category({"lightmetal", "decision"})
@Description("One answered request; its passes are recorded as Pass events on the same thread")
public class DecisionEvent extends Event {

    public static final String NAME = "lm.decision.Decision";

    @Label("Model")
    public String model;

    @Label("Encoder")
    @Description("Class that ran the decoder")
    public String encoder;

    @Label("Questions")
    public int questions;

    @Label("Input Tokens")
    @Description("The state once plus every question")
    public int inputTokens;
}
