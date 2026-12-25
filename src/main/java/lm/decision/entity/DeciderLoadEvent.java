package lm.decision.entity;

import jdk.jfr.Category;
import jdk.jfr.Description;
import jdk.jfr.Event;
import jdk.jfr.Label;
import jdk.jfr.Name;

@Name(DeciderLoadEvent.NAME)
@Label("Decider Load")
@Category({"lightmetal", "decision"})
@Description("A decider loaded with its readout, ready for its first request")
public class DeciderLoadEvent extends Event {

    public static final String NAME = "lm.decision.DeciderLoad";

    @Label("Model")
    @Description("GGUF file name")
    public String model;

    @Label("Encoder")
    @Description("What runs the decoder: native or java")
    public String encoder;

    @Label("Context Length")
    @Description("Tokens the state plus one question may hold")
    public int contextLength;
}
