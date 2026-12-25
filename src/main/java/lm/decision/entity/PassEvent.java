package lm.decision.entity;

import jdk.jfr.Category;
import jdk.jfr.Description;
import jdk.jfr.Event;
import jdk.jfr.Label;
import jdk.jfr.Name;

@Name(PassEvent.NAME)
@Label("Pass")
@Category({"lightmetal", "decision"})
@Description("One run through the decoder: the state of a request, or one question behind it")
public class PassEvent extends Event {

    public static final String NAME = "lm.decision.Pass";

    @Label("Subject")
    @Description("state, or the type of the question")
    public String subject;

    @Label("Tokens")
    @Description("Tokens of this pass")
    public int tokens;

    @Label("Remembered Tokens")
    @Description("Tokens of the state this pass builds on")
    public int rememberedTokens;
}
