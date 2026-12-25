package lm.backend.entity;

import jdk.jfr.Category;
import jdk.jfr.DataAmount;
import jdk.jfr.Description;
import jdk.jfr.Event;
import jdk.jfr.Label;
import jdk.jfr.Name;

@Name(QuantizationEvent.NAME)
@Label("Quantization")
@Category({"lightmetal", "backend"})
@Description("One GGUF rewritten in another quantization")
public class QuantizationEvent extends Event {

    public static final String NAME = "lm.backend.Quantization";

    @Label("Input")
    @Description("GGUF file name")
    public String input;

    @Label("Type")
    @Description("Quantization written")
    public String type;

    @Label("Input Size")
    @DataAmount
    public long inputBytes;

    @Label("Output Size")
    @DataAmount
    public long outputBytes;
}
