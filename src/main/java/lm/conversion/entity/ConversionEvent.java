package lm.conversion.entity;

import jdk.jfr.Category;
import jdk.jfr.DataAmount;
import jdk.jfr.Description;
import jdk.jfr.Event;
import jdk.jfr.Label;
import jdk.jfr.Name;

@Name(ConversionEvent.NAME)
@Label("Conversion")
@Category({"lightmetal", "conversion"})
@Description("One Hugging Face checkpoint written as a GGUF")
public class ConversionEvent extends Event {

    public static final String NAME = "lm.conversion.Conversion";

    @Label("Checkpoint")
    @Description("Folder name")
    public String checkpoint;

    @Label("Architecture")
    public String architecture;

    @Label("Tensors")
    public int tensors;

    @Label("Tensor Size")
    @DataAmount
    public long tensorBytes;
}
