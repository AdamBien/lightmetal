package lm.generation.entity;

import jdk.jfr.Category;
import jdk.jfr.Description;
import jdk.jfr.Event;
import jdk.jfr.Label;
import jdk.jfr.Name;

@Name(ModelLoadEvent.NAME)
@Label("Model Load")
@Category({"lightmetal", "generation"})
@Description("A generative model loaded, ready for its first prompt")
public class ModelLoadEvent extends Event {

    public static final String NAME = "lm.generation.ModelLoad";

    @Label("Model")
    @Description("GGUF file name")
    public String model;

    @Label("Architecture")
    public String architecture;

    @Label("Context Length")
    @Description("Tokens the session holds")
    public int contextLength;

    @Label("Batch Size")
    public int batchSize;
}
