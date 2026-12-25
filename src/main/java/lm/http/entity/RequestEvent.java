package lm.http.entity;

import jdk.jfr.Category;
import jdk.jfr.Description;
import jdk.jfr.Event;
import jdk.jfr.Label;
import jdk.jfr.Name;
import jdk.jfr.Timespan;

@Name(RequestEvent.NAME)
@Label("Request")
@Category({"lightmetal", "http"})
@Description("One answered HTTP request")
public class RequestEvent extends Event {

    public static final String NAME = "lm.http.Request";

    @Label("Method")
    public String method;

    @Label("Resource")
    @Description("The path the resource is registered under, not the path requested")
    public String resource;

    @Label("Status")
    @Description("0 when no response was sent")
    public int status;

    @Label("Queue Time")
    @Description("Spent waiting for the requests before it")
    @Timespan(Timespan.NANOSECONDS)
    public long queueTime;
}
