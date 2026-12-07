package lm.http.control;

import java.io.IOException;

import org.json.JSONObject;

import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpHandler;

import lm.decision.boundary.Decider;

// The decider's health resource, as Strands clients and SageMaker-style pings expect it.
public final class HealthHandler implements HttpHandler {

    private final Decider decider;

    public HealthHandler(Decider decider) {
        this.decider = decider;
    }

    @Override
    public void handle(HttpExchange exchange) throws IOException {
        try (exchange) {
            if (!"GET".equalsIgnoreCase(exchange.getRequestMethod())) {
                SystemOneHandler.writeDetail(exchange, 405, "use GET");
                return;
            }
            var body = new JSONObject()
                    .put("status", "ok")
                    .put("model", decider.name())
                    .put("interface", "strands-decider")
                    .put("backend", "lightmetal")
                    .put("max_length", decider.engine().window());
            MessagesHandler.write(exchange, 200, body.toString());
        }
    }
}
