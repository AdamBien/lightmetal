package lm.http.control;

import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;

import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpHandler;

import lm.decision.boundary.Decider;
import lm.decision.control.DecisionProtocol;
import lm.decision.entity.DecisionRequest;
import lm.logging.control.Log;

// The Strands Decider resource: a request refused for its content is a 422 with the reason
// under "detail", a failure while answering an accepted request a 500.
public final class SystemOneHandler implements HttpHandler {

    private final Decider decider;

    public SystemOneHandler(Decider decider) {
        this.decider = decider;
    }

    @Override
    public void handle(HttpExchange exchange) throws IOException {
        var startNanos = System.nanoTime();
        var method = exchange.getRequestMethod();
        var uri = exchange.getRequestURI();
        Log.http("--> " + method + " " + uri + " from " + exchange.getRemoteAddress());
        var status = 0;
        try (exchange) {
            if (!"POST".equalsIgnoreCase(method)) {
                status = 405;
                writeDetail(exchange, status, "use POST");
                return;
            }
            String body;
            try (InputStream in = exchange.getRequestBody()) {
                body = new String(in.readAllBytes(), StandardCharsets.UTF_8);
            }
            DecisionRequest request;
            try {
                request = DecisionProtocol.parse(body);
            } catch (IllegalArgumentException e) {
                status = 422;
                writeDetail(exchange, status, e.getMessage());
                return;
            }
            try {
                var decision = decider.decide(request);
                MessagesHandler.write(exchange, 200, DecisionProtocol.toJson(decision).toString());
                status = 200;
            } catch (IllegalArgumentException refused) {
                status = 422;
                writeDetail(exchange, status, refused.getMessage());
            } catch (RuntimeException e) {
                status = 500;
                Log.error("decision failed", e);
                writeDetail(exchange, status, e.getMessage());
            }
        } finally {
            var ms = (System.nanoTime() - startNanos) / 1_000_000;
            Log.http("<-- " + method + " " + uri + " " + status + " (" + ms + " ms)");
        }
    }

    static void writeDetail(HttpExchange exchange, int status, String detail) throws IOException {
        MessagesHandler.write(exchange, status, DecisionProtocol.error(detail).toString());
    }
}
