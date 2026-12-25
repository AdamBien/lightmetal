package lm.http.control;

import module java.base;

import com.sun.net.httpserver.Filter;
import com.sun.net.httpserver.HttpExchange;

import lm.http.entity.RequestEvent;

/// Records every request a resource answers, whatever its handler does. The server hands each
/// request to its executor as one task, so the time a request waited is known only there.
public final class RequestRecorder extends Filter {

    static final ScopedValue<Long> ARRIVED = ScopedValue.newInstance();

    public static Executor noteArrival(Executor executor) {
        return task -> executor.execute(arrivedAt(System.nanoTime(), task));
    }

    static Runnable arrivedAt(long nanos, Runnable task) {
        return () -> ScopedValue.where(ARRIVED, nanos).run(task);
    }

    @Override
    public void doFilter(HttpExchange exchange, Chain chain) throws IOException {
        var event = new RequestEvent();
        event.begin();
        var started = System.nanoTime();
        try {
            chain.doFilter(exchange);
        } finally {
            event.method = exchange.getRequestMethod();
            event.resource = exchange.getHttpContext().getPath();
            event.status = Math.max(0, exchange.getResponseCode());
            event.queueTime = started - ARRIVED.orElse(started);
            event.commit();
        }
    }

    @Override
    public String description() {
        return "records requests for JDK Flight Recorder";
    }
}
