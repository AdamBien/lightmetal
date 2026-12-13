package lm.http.control;

import module java.base;

import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpHandler;

import lm.configuration.control.ZCfg;
import lm.logging.control.Log;

// The console's files: from the JAR, or from a configured folder so that an edit shows after
// a browser reload. Only the kinds a console is made of are served; everything else, a
// directory included, is not found.
public final class ConsoleHandler implements HttpHandler {

    public static final String CONSOLE_DIRECTORY = "console.directory";
    static final String BUNDLED = "/META-INF/resources";
    static final String ENTRY_DOCUMENT = "/index.html";
    static final Map<String, String> MEDIA_TYPES = Map.of(
            "html", "text/html; charset=utf-8",
            "js", "text/javascript; charset=utf-8",
            "css", "text/css; charset=utf-8");

    private final Optional<Path> folder;

    ConsoleHandler(Optional<Path> folder) {
        this.folder = folder;
    }

    public static ConsoleHandler configured() {
        var configured = ZCfg.string(CONSOLE_DIRECTORY, "");
        if (configured.isBlank()) return new ConsoleHandler(Optional.empty());
        var folder = Path.of(configured).toAbsolutePath().normalize();
        if (!Files.isDirectory(folder)) {
            throw new IllegalStateException("console folder not found: " + folder + " (" + CONSOLE_DIRECTORY + ")");
        }
        Log.system("[console from " + folder + "]");
        return new ConsoleHandler(Optional.of(folder));
    }

    @Override
    public void handle(HttpExchange exchange) throws IOException {
        try (exchange) {
            var requested = exchange.getRequestURI().getPath();
            var path = "/".equals(requested) ? ENTRY_DOCUMENT : requested;
            var mediaType = mediaType(path);
            var content = mediaType.isPresent() ? read(path) : Optional.<byte[]>empty();
            if (content.isEmpty()) {
                SystemOneHandler.writeDetail(exchange, 404, "not found: " + requested);
                return;
            }
            if (!"GET".equalsIgnoreCase(exchange.getRequestMethod())) {
                SystemOneHandler.writeDetail(exchange, 405, "use GET");
                return;
            }
            var headers = exchange.getResponseHeaders();
            headers.add("content-type", mediaType.orElseThrow());
            headers.add("cache-control", "no-cache");
            exchange.sendResponseHeaders(200, content.get().length);
            try (var out = exchange.getResponseBody()) {
                out.write(content.get());
            }
        }
    }

    static Optional<String> mediaType(String path) {
        var dot = path.lastIndexOf('.');
        return dot < 0 ? Optional.empty() : Optional.ofNullable(MEDIA_TYPES.get(path.substring(dot + 1)));
    }

    Optional<byte[]> read(String path) throws IOException {
        if (List.of(path.split("/")).contains("..")) return Optional.empty();
        return folder.isPresent() ? fromFolder(folder.get(), path) : bundled(path);
    }

    static Optional<byte[]> fromFolder(Path folder, String path) throws IOException {
        var file = folder.resolve(path.substring(1)).normalize();
        if (!file.startsWith(folder) || !Files.isRegularFile(file)) return Optional.empty();
        return Optional.of(Files.readAllBytes(file));
    }

    static Optional<byte[]> bundled(String path) throws IOException {
        try (var in = ConsoleHandler.class.getResourceAsStream(BUNDLED + path)) {
            return in == null ? Optional.empty() : Optional.of(in.readAllBytes());
        }
    }
}
