import module java.net.http;

import lm.catalog.boundary.ModelCatalog;
import lm.configuration.control.ZCfg;
import lm.decision.boundary.Decider;
import lm.decision.control.Codes;
import lm.decision.control.Companion;
import lm.decision.control.DecisionConfig;
import lm.decision.control.DecisionEngine;
import lm.decision.control.Encoder;
import lm.decision.control.Readout;
import lm.generation.boundary.LightMetal;
import lm.http.boundary.HttpAPI;

// http R6 — the console files, served beside a decider over a fake decoder: from the JAR by
// default, from a configured folder on demand. R6.6 needs a generator and so a real model; it
// is skipped, and says so, where none is configured.
static final int HIDDEN = 4;
static final String CONSOLE_DIRECTORY = "console.directory";

final HttpClient client = HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(2)).build();

void main() throws Exception {
    System.clearProperty(CONSOLE_DIRECTORY);
    ZCfg.load("lightmetal-tests-no-such-file");
    try (var decider = decider(); var api = HttpAPI.start(decider, 0)) {
        var base = "http://localhost:" + api.port();
        r6_1EntryDocument(base);
        r6_2MediaTypes(base);
        r6_3NotPartOfTheConsole(base);
        r6_5ConsoleNeedsGet(base);
    }
    r6_4_and_r6_7ConfiguredFolder();
    r6_8MissingFolder();
    r6_6GeneratorServesNoConsole();
    IO.println("[ok] http console files");
}

void r6_1EntryDocument(String base) throws Exception {
    var response = send("GET", base + "/");
    assert response.statusCode() == 200 : "R6.1 — the root address must answer, got " + response.statusCode();
    assert response.body().contains("<b-console>") : "R6.1 — the entry document of the console: " + response.body();
}

void r6_2MediaTypes(String base) throws Exception {
    record Case(String path, String mediaType) {}
    var cases = List.of(
            new Case("/", "text/html"),
            new Case("/index.html", "text/html"),
            new Case("/app.js", "text/javascript"),
            new Case("/libs/lit-html.js", "text/javascript"),
            new Case("/console/boundary/Console.js", "text/javascript"),
            new Case("/style.css", "text/css"));
    for (var c : cases) {
        var response = send("GET", base + c.path());
        var contentType = response.headers().firstValue("content-type").orElse("");
        assert response.statusCode() == 200 : "R6.2 — %s must be served, got %d".formatted(c.path(), response.statusCode());
        assert contentType.startsWith(c.mediaType()) : "R6.2 — %s is %s, not %s".formatted(c.path(), contentType, c.mediaType());
        assert !response.body().isEmpty() : "R6.2 — %s is empty".formatted(c.path());
    }
}

void r6_3NotPartOfTheConsole(String base) throws Exception {
    for (var path : List.of("/missing.js", "/console", "/console/", "/console/boundary/", "/console/package-info.md", "/favicon.ico")) {
        var status = send("GET", base + path).statusCode();
        assert status == 404 : "R6.3 — %s is not part of the console, got %d".formatted(path, status);
    }
}

void r6_5ConsoleNeedsGet(String base) throws Exception {
    for (var path : List.of("/", "/app.js")) {
        var request = HttpRequest.newBuilder(URI.create(base + path)).timeout(Duration.ofSeconds(2))
                .POST(HttpRequest.BodyPublishers.ofString("{}")).build();
        var status = client.send(request, HttpResponse.BodyHandlers.ofString()).statusCode();
        assert status == 405 : "R6.5 — POST %s must be method-not-allowed, got %d".formatted(path, status);
    }
}

// a console folder with a script beside it: the script answers only if a path may leave the folder
void r6_4_and_r6_7ConfiguredFolder() throws Exception {
    var parent = Files.createTempDirectory("console-parent");
    Files.writeString(parent.resolve("secret.js"), "secret");
    var folder = Files.createDirectory(parent.resolve("console"));
    var entry = Files.writeString(folder.resolve("index.html"), "<h1>from the folder</h1>");
    System.setProperty(CONSOLE_DIRECTORY, folder.toString());
    ZCfg.load("lightmetal-tests-no-such-file");
    try (var decider = decider(); var api = HttpAPI.start(decider, 0)) {
        var base = "http://localhost:" + api.port();
        var served = send("GET", base + "/");
        assert served.statusCode() == 200 && served.body().equals("<h1>from the folder</h1>")
                : "R6.7 — the folder, not the JAR, must be served: %d %s".formatted(served.statusCode(), served.body());
        Files.writeString(entry, "<h1>edited</h1>");
        var edited = send("GET", base + "/").body();
        assert edited.equals("<h1>edited</h1>") : "R6.7 — an edit must show without a restart: " + edited;
        var bundledOnly = send("GET", base + "/app.js").statusCode();
        assert bundledOnly == 404 : "R6.7 — a file only the JAR has must not be served, got " + bundledOnly;

        for (var path : List.of("/../secret.js", "/%2e%2e/secret.js", "/libs/../../secret.js", "/..%2fsecret.js")) {
            var response = send("GET", base + path);
            assert response.statusCode() == 404 && !response.body().equals("secret")
                    : "R6.4 — %s leaves the console folder, got %d: %s".formatted(path, response.statusCode(), response.body());
        }
    } finally {
        System.clearProperty(CONSOLE_DIRECTORY);
        ZCfg.load("lightmetal-tests-no-such-file");
    }
}

void r6_8MissingFolder() throws Exception {
    var missing = Path.of(System.getProperty("java.io.tmpdir"), "no-such-console-folder-" + System.nanoTime());
    System.setProperty(CONSOLE_DIRECTORY, missing.toString());
    ZCfg.load("lightmetal-tests-no-such-file");
    try (var decider = decider()) {
        HttpAPI.start(decider, 0).close();
        throw new AssertionError("R6.8 — a missing console folder must fail the start");
    } catch (IllegalStateException e) {
        assert e.getMessage().contains(missing.toString()) : "R6.8 — the folder is not named: " + e.getMessage();
    } finally {
        System.clearProperty(CONSOLE_DIRECTORY);
        ZCfg.load("lightmetal-tests-no-such-file");
    }
}

void r6_6GeneratorServesNoConsole() throws Exception {
    ZCfg.load("lightmetal");
    var fileName = ZCfg.string("model");
    if (fileName == null) {
        IO.println("[skip] R6.6 — no model configured");
        return;
    }
    var modelPath = ModelCatalog.resolve(fileName);
    if (!Files.exists(modelPath) || Companion.isDecider(modelPath)) {
        IO.println("[skip] R6.6 — no generator model at " + modelPath);
        return;
    }
    try (var lm = LightMetal.load(modelPath); var api = HttpAPI.start(lm, 0)) {
        var base = "http://localhost:" + api.port();
        for (var path : List.of("/", "/index.html", "/app.js")) {
            var status = send("GET", base + path).statusCode();
            assert status == 404 : "R6.6 — a generator must not serve the console at %s, got %d".formatted(path, status);
        }
    }
}

HttpResponse<String> send(String method, String url) throws Exception {
    var request = HttpRequest.newBuilder(URI.create(url)).timeout(Duration.ofSeconds(2))
            .method(method, HttpRequest.BodyPublishers.noBody()).build();
    return client.send(request, HttpResponse.BodyHandlers.ofString());
}

static Decider decider() {
    var rows = new float[Codes.ALL.size()][HIDDEN];
    for (var i = 0; i < rows.length; i++) rows[i][i % HIDDEN] = 1f;
    return new Decider(new DecisionEngine("fake-decider", new FakeEncoder(), new Readout(rows), DecisionConfig.defaults()));
}

static final class FakeEncoder implements Encoder {

    @Override
    public int[] tokenize(String text) {
        return text.chars().toArray();
    }

    @Override
    public float[] encode(int[] tokens, boolean bidirectional) {
        return new float[HIDDEN];
    }

    @Override
    public void truncate(int keep) {
    }

    @Override
    public void reset() {
    }

    @Override
    public int hiddenSize() {
        return HIDDEN;
    }

    @Override
    public int window() {
        return 1000;
    }

    @Override
    public void close() {
    }
}
