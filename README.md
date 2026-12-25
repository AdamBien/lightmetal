# lightmetal

GPU LLM inference on Apple Silicon from a single Java 25 executable JAR with
zero dependencies. Binds a Metal-enabled `libllama.dylib` through the Foreign
Function & Memory API. Runs Mistral-, Gemma-, Nemotron- and Mellum-architecture
GGUF models — Mistral Medium 3.5, Mistral 7B Instruct v0.3, Mistral Nemo,
Devstral, Gemma 3, Gemma 4, Nemotron 3 Nano, Mellum 2 — and serves the
[Strands Decider](#strands-decider) v2 decision models built on Gemma 4.

![lightmetal](lightmetal.png)

## Prerequisites

- Java 25+ (e.g. [corretto](https://docs.aws.amazon.com/corretto/latest/corretto-25-ug/downloads-list.html))
- `brew install llama.cpp` (provides a Metal-enabled `libllama.dylib`)
- [`zb`](https://github.com/AdamBien/zb) on PATH — only to build from source;
  prebuilt JARs are published on the [releases page](https://github.com/AdamBien/lightmetal/releases/latest).

## Build and Run

The fastest path is the [`lminstall`](lminstall) script — a single-file Java 25
script (shebang-launched, no `.java` extension, see the
[AIrails.dev](https://airails.dev) `java-cli-script` skill) that drops
`zbo/lightmetal.jar` and the `lm*` scripts into the current directory:

```
curl -fLO https://github.com/AdamBien/lightmetal/releases/latest/download/lminstall
chmod +x lminstall
./lminstall
```

Or fetch only the JAR, or build from source with `zb`:

```
curl -LO https://github.com/AdamBien/lightmetal/releases/latest/download/lightmetal.jar
# …or…
zb build   # produces zbo/lightmetal.jar
```

```
java --enable-native-access=ALL-UNNAMED -jar lightmetal.jar \
     -model models/gemma-4-31B-it-UD-Q8_K_XL.gguf \
     -prompt "What is the relation between Sun Microsystems and Java"
```

Options: `-max-tokens`, `-temperature`, `-top-p`, `-top-k`, `-min-p`, `-seed`,
`-serve`, `-port`, `-help`.

The only mandatory property is `model` — the GGUF *file name* inside
`models.directory` (defaults to `models`, relative to the current working
directory). With it set in
`~/.lightmetal/app.properties`:

```properties
models.directory=models
model=Mistral-Medium-3.5-128B-UD-Q5_K_XL-00001-of-00003.gguf
```

the invocation collapses to just the prompt (CLI flags still override any
property):

```
java --enable-native-access=ALL-UNNAMED -jar zbo/lightmetal.jar \
     -prompt "What is Java?"
```

See [Configuration](#configuration) for the full property reference.

## HTTP API

`-serve` starts an Anthropic-compatible `POST /v1/messages` endpoint instead of
running a one-shot generation. The model loads once; requests are serialized
because llama.cpp contexts are not thread-safe.

```
java --enable-native-access=ALL-UNNAMED -jar zbo/lightmetal.jar \
     -model models/Mistral-Medium-3.5-128B-UD-Q5_K_XL-00001-of-00003.gguf \
     -serve -port 8080
```

```
curl -s http://localhost:8080/v1/messages \
  -H 'content-type: application/json' \
  -d '{"max_tokens":64,"system":"be terse","messages":[{"role":"user","content":"say hi"}],"temperature":0.7}'
```

Request fields honored: `system`, `messages` (`content` as string or
`[{"type":"text","text":"…"}]` blocks), `max_tokens`, `temperature`. `tools`,
`thinking`, `output_config`, and `model` are accepted and ignored — the loaded
GGUF wins. Response shape matches Anthropic's `{id, content[…], stop_reason,
usage}` so existing clients (e.g. [zsmith](https://github.com/AdamBien/zsmith))
only need a base URL switch.

### OpenAI-compatible endpoints

For tools that speak the OpenAI Chat Completions protocol (Continue, Aider,
Open WebUI, LangChain defaults, langchain4j, the DevoxxGenie IntelliJ
plugin, LM Studio, etc.), the same server also exposes
`POST /v1/chat/completions` and `GET /v1/models` (aliased as
`GET /api/v1/models` for LM Studio-style clients). The `model` field is
accepted and ignored — the loaded GGUF wins, exactly as with `/v1/messages`.

```
curl -s http://localhost:8080/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model":"lightmetal","messages":[{"role":"user","content":"say hi"}],"max_tokens":64}'
```

`stream: true` is supported as Server-Sent Events: standard
`chat.completion.chunk` deltas (role → content → optional `tool_calls`
→ `finish_reason` → optional usage when `stream_options.include_usage`
is set → `[DONE]`). Content is byte-for-byte identical to the
non-streaming response — tool-call markers are held back until the
closing tag arrives so an in-progress call never leaks into the text
stream.

`tools` are mapped onto the existing Mistral tool pipeline and surface
in the response (and streamed deltas) as standard OpenAI `tool_calls`.

The models payload includes LM Studio rich fields (`display_name`,
`max_context_length`) so LM Studio-aware clients can discover the loaded
model and its served context window — reflecting `context.length`, not
the GGUF's training maximum.

## Strands Decider

A [Strands Decider](https://github.com/strands-labs/strands-decider) is not a
chat model: it answers typed questions about a piece of text in one forward
pass and returns a probability per option, with no token generation. lightmetal
serves the v2 deciders (`StrandsAgents/strands-decider-*-gemma4-v2-*`) from the
same JAR, wire-compatible with the `strands-decider` clients.

A decider is a Gemma 4 decoder GGUF plus two companion files beside it, sharing
the GGUF's base name:

```
models/strands-decider-12B-gemma4-v2-2611-Q8_0.gguf
models/strands-decider-12B-gemma4-v2-2611-Q8_0.readout.safetensors   # required
models/strands-decider-12B-gemma4-v2-2611-Q8_0.decision_config.json  # optional
```

The readout is the checkpoint's `readout.safetensors` renamed; the config
carries the temperature and soft-cap (built-in v2 values apply when absent).
No GGUF of a v2 decider is published, so the decoder is converted from the
Hugging Face checkpoint (e.g.
[StrandsAgents/strands-decider-12B-gemma4-v2-2611](https://huggingface.co/StrandsAgents/strands-decider-12B-gemma4-v2-2611))
like any Gemma 4 model — [`lmconvert`](lmconvert) does
that inside the JVM (no Python, no llama.cpp checkout) and places the
companions:

```
./lmconvert ~/hf/strands-decider-12B-gemma4-v2-2611        # Q8_0, companions beside it
./lmserve strands-decider
```

A GGUF with a readout beside it is served as a decider, never as a chat model:
`-serve` then exposes `POST /v1/systemone` (alias `/invocations`) and
`GET /health` (alias `/ping`) instead of the chat endpoints, plus a
[console](#console) at `/`. A server is a decider or a generator.

```
curl -s http://localhost:8080/v1/systemone \
  -H 'content-type: application/json' \
  -d '{"state": "Help! My payouts have been failing for 3 days.",
       "questions": {
         "urgent": {"type": "noul",   "instructions": "Does this convey urgency?"},
         "team":   {"type": "choice", "instructions": "Which team should handle this?",
                    "criteria": {"billing": "payments, payouts", "technical": "bugs, outages"}},
         "anger":  {"type": "score",  "instructions": "How frustrated is the writer?",
                    "criteria": ["calm", "frustrated", "furious"]}}}'
```

Response shape (values illustrative):

```json
{"model": "strands-decider-12B-gemma4-v2-2611",
 "answers": {
   "urgent": {"type": "noul", "noul": 0.9966},
   "team":   {"type": "choice", "choice": "billing",
              "probabilities": {"billing": 0.9633, "technical": 0.0367}, "confidence": 0.9266},
   "anger":  {"type": "score", "score": 1.19, "legend": {"0": "calm", "1": "frustrated", "2": "furious"},
              "probabilities": {"0": 0.0016, "1": 0.8068, "2": 0.1916}, "confidence": 0.6036}},
 "usage": {"input_tokens": 238, "output_tokens": 3}, "latency_ms": 412.5}
```

`noul` is the probability of *true*. A `choice` names the most likely option, a
`score` the expected level on the ordered rubric; both carry the Strands
confidence formulas. A question may omit `type` — it is inferred from
`criteria` as the reference does. The state is encoded once per request and
shared by every question, as the v2 recipe trains; the state plus one question
must fit `decision.context.length` (default 8192), else the request is refused
naming the limit (HTTP 422, `{"detail": …}`). Invalid requests are refused as
a whole, naming every invalid question.

### Console

While a decider is served, `http://localhost:8080/` opens a browser console for
it. It opens with a one-sentence example; *Load the Java example* replaces it
with an incident report and one question of each type. Change the state, add `noul`, `choice` and `score` questions in a form, and
read every answer as a probability bar per option or level, with the input
tokens and the latency the decider reports. The console sends a request as
entered — an empty state or a choice with one option reaches the decider — so
the rejections can be tried as well; only a missing or repeated question name
is refused, because the request keys questions by name. *Copy as curl* puts the
current request on the clipboard. A generator does not serve the console.
The port follows `-port` (default `8080`).

The console is a set of static files (web components, no build step) inside the
JAR, under [`src/main/resources/META-INF/resources`](src/main/resources/META-INF/resources).
To work on it, point `console.directory` at that folder; an edit then shows
after a browser reload, without a rebuild:

```
java --enable-native-access=ALL-UNNAMED -Dconsole.directory=src/main/resources/META-INF/resources \
     -jar zbo/lightmetal.jar -model strands-decider-12B-gemma4-v2-2611-Q8_0.gguf -serve
```

Its browser tests are a Playwright suite in [`tests`](tests) that stubs the
decider and needs no model. They start [`zws`](https://github.com/AdamBien/zws)
on port 3000 (set `ZWS` to the launch command when it is not on the PATH), or
run against a served decider with `BASE_URL=http://localhost:8080`:

```
cd tests
npm install && npx playwright install
npx playwright test
```

### Without llama.cpp

An E2B decider also runs in plain Java, on the CPU, without `libllama.dylib`
and without any JVM flag:

```
java -Ddecision.encoder=java -jar zbo/lightmetal.jar \
     -model strands-decider-E2B-gemma4-v2-2611-Q8_0.gguf -serve
```

It reads the same GGUF and companions, in `BF16` or `Q8_0`. The other decider
sizes and all generators need llama.cpp, and so does `lmconvert` to quantize;
`BF16` is written without it.

[`test/DeciderConformanceTest.java`](test/DeciderConformanceTest.java) replays a
checkpoint's `golden_vectors.jsonl` against a converted decider and prints the
latency, for either encoder:

```
java -ea -Ddecision.encoder=java -cp zbo/lightmetal.jar test/DeciderConformanceTest.java \
     models/strands-decider-E2B-gemma4-v2-2611-Q8_0.gguf \
     ~/hf/strands-decider-E2B-gemma4-v2-2611/golden_vectors.jsonl
```

With `-Ddecision.encoder=native` it needs `--enable-native-access=ALL-UNNAMED`.

### In-process

A third SPI provider returns the same JSON for a local agent:

```java
import java.util.ServiceLoader;
import java.util.function.Function;

var decider = ServiceLoader.load(Function.class).stream()
        .filter(p -> p.type().getName().equals("lm.decision.boundary.LightMetalDecision"))
        .findFirst().orElseThrow().get();
var response = decider.apply("""
        {"model": "strands-decider-12B-gemma4-v2-2611-Q8_0.gguf",
         "state": "…", "questions": {"urgent": {"type": "noul", "instructions": "Urgent?"}}}""");
```

The `model` field names the GGUF inside `models.directory` and falls back to
`model=…` in `app.properties`; the protocol's placeholder
`strands-decider-latest` counts as absent. The first call loads the decider,
later calls reuse it warm, a different model swaps it.

A host can use `LightMetalDecision` and `LightMetalChat` in the same process, for
example an agent on a local chat model with the decider as a tool. Each provider
keeps its own model loaded, so both must fit in memory. Name the decider in the
request's `model` field, because `model=…` in `app.properties` applies to both
providers. With `decision.encoder=java`, an E2B decider leaves the GPU to the chat
model. Tested on the CPU; two llama.cpp models at once on Metal are not yet.

Status: the prompt rendering is verified byte for byte against the reference's
render goldens, the readout math follows the reference's bf16 recipe, and the
decoder runs through llama.cpp with the v2 attention (bidirectional, no sliding
window). The conformance run against the published golden vectors on a
converted model is still open.

## Embed via SPI

`lightmetal.jar` registers three providers via `META-INF/services`:
`lm.generation.boundary.LightMetalText` as `java.util.function.BinaryOperator<String>`
for plain text completion, `lm.generation.boundary.LightMetalChat` as
`java.util.function.UnaryOperator<String>` for chat with tool calling
(JSON-in/JSON-out, same shape as `/v1/messages`), and
`lm.decision.boundary.LightMetalDecision` as `java.util.function.Function<String, String>`
for [decisions](#strands-decider). Hosts load any of them through
`ServiceLoader` and invoke it without compiling against any lightmetal type —
only the JAR on the runtime classpath is needed.

```java
import java.util.ServiceLoader;
import java.util.function.BinaryOperator;

var generator = ServiceLoader.load(BinaryOperator.class).iterator().next();
var response  = generator.apply(
        "/path/to/model.gguf",
        "What is Java?");
System.out.println(response);
```

`apply(model, prompt)` runs a complete one-shot generation with default
sampling parameters and returns the full text. Each call loads and closes the
GGUF, so this path suits sporadic invocations — long-lived hosts should run
`-serve` and hit the HTTP API instead.

The SPI descriptors live under `META-INF/services/java.util.function.BinaryOperator`,
`.../UnaryOperator` and `.../Function`, JDK-owned namespaces — one descriptor per
provider, so a host taking the first provider of a descriptor never gets the
wrong one. Hosts running multiple unrelated providers on the same classpath
should filter by `instanceof lm.generation.boundary.LightMetalText` (or
`LightMetalChat`, or the provider type name for `LightMetalDecision`) rather
than relying on iteration order.

## Scripts

The scripts at the repository root are single-file Java 25 utilities
(shebang-launched, no `.java` extension, see the
[AIrails.dev](https://airails.dev) `java-cli-script` skill) that use
`lightmetal.jar` directly off the classpath. `lminstall` puts them next to
`./zbo/lightmetal.jar`; their shebangs use
`-cp ./zbo/lightmetal.jar:./lightmetal.jar`, so they also work when the JAR
sits side-by-side with the scripts instead of under `zbo/`. Either way, run
them from the directory that holds the JAR. With `model=…` in
`~/.lightmetal/app.properties` they share the same model resolution as the JAR.

| Script | What it does |
|---|---|
| [`lmprompt`](lmprompt) | One-shot REPL: type a prompt, stream the response, print tps. An optional fragment argument (`lmprompt gemma`) is matched against `ModelCatalog.search(…)` and picks the unique match. |
| [`lmlist`](lmlist) | Lists every GGUF in `models.directory`; the active model (`model=…`) is marked with a green `*`. |
| [`lmprobe`](lmprobe) | Inspects a GGUF's metadata — name, architecture, bos/eos token ids, a slice of the vocab, and the raw `tokenizer.chat_template`. Takes an optional file name. |
| [`lmtps`](lmtps) | Measures tokens/sec for the active model on a default prompt. `lmtps -all` benchmarks every model in the catalog; trailing args are joined into a custom prompt. |
| [`lmserve`](lmserve) | Starts the HTTP server for the active model, or for the unique model matching a fragment (`lmserve decider`). Serves decisions when the GGUF has a readout beside it. |
| [`lmconvert`](lmconvert) | Converts an already downloaded Hugging Face Gemma 4 checkpoint to GGUF in `models.directory`: lightmetal writes the bf16 GGUF itself (a port of llama.cpp's Gemma 4 converter) and quantizes it in-process through `libllama` (default `Q8_0`). No Python, no llama.cpp checkout, no `llama-quantize` binary. For a decider checkpoint it places the companions beside the GGUF. Other architectures are refused. `-dry` prints the plan. |

```
$ lmprompt
lmprompt 2026-06-07.2
Mistral-Medium-3.5-128B-UD-Q5_K_XL-00001-of-00003> What is Java?
…
[Mistral-Medium-3.5: 42.1 tps]
```

### Sample `lmtps -all` results

Prompt: `Count from 1 to 10.` Some models appear more than once because the
catalog holds multiple quantizations of the same weights. Sorted by tok/s.
All tested models were downloaded from [huggingface.co/unsloth](https://huggingface.co/unsloth),
except Mellum2, which is published by
[huggingface.co/JetBrains](https://huggingface.co/JetBrains/Mellum2-12B-A2.5B-Thinking-GGUF-Q8_0).

MacBook Pro M5 Max, 128 GB unified memory:

| Model | Tokens | Time | tok/s |
|---|---:|---:|---:|
| Mellum2-12B-A2.5B-Thinking | 15 | 0.1 s | 149.7 |
| Gemma-4-E2B-It | 33 | 0.3 s | 94.9 |
| Gemma-4-26B-A4B-It | 22 | 0.2 s | 90.0 |
| Nemotron-3-Nano-30B-A3B | 25 | 0.3 s | 88.6 |
| Mistral Small 4 119B 2603 | 30 | 0.4 s | 74.5 |
| Mistral-7B-Instruct-v0.3 | 31 | 0.5 s | 63.9 |
| Gemma-4-E4B-It | 42 | 0.7 s | 60.5 |
| Gemma-4-12B-It | 22 | 0.6 s | 36.2 |
| Devstral-Small-2-24B-Instruct-2512 | 30 | 0.9 s | 33.8 |
| Gemma-4-31B-It | 21 | 1.3 s | 15.2 |
| Devstral-2-123B-Instruct-2512 | 30 | 4.2 s | 7.0 |
| Mistral-Medium-3.5-128B | 34 | 5.4 s | 6.1 |

Mac Studio M3 Ultra, 128 GB unified memory:

| Model | Tokens | Time | tok/s |
|---|---:|---:|---:|
| Gemma-4-E2B-It | 33 | 0.4 s | 86.0 |
| Gemma-4-26B-A4B-It | 22 | 0.3 s | 81.6 |
| Mistral-7B-Instruct-v0.3 | 31 | 0.4 s | 71.0 |
| Mistral Small 4 119B 2603 | 29 | 0.4 s | 68.1 |
| Mistral-Small-4-119B-2603 | 29 | 0.4 s | 66.2 |
| Gemma-4-E4B-It | 42 | 0.7 s | 56.9 |
| Gemma-4-12B-It | 22 | 0.5 s | 39.8 |
| Devstral-Small-2-24B-Instruct-2512 | 30 | 0.8 s | 37.5 |
| Gemma-4-31B-It | 21 | 1.1 s | 17.4 |
| Devstral-2-123B-Instruct-2512 | 30 | 3.5 s | 8.2 |
| Mistral-Medium-3.5-128B | 34 | 4.6 s | 7.2 |

## Architecture

```mermaid
flowchart TD
    CLI["lightmetal CLI<br/>App.java (Java 25)"]
    HTTP["lm.http.boundary.HttpAPI<br/>/v1/messages · /v1/chat/completions (SSE) · /v1/models<br/>decider: /v1/systemone · /health · console files"]
    Console["console (browser)<br/>web components served from the JAR"]
    SPI["lm.generation.boundary.LightMetalText · LightMetalChat<br/>ServiceLoader&lt;BinaryOperator · UnaryOperator&gt;"]
    DSPI["lm.decision.boundary.LightMetalDecision<br/>ServiceLoader&lt;Function&gt;"]
    LM["lm.generation.boundary.LightMetal<br/>load · generate : Stream&lt;Token&gt;"]
    Decider["lm.decision.boundary.Decider<br/>load · decide : state + questions → answers"]
    Model["lm.backend.control.Model<br/>FFM → libllama.dylib"]
    Context["lm.backend.control.Context<br/>tokenize · decode · sample · encode"]
    CLI --> LM
    Console --> HTTP
    HTTP --> LM
    HTTP --> Decider
    SPI --> LM
    DSPI --> Decider
    LM --> Model
    Decider --> Model
    Model --> Context
```

### Flight Recorder events

lightmetal emits JDK Flight Recorder events for the work that takes time. There is
nothing to configure: start a recording and they are in it.

```
JDK_JAVA_OPTIONS="-XX:StartFlightRecording=filename=lightmetal.jfr" ./lmserve   # until exit
jcmd <pid> JFR.start duration=60s filename=lightmetal.jfr                       # a running server
```

| Event | What it captures |
|---|---|
| `lm.http.Request` | One HTTP request: method, resource, status, and how long it waited behind other requests |
| `lm.generation.ModelLoad` | Loading a generative model: architecture, context length, batch size |
| `lm.backend.Generation` | One prompt and its tokens: prompt and generated tokens, time to first token, time in llama.cpp, and what ended it |
| `lm.decision.DeciderLoad` | Loading a [decider](#strands-decider): encoder and context length |
| `lm.decision.Decision` | One decision request: encoder, questions, input tokens |
| `lm.decision.Pass` | One run through the decoder, for the state or for one question: tokens and tokens reused |
| `lm.conversion.Conversion` | One checkpoint written as GGUF: architecture, tensors, size |
| `lm.backend.Quantization` | One GGUF quantized: type, input and output size |

Decode throughput is `(generatedTokens - 1) / modelTime`. `modelTime` leaves out what the
reader does between two tokens, such as writing to a slow HTTP client; the event's duration
includes it. Open the file in JDK Mission Control under the category `lightmetal`, or read it
in the terminal:

```
jfr view lm.backend.Generation lightmetal.jfr
jfr print --events 'lm.*' lightmetal.jfr
```

The events hold no prompts, states, questions or answers. The JDK's own events do record the
command line, and with it a `-prompt` argument. Reduce a recording to lightmetal's events
before you pass it on:

```
jfr scrub --include-events 'lm.*' lightmetal.jfr shareable.jfr
```

### Regenerating FFM bindings

The jextract output under `src/main/java/lm/backend/ffm/llama_h/` is committed,
so a normal build needs no extra tooling. To regenerate against a newer
`llama.h`, install [`jextract`](https://github.com/openjdk/jextract) and run
[`src/main/scripts/jextract.sh`](src/main/scripts/jextract.sh).

## Configuration

`libllama.dylib` discovery falls back to `brew --prefix llama.cpp`; override
with the `LIGHTMETAL_LIB` environment variable.

### Minimal configuration

Only `model` is mandatory. Everything else has a default, and `template` is
auto-derived from the GGUF when not set explicitly. `model` is the GGUF file
name; the containing directory is taken from `models.directory` (default
`models`, relative to the current working directory).

```properties
models.directory=models
model=your.gguf
```

Properties are looked up in this order (later wins):

1. Hardcoded defaults
2. GGUF metadata (currently for `template` and `tokenizer.ggml.add_bos_token`)
3. `~/.lightmetal/app.properties` (global)
4. `./app.properties` (project-local)
5. `-Dproperty=value` JVM system properties
6. CLI flags (`-model`, `-prompt`, `-max-tokens`, …)

### Required

| Property | CLI flag | Effect |
|---|---|---|
| `model` | `-model` | Absolute path to a GGUF file. Required unless passed on the CLI. |

### Generation

All optional — defaults shown.

| Property | CLI flag | Default | Effect |
|---|---|---|---|
| `prompt` | `-prompt` | — | One-shot user prompt. Required unless `-serve`. |
| `max-tokens` | `-max-tokens` | `2048` | Max tokens to generate per request. |
| `temperature` | `-temperature` | `0.7` | Sampling temperature. |
| `top-p` | `-top-p` | `0.9` | Nucleus sampling cutoff. |
| `top-k` | `-top-k` | `40` | Top-k sampling cutoff. |
| `min-p` | `-min-p` | `0.05` | Min-p sampling cutoff. |
| `seed` | `-seed` | `nanoTime()` | RNG seed. |
| `generation.repeat.limit` | — | `64` | Stops a run once the same token id has been sampled this many times consecutively, logging `[warn] degenerate output: …`. Guards against a backend whose forward pass has broken down — it collapses onto one token from the first one sampled and never reaches an end-of-generation token, spending the whole budget on it. `0` disables. |

### HTTP server

| Property | CLI flag | Default | Effect |
|---|---|---|---|
| `serve` | `-serve` | `false` | Start `/v1/messages` + `/v1/chat/completions` instead of one-shot generation — or `/v1/systemone` and the [console](#console) when the model is a [decider](#strands-decider). |
| `port` | `-port` | `8080` | HTTP listen port. |

### Chat template

The template is resolved from the GGUF itself, in two passes: `general.architecture`
first, then a fragment of `general.name`. The architecture pass exists because
`general.name` is free-form — one catalogue file reports its HuggingFace cache directory,
`models--mistralai--Mistral-7B-Instruct-v0.3` — and because no name fragment separates
`mistral3` from `mistral4`, both of which contain "mistral".

| Template | Resolved by | Wire format |
|---|---|---|
| `MistralTekkenChatTemplate` | arch `mistral3`, arch `mistral4`, name `mistral`, `devstral`, `nemo` | `[SYSTEM_PROMPT]` · `[AVAILABLE_TOOLS]` · `[MODEL_SETTINGS]` · `[INST]` · `[TOOL_CALLS]<name>[ARGS]<json>` |
| `MistralInstructChatTemplate` | name `instruct-v0.` (Mistral-7B-Instruct v0.1/v0.2/v0.3) | `[AVAILABLE_TOOLS] ` · `[INST] ` · `[TOOL_CALLS] [{…}]` — one space after every control token, none before. This vocabulary has no `[SYSTEM_PROMPT]`, `[MODEL_SETTINGS]` or `[ARGS]` token, so the system prompt opens the first `[INST]` block. |
| `GemmaChatTemplate` | name `gemma-3`, `gemma-4` | `<\|turn>` · `<\|tool_call>` |
| `NemotronChatTemplate` | name `nemotron` | ChatML · `<function=…>` |
| `MellumChatTemplate` | name `mellum` | ChatML · `<tool_call>` JSON |

An unmatched GGUF is rejected rather than rendered with a generic template — adding a
model is a one-line entry in `lm.prompting.control.ModelFamily`.

| Property | Default | Effect |
|---|---|---|
| `template` | _(unset)_ | Legacy escape hatch for the HTTP endpoints only: `v0.3`, `v3` or `basic` force the plain Mistral `[INST]` prompt. Any other value is ignored. Superseded by `MistralInstructChatTemplate`, which the v0.x models now resolve to on their own. |
| `mistral4.reasoning_effort` | `none` | Value emitted in the tekken `[MODEL_SETTINGS]{"reasoning_effort":"…"}` block. The trained format accepts `none` or `high`. |

#### Known limitation: `arch=mistral4` on Metal

Mistral Small 4 (2603) GGUFs answer short prompts and then collapse into an endless
`<SPECIAL_31>` — an unnamed reserved token — once the batch exceeds roughly 32 tokens.
This is llama.cpp's Metal path for the architecture, not the prompt: the model is a
128-expert MoE with MLA attention, and the same batch is computed correctly on the CPU.
Reproduce it without lightmetal, on `llama.cpp 10310`:

```bash
P='[INST]'$(printf ' filler%.0s' {1..24})' What is the capital of France? Answer in one word.[/INST]'
llama-completion -m Mistral-Small-4-119B-2603-…-00001-of-00003.gguf \
    -no-cnv -st --temp 0 -n 6 -c 4096 --special -ngl 0  -p "$P"   # Paris</s>
llama-completion -m Mistral-Small-4-119B-2603-…-00001-of-00003.gguf \
    -no-cnv -st --temp 0 -n 6 -c 4096 --special -ngl 99 -p "$P"   # <SPECIAL_31>×6
```

Unaffected by `flash_attn`, `n_ubatch` and `n_ctx`, and reproducible on quantizations from
two independent publishers. Tracked upstream as
[ggml-org/llama.cpp#20668](https://github.com/ggml-org/llama.cpp/issues/20668). The wire
format needs no change — Mistral Small 4 and Mistral Medium 3.5 ship byte-identical
special-token tables and chat templates, and Medium 3.5 runs correctly. `MISTRAL_4` is
registered so the model resolves explicitly rather than falling through a name fragment;
`generation.repeat.limit` keeps a run like this from spending the whole token budget.
| `gemma4.enable_thinking` | `false` | When `true`, leaves the `<\|channel>thought` block open so the model emits reasoning before its answer (stripped from history on subsequent turns). |
| `nemotron.enable_thinking` | `false` | When `true`, prefills `<think>` in the generation prompt so the model reasons before answering. |
| `mellum.enable_thinking` | `false` | When `true`, leaves the generation prompt bare so the model opens its own `<think>` block. Left `false`, the prompt carries a pre-closed block — Mellum reasons unless told not to, so omitting the block is not the same as disabling it. |

### Context / KV cache

| Property | Default | Effect |
|---|---|---|
| `context.length` | `32768` | KV cache size in tokens. Memory scales linearly. The GGUF's full context (e.g. 262144 for gemma-4) is intentionally NOT auto-applied — that's what the model supports, not what fits your RAM. Raise it explicitly when you need it. |
| `context.batch.size` | `2048` | `n_ubatch` — physical decode chunk size. |

### Decider

| Property | Default | Effect |
|---|---|---|
| `decision.context.length` | `8192` | Decoding session of a [decider](#strands-decider), in tokens. The state plus one question must fit it whole — the v2 bidirectional pass cannot be split into batches — so it also sizes the batch; longer prompts are refused naming the limit. Independent of `context.length`. |
| `decision.encoder` | `native` | What runs the decoder of a [decider](#strands-decider): `native` is llama.cpp on the GPU, `java` is plain Java on the CPU [without llama.cpp](#without-llamacpp), for E2B deciders only. |
| `console.directory` | _(unset)_ | Folder the [console](#console) is served from instead of the JAR. The server refuses to start when the folder does not exist. |

### Debugging

| Property | Default | Effect |
|---|---|---|
| `debug` | `false` | When `true`, dumps every GGUF kv pair at load (`[inspector]   key = …`) and logs each stop-sequence match (`[stop] matched …`). |
| `progress` | `true` | Emits a cyan dot on stderr for each llama.cpp log tick during model load and inference. Set to `false` for clean output (e.g. when piping or benchmarking — `lmtps` disables it). |

### Environment variables

| Variable | Effect |
|---|---|
| `LIGHTMETAL_LIB` | Absolute path to `libllama.dylib`. Overrides the `brew --prefix llama.cpp` fallback. |

## Workshops

Hands-on workshops on Java, AI, Agents and Clouds:
[airhacks.live](https://airhacks.live).
