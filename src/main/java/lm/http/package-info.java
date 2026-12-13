/// # Http
/// > Anthropic- and OpenAI-compatible front-ends over one loaded model, so
/// > existing clients switch by base URL alone.
///
/// ## Boundary
///
/// - `serve-model` — load a GGUF and expose it over HTTP until shutdown
/// - `start-api` — attach the front-end to an already-loaded model,
///   reporting the bound port
/// - `stop-api` — stop the server and its request executor
///
/// ## Requirements
///
/// ### R1: Lifecycle and threading
///
/// - R1.1 — When the front-end starts, the BC shall serve the Anthropic
///   messages, OpenAI chat-completions, and model-listing resources and
///   report the bound port.
/// - R1.2 — The BC shall queue concurrent requests, never interleave them.
///   _(why: llama.cpp contexts are not thread-safe)_
/// - R1.3 — If the port cannot be bound, then the BC shall fail, naming the
///   port.
///
/// ### R2: Anthropic messages
///
/// - R2.1 — When a valid messages request arrives, the BC shall respond in
///   the Anthropic Messages shape, with tool calls re-serialised as
///   tool-use content blocks.
/// - R2.2 — The BC shall accept and ignore the request's model field — the
///   loaded GGUF wins.
/// - R2.3 — If the request is not a POST, then the BC shall reject it as
///   method-not-allowed.
/// - R2.4 — If the path extends beyond the messages resource, then the BC
///   shall reject it as not-found, pointing OpenAI clients at the right
///   base URL. _(why: an OpenAI client based at `/v1/messages` would
///   otherwise get Anthropic JSON with no "choices" and a misleading 200)_
/// - R2.5 — If the body is not a valid messages payload, then the BC shall
///   reject it as an invalid request in the protocol's error shape.
/// - R2.6 — If generation fails, then the BC shall report an API error in
///   the protocol's error shape.
///
/// ### R3: OpenAI chat completions
///
/// - R3.1 — When a valid chat request arrives, the BC shall respond in the
///   Chat Completions shape, with tool calls re-serialised as function
///   tool-calls.
/// - R3.2 — Where streaming is requested, the BC shall emit the response as
///   chat-completion chunks over server-sent events, appending usage when
///   the request asks for it.
/// - R3.3 — While a tool call opens mid-stream, the BC shall stop emitting
///   visible content. _(why: a call is only parseable once its closing
///   marker arrives; already-streamed bytes cannot be retracted)_
/// - R3.4 — If the request is invalid (wrong method, malformed body, empty
///   messages), then the BC shall reject it in the protocol's error shape.
///
/// ### R4: Model listing
///
/// - R4.1 — When models are listed, the BC shall return the loaded model as
///   the single entry, under both the standard and the LM Studio-compatible
///   paths.
/// - R4.2 — The BC shall report the effective served context window, not
///   the GGUF's advertised maximum.
/// - R4.3 — If the listing is requested with a method other than GET, then
///   the BC shall reject it as method-not-allowed.
///
/// ### R5: Decider resources
///
/// - R5.1 — While a decider is loaded, when the front-end starts, the BC
///   shall serve the decision, health, and console resources and report the
///   bound port.
/// - R5.2 — While a decider is loaded, the BC shall not serve the messages,
///   chat-completions, and model-listing resources. _(why: a process is a
///   decider or a generator, never both — system decision D1)_
/// - R5.3 — When a valid decision request arrives, the BC shall respond with
///   the answers in the Strands Decider shape. _(why: decision BC, D1)_
/// - R5.4 — The BC shall serve the decision resource under the Strands
///   path and under the invocations alias.
/// - R5.5 — If a decision request is not a POST, then the BC shall reject it
///   as method-not-allowed.
/// - R5.6 — If the decision BC refuses a request, then the BC shall reject
///   it as unprocessable, with the reason of the refusal under `detail`.
/// - R5.7 — If the body of a decision request is not valid JSON, then the BC
///   shall reject it as unprocessable, with the reason under `detail`.
/// - R5.8 — If a decision fails after the request is accepted, then the BC
///   shall report a server error, with the reason under `detail`.
/// - R5.9 — When health is requested, the BC shall report the status, the
///   name of the loaded decider, and its context window.
/// - R5.10 — The BC shall serve the health resource under the health path
///   and under the ping alias.
/// - R5.11 — If health is requested with a method other than GET, then the
///   BC shall reject it as method-not-allowed.
///
/// ### R6: Console files
///
/// - R6.1 — While a decider is loaded, when the root address is requested,
///   the BC shall return the entry document of the console.
/// - R6.2 — While a decider is loaded, when a console file is requested, the
///   BC shall return it with the media type of its kind. _(why: a browser
///   refuses a script module without a script media type)_
/// - R6.3 — If the requested file is not part of the console, then the BC
///   shall reject the request as not-found.
/// - R6.4 — If the requested path leaves the console folder, then the BC
///   shall reject the request as not-found.
/// - R6.5 — If a console file is requested with a method other than GET,
///   then the BC shall reject the request as method-not-allowed.
/// - R6.6 — While a generator is loaded, the BC shall not serve the console.
/// - R6.7 — Where a console folder is configured, the BC shall serve the
///   console files from that folder instead of the JAR. _(why: an edit shows
///   after a browser reload, without a rebuild)_
/// - R6.8 — If the configured console folder does not exist, then the BC
///   shall fail at start, naming the folder.
///
/// ## Entities
///
/// - AnthropicMessagesRequest, OpenAIChatRequest
///
/// ## Out of scope
///
/// - Anthropic-side streaming — `stream` on `/v1/messages` is ignored; the
///   response is always a single JSON document.
/// - Authentication, TLS, rate limiting.
/// - Multi-model routing — the `model` field is ignored on every endpoint;
///   one process serves one loaded GGUF.
package lm.http;
