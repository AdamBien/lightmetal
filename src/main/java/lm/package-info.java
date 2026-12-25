/// # Lightmetal
/// > GPU LLM inference on Apple Silicon from a single zero-dependency Java
/// > executable JAR, over a Metal-enabled `libllama.dylib`.
///
/// ## Components
///
/// - `generation` is the composition root: it may call `backend`,
///   `prompting`, `catalog`, `inspection`, `configuration`, and `tools`.
/// - `http` may call `generation` and `tools`; `generation`'s `embed-chat`
///   reuses `http`'s Anthropic JSON mapping — the one deliberate cycle.
/// - `backend` may call `sampling` and `tokenization`; `sampling` and
///   `tokenization` reach native code only through `backend`'s vendored FFM
///   bindings.
/// - `prompting` may call `tools` for the tool-call wire format.
/// - `inspection` depends on no other BC; `catalog` reads only
///   `configuration`.
/// - `configuration` and `logging` are infrastructure: callable from every
///   BC, calling none.
/// - `decision` may call `backend`, `tokenization`, `catalog`, `inspection`,
///   and `configuration`; never `generation`, `prompting`, or `sampling`.
///   `http` may call `decision` to serve it.
/// - `conversion` may call `backend` to quantize; nothing calls
///   `conversion` but the `lmconvert` script.
/// - `console` runs in the browser: it reaches the decider only through the
///   decision and health resources of `http`, and `http` serves its files.
///
/// ## System invariants
///
/// - S1 — While a model is loaded, the system shall serialize all generation
///   against it — concurrent callers queue, never interleave. _(why:
///   llama.cpp contexts are not thread-safe)_
/// - S2 — The system shall confine native memory access (`MemorySegment`,
///   `Arena`) to `backend`, `sampling`, and `tokenization`.
///
/// ## Ubiquitous language
///
/// - GGUF — the single-file model format llama.cpp loads; header metadata +
///   tensor weights. Read by `inspection`, loaded by `backend`.
/// - Shard — one file of a multi-file GGUF (`…-00001-of-00003.gguf`); only
///   the first is addressed, llama.cpp follows the rest.
/// - Model family — the n:1 binding of a GGUF's architecture, or failing that
///   its model name, to a chat template. Owned by `prompting`.
/// - Turn — one conversation step: user text, assistant text, assistant
///   tool calls, or tool results. Owned by `prompting`.
/// - Channel — the tag on a generated token: `thought` (reasoning) vs
///   `final` (visible answer).
/// - Tool call — a model-requested function invocation with JSON arguments.
///   Owned by `tools`.
/// - Models directory — the one configured folder (`models.directory`)
///   model file names resolve against. Owned by `catalog`.
/// - Decider — a Strands Decider model: a decoder GGUF plus its readout,
///   answering questions instead of generating text. Loaded by `decision`.
/// - Readout — the decider's answer map, one row per answer code, applied
///   to the encoded state in place of a language-model head. The companion
///   file of a decider's decoder.
/// - State — the text a decision is asked about. Owned by `decision`.
/// - Question — one typed ask about a state: noul (yes or no), choice (one
///   of named options), or score (one level of an ordered rubric).
/// - Answer — a question's chosen value with its confidence between 0 and 1.
///
/// ## Decisions
///
/// - D1 (superseded by D5) — A process loads one model: a decider or a
///   generator, never both.
///   _(why: one native context, one request queue, one `model` setting;
///   rejected: a second model setting loading a decider beside a generator)_
/// - D2 — A model family may bind to a readout instead of a chat template.
///   _(why: a decider has no chat template, and a parallel registry would
///   split family resolution; rejected: a second family registry for
///   deciders)_
/// - D3 — The console ships in the JAR and lightmetal serves it. _(why: one
///   artifact, one address, no cross-origin access; rejected: a separate
///   frontend that calls the decider across origins)_
/// - D4 — The console sources live in
///   `src/main/resources/META-INF/resources`. _(why: the established place
///   for web content in a JAR, packaged by `zb` unchanged; rejected:
///   `src/main/resources/app`; a top-level `app/src`)_
/// - D5 — A server serves one model: a decider or a generator. In-process, a
///   host may use one of each. _(why: each embedding provider has its own
///   model, context and queue; rejected: one model per process)_
///
/// ## Stack
///
/// - java-cli-app · base package `lm` · built with `zb`, verified by the
///   `zunit` post-build hook
/// - web-components · BC `console` · source root
///   `src/main/resources/META-INF/resources` · verified by the browser
///   suite of `/web-system-tests`
package lm;
