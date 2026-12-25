/// # Decision
/// > Load a Strands Decider model with its readout, and answer typed
/// > questions about a submitted state in one pass, each answer with a
/// > confidence.
///
/// ## Boundary
///
/// - `load-decider` — load the configured decider (decoder and companion
///   readout), ready to answer
/// - `decide` — a state and one or more typed questions in, one answer per
///   question out, each with a confidence
/// - `embed-decision` — zero-coupling in-process decision: the client
///   protocol's request text in, its response text out, over a warm
///   single-decider session
/// - `unload-decider` — release the loaded decider
///
/// ## Requirements
///
/// ### R1: Load a decider
///
/// - R1.1 — When a decider is loaded, the BC shall resolve the decoder by its
///   configured file name and the readout as the companion file with the
///   same base name in the models directory. _(why: one setting names a
///   model, for generators and deciders alike)_
/// - R1.2 — If the companion readout is missing, then the BC shall fail,
///   naming the expected file.
/// - R1.3 — If the readout does not fit the decoder, then the BC shall fail,
///   naming the mismatch. _(why: a readout trained for another decoder
///   returns confident nonsense, not an error)_
/// - R1.4 — The BC shall keep one loaded decider per process until it is
///   unloaded.
/// - R1.5 — If the decoder file cannot be loaded, then the BC shall fail,
///   naming the file.
///
/// ### R2: Decide
///
/// - R2.1 — When a state and at least one question arrive, the BC shall
///   encode the state once and answer every question from that encoding.
///   _(why: the Strands Decider reads answers from one encoded state; no
///   token is generated, so one pass answers all questions)_
/// - R2.2 — When a question is answered, the BC shall return its type, the
///   chosen value, and a confidence between 0 and 1. _(why: the chosen
///   value is yes or no for a noul question, the option label for a choice
///   question, the rubric level for a score question)_
/// - R2.3 — The BC shall return the answers in the order of the questions.
/// - R2.4 — When a request completes, the BC shall report the number of
///   tokens consumed and the elapsed time.
/// - R2.5 — The BC shall return every answer, whatever its confidence.
///   _(why: thresholds and escalation are the client's policy)_
/// - R2.6 — While the same decider is loaded, when the same state and
///   questions are submitted again, the BC shall return the same answers.
/// - R2.7 — While a decider is loaded, the BC shall serialize decisions —
///   concurrent callers queue, never interleave. _(why: system invariant S1)_
///
/// ### R3: Reject an invalid request
///
/// - R3.1 — If the state is empty or blank, then the BC shall reject the
///   request, naming the state.
/// - R3.2 — If the request carries no question, then the BC shall reject the
///   request.
/// - R3.3 — If a question carries a type other than noul, choice, or score,
///   then the BC shall reject the request, naming the question and the type.
/// - R3.4 — If a question's text is empty, then the BC shall reject the
///   request, naming the question.
/// - R3.5 — If a choice question carries fewer than 2 options, more than 255
///   options, an empty option label, or a duplicate option label, then the
///   BC shall reject the request, naming the question and the rule broken.
/// - R3.6 — If a score question carries fewer than 2 levels, more than 255
///   levels, an empty level, or a duplicate level, then the BC shall reject
///   the request, naming the question and the rule broken.
/// - R3.7 — If one or more questions are invalid, then the BC shall answer
///   none of them and name every invalid question in the rejection.
/// - R3.8 — If the state and the questions together exceed the loaded
///   context window, then the BC shall reject the request, naming the
///   context window and the size submitted.
/// - R3.9 — If no decider is loaded, then the BC shall reject the request,
///   naming the loaded model. _(why: a process is a decider or a generator,
///   never both — system decision D1)_
///
/// ### R4: In-process embedding
///
/// - R4.1 — The BC shall be discoverable by hosts through the JDK service
///   loader under a JDK-owned descriptor, driveable with strings alone.
///   _(why: a local zsmith agent must not compile against lightmetal types;
///   same contract as the generation BC's chat embedding)_
/// - R4.2 — When an embedded decision request arrives, the BC shall take the
///   decider from the request, falling back to configuration.
/// - R4.3 — If no decider is named in the request or the configuration, then
///   the BC shall fail, naming both places to set it.
/// - R4.4 — While the requested decider matches the loaded one, the BC shall
///   reuse the warm session; a different decider swaps it (unload old, load
///   new).
/// - R4.5 — When an embedded request is answered, the BC shall use the same
///   request and response shape as a served decision. _(why: one protocol
///   for the served and the in-process path)_
/// - R4.6 — The BC shall serialize embedded invocations — one loaded
///   decider, one in-flight request.
///
/// ### R5: Unload a decider
///
/// - R5.1 — When a decider is unloaded, the BC shall release the decoder and
///   the readout.
///
/// ## Decisions
///
/// - D1 — The request and response are compatible with existing Strands
///   Decider clients, so a client switches by base address alone. _(why: the
///   decider already has clients; rejected: a lightmetal-specific request
///   shape; mapping decisions onto the OpenAI or Anthropic chat protocols)_
/// - D2 — Answers are read from the encoded state in one pass, never
///   generated token by token. _(why: one pass gives a confidence and is
///   faster; rejected: prompting the decoder for an answer token and parsing
///   it)_
/// - D3 — The state is encoded once per request and shared by all its
///   questions. _(why: the v2 decider is trained this way; rejected: one pass
///   per question)_
/// - D4 — The decider runs in the same process and through the same
///   model-loading path as generative models. _(why: one JAR, one models
///   directory; rejected: delegating to the Strands Python server)_
/// - D5 — Only v2 readout models on Gemma 4 decoders are supported. _(why:
///   lightmetal has no Qwen decoder, and the v1 pointer head reads several
///   positions; rejected: v1 pointer-head models)_
/// - D6 — The readout is the companion file with the decoder's base name in
///   the models directory. _(why: one setting names a model; rejected: an
///   explicit second setting; a readout embedded in the decoder file)_
/// - D7 — An answer carries the chosen value and one confidence. _(why:
///   matches the Strands Decider response; rejected: the full probability
///   over every option or level)_
/// - D8 — A decision is reachable served and in-process, not as a CLI
///   one-shot. _(why: the local zsmith agent embeds it; rejected: a CLI
///   command that prints answers and exits)_
///
/// ## References
///
/// - [Strands Decider](https://github.com/strands-labs/strands-decider) —
///   question types, answer and confidence shape, request and response of
///   the client protocol (governs R2, R3, R4.5)
/// - [strands-decider-12B-gemma4-v2-2611](https://huggingface.co/StrandsAgents/strands-decider-12B-gemma4-v2-2611)
///   — the v2 decoder-plus-readout layout this BC loads (governs R1)
///
/// ## Out of scope
///
/// - v1 pointer-head decider models on a Qwen 3.5 decoder — see D5.
/// - Images in the state — text only.
/// - Producing or converting decider weights — the operator supplies them
///   in the format lightmetal loads.
/// - Confidence thresholds, filtering, or escalation — the client's policy.
/// - Answering decisions through the chat or messages front-ends — the chat
///   shape cannot carry typed questions.
/// - Fine-tuning, training the readout, or calibration reporting.
/// - A CLI one-shot decision — see D8.
/// - Transport, request queueing across front-ends, and a client that
///   disconnects before the answer — http BC.
/// - Rejecting a chat or completion against a loaded decider — generation
///   BC (system decision D1).
///
/// ## Notes
///
/// A decider is the decoder GGUF plus `<base>.readout.safetensors` beside it,
/// where `<base>` is the GGUF file name without its extension; an optional
/// `<base>.decision_config.json` carries the temperature, the soft-cap and the
/// validated prompt length, else the published v2 values apply. The decoder
/// is converted from the published checkpoint like any Gemma 4 model; the
/// readout is the published file renamed. A GGUF with a readout beside it is
/// served as a decider, never as a chat model.
///
/// `decision.context.length` (default 8192) sizes the decoding session; one
/// prompt — the state plus one question — must fit it whole, because the
/// bidirectional pass of the v2 recipe cannot be split across batches. The
/// same recipe attends without Gemma 4's sliding window, which the load
/// switches off through llama.cpp's metadata override.
///
/// `decision.encoder` names what runs the decoder: `native` (the default) is
/// llama.cpp on the GPU, `java` is a decoder in plain Java on the CPU that
/// loads no native library. Both read the same GGUF; the Java one runs the E2B
/// layout in F32, BF16 or Q8_0 and refuses anything else. Its loops hold
/// activations by feature, then token, because HotSpot vectorizes that shape
/// by itself — the Vector API is an incubator module, which neither `zb` nor
/// the manifest of an executable JAR can enable.
///
/// The in-process path registers under `META-INF/services/java.util.function.Function`
/// — not `UnaryOperator`, which the chat embedding owns, so a host taking the
/// first provider of either descriptor never gets the wrong one.
package lm.decision;
