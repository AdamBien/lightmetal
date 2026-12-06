## Capability
- name: `decision`
- kind: new
- goal: an agent gets a classified, routed or scored answer about a piece of text, with a confidence, from a locally loaded Strands Decider model
- responsibility: load a Strands Decider model with its readout, and answer typed questions about a submitted state in one pass, each answer with a confidence

## Actors
- primary: a Strands Decider client — an agent runtime or script that submits a state and questions
- supporting: `backend` — capability `backend`; loading the decider's weights and running the single forward pass that yields the state's final representation
- supporting: `tokenization` — capability `tokenization`; turning state and questions into token ids
- supporting: `catalog` — capability `catalog`; resolving the decider model's file name inside the models directory
- supporting: `inspection` — capability `inspection`; reading the model's metadata to recognise it as a decider
- supporting: the Strands Decider weight distribution — external; the published decoder and readout this capability loads but does not produce

## Main scenario
1. `decide` — the client submits a state (free text) and a list of questions, each typed noul (yes or no), choice (one of named options) or score (one level of an ordered rubric).
2. The system encodes the state once, so every question in the request shares that encoding.
3. The system reads each question's answer from the encoded state without generating tokens, and attaches a confidence to it.
4. The system returns one answer per question, in the order the questions were submitted: the question's type, the chosen value (yes or no, the option's label, or the rubric level) and its confidence between 0 and 1, plus the token count consumed and the elapsed time. A request is never answered empty: a request without questions is invalid.

## Inputs
- state: free text; required; invalid when empty or blank
- questions: a list of one or more questions; required; invalid when empty
- noul question: question text; required: text; invalid when the text is empty
- choice question: question text and a list of option labels; required: both; invalid when fewer than two options, more than 255 options, an empty label, or duplicate labels
- score question: question text and an ordered list of rubric levels; required: both; invalid when fewer than two levels, more than 255 levels, an empty level, or duplicate levels
- question type: one of noul, choice, score; required; invalid when any other value

## Extensions
- 1a. no decider model is loaded -> reject the request, naming the loaded model and stating that it answers no decisions
- 1b. the state and questions together exceed the loaded context window -> reject the request, naming the context window and the size submitted
- 1c. the same request is submitted again -> return the same answers; nothing is kept, nothing changes
- 3a. a question's answer is below any confidence -> still return it; the client decides what to do with a low confidence
- *a. the client disconnects before the answer is ready -> discard the answer; nothing is kept
- *b. requests arrive concurrently -> queue them, never interleave them (system invariant S1)

## Lifecycle
- one decider model per process, loaded at startup from the configured model name together with its readout, kept until shutdown; if the readout is missing or does not fit the decoder, loading fails naming the file and the mismatch; nothing is kept between requests

## Entities
- none

## Out of scope
- v1 pointer-head decider models on a Qwen 3.5 decoder — lightmetal has no Qwen decoder, and the v1 head reads several positions rather than one
- images in the state — text only
- producing or converting decider weights — the operator supplies them in the format lightmetal loads
- confidence thresholds, filtering or escalation — the client applies its own policy
- answering decisions through the chat or messages front-ends — the chat shape cannot carry typed questions
- fine-tuning, training the readout, or calibration reporting

## Decisions
- record: the request and response are compatible with existing Strands Decider clients, so a client switches by base address alone _(rejected: a lightmetal-specific request shape; mapping decisions onto the OpenAI or Anthropic chat protocols)_
- record: answers are read from the encoded state in one pass, never generated token by token _(rejected: prompting the decoder for an answer token and parsing it, which gives no confidence and is slower)_
- record: the state is encoded once per request and shared by all its questions _(rejected: one pass per question)_
- record: the decider runs in the same process and through the same model-loading path as generative models _(rejected: delegating to the Strands Python server)_
- record: a model family may bind to a readout instead of a chat template; "model family" widens accordingly _(rejected: a second, parallel family registry for deciders)_
- record: only v2 readout models on Gemma 4 decoders are supported _(rejected: v1 pointer-head models, see Out of scope)_

## Open issues
- Can a decider be loaded beside a generative model in one process, or is a process either a decider or a generator? The lifecycle above assumes either-or.
- When the state exceeds the context window: reject, as written in 1b, or truncate the state from the front and say so in the answer?
- When one question is invalid: reject the whole request naming every invalid question, as the default rejection does, or answer the valid ones and mark the invalid one?
- Should choice and score answers carry only the chosen value with its confidence, or the full probability over every option or level?
- How does the operator name a decider: the readout found beside the decoder by a naming convention, or an explicit second setting?
- Should the model be answerable from the CLI as well, for a one-shot decision without a server?
