/// # Conversion
/// > Turn a downloaded Hugging Face Gemma 4 checkpoint into a GGUF llama.cpp
/// > loads — inside the process, without Python or a llama.cpp checkout.
///
/// ## Boundary
///
/// - `name-architecture` — report a checkpoint's architecture, refusing one
///   that cannot be converted
/// - `convert-checkpoint` — write the checkpoint's language model as a bf16
///   GGUF
/// - `quantize-model` — rewrite a GGUF in another quantization
///
/// ## Requirements
///
/// ### R1: Convert a checkpoint
///
/// - R1.1 — When a Gemma 4 checkpoint is converted, the BC shall write a
///   GGUF v3 file holding the generated RoPE frequencies followed by the
///   language model's tensors under llama.cpp's names, part by part and
///   sorted by checkpoint name within a part.
/// - R1.2 — The BC shall leave vision, audio and other non-text tensors out
///   of the GGUF. _(why: llama.cpp loads them from a separate projector
///   file; a decider never uses them)_
/// - R1.3 — The BC shall keep weight matrices in bf16 and write vectors,
///   norms, the expert router and non-weight tensors as F32. _(why: llama.cpp
///   reads these as F32 and its quantizer leaves them untouched)_
/// - R1.4 — The BC shall describe the model with the `gemma4` hyperparameter
///   keys llama.cpp reads: per-layer sliding-window pattern, head counts and
///   lengths for sliding and full attention, shared KV layers, per-layer
///   input width, expert sizes.
/// - R1.5 — When the checkpoint spans several weight parts, the BC shall
///   read the parts its weight map names.
/// - R1.6 — If the architecture is not a Gemma 4 language model, then the BC
///   shall fail before writing, naming the architecture and the supported
///   ones.
/// - R1.7 — If a language-model tensor has no llama.cpp name, then the BC
///   shall fail, naming the tensor. _(why: a silently dropped tensor loads
///   and answers wrong)_
/// - R1.8 — If the configuration states a setting this BC does not translate,
///   then the BC shall fail, naming the setting.
/// - R1.9 — If the weight parts and the weight map disagree, then the BC
///   shall fail, naming the missing and the extra tensors.
/// - R1.10 — While a conversion is running, the BC shall keep the GGUF under
///   a partial name, so a file under its final name is always complete.
///
/// ### R2: Describe the tokenizer
///
/// - R2.1 — When a checkpoint is converted, the BC shall list every token in
///   id order with its type: byte tokens, control for special tokens,
///   user-defined for the channel, tool-call and tool-response markers,
///   normal otherwise. _(why: llama.cpp matches control and user-defined
///   tokens as whole tokens in a prompt; a marker left normal is split by
///   BPE)_
/// - R2.2 — The BC shall write the BPE merges space-separated, a space
///   inside a merge part encoded out of the way.
/// - R2.3 — The BC shall state the special token ids the tokenizer
///   configuration names, falling back to the model configuration, and
///   mark the tokenizer as adding BOS without a space prefix.
/// - R2.4 — While the checkpoint carries a chat template, the BC shall
///   store it.
/// - R2.5 — The BC shall cut the token embedding table to the tokenizer's
///   stated vocabulary size.
/// - R2.6 — If the tokenizer is not a byte-fallback BPE tokenizer, or adds
///   special tokens or case folding by itself, then the BC shall fail.
///
/// ### R3: Quantize a model
///
/// - R3.1 — When a GGUF is quantized, the BC shall delegate to `backend`.
///
/// ## Entities
///
/// - Checkpoint
/// - Hyperparameters
/// - Tensor
/// - TensorType
/// - Metadata
/// - Vocabulary
///
/// ## Out of scope
///
/// - Architectures other than Gemma 4 — each needs its own tensor names and
///   keys; the BC refuses instead of guessing.
/// - Authorship metadata beyond the model name (license, base model, tags,
///   size label) and sampling defaults — informational, and they would need
///   a YAML model-card reader.
/// - Multimodal projector files, quantized checkpoints (NVFP4, FP8), LoRA
///   adapters, split output.
/// - Downloading checkpoints.
///
/// ## Notes
///
/// A port of llama.cpp's `Gemma4Model` converter (build 10310), kept in its
/// statement order so the two can be read side by side. On the tensor layouts
/// of the five published v2 Strands Deciders (12B, E2B, E4B, 26B-A4B, 31B)
/// its output matches the reference converter's in every key-value it writes
/// and in every tensor's name, type, shape, offset and bytes.
///
/// BF16 weights are copied bit for bit; the reference would additionally
/// quiet signalling NaNs, which a usable checkpoint does not contain.
///
/// Tensor data is streamed from the weight parts, never mapped or held as a
/// whole, so a checkpoint larger than memory converts.
package lm.conversion;
