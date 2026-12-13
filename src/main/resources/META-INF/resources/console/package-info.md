# Console
> Let a person try a state and typed questions against the loaded decider in a
> browser, and see every answer with its probabilities.

## Boundary

- `show-decider` — show which decider is loaded
- `edit-request` — enter a state and add, change, or remove typed questions
- `submit-request` — send the request to the decider and show the answers or
  the rejection
- `copy-request` — copy the current request as a curl command
- `load-example` — replace the current request with a larger example

## Requirements

### R1: Show the decider

- R1.1 — When the console opens, the BC shall show the name of the loaded
  decider and its context window.
- R1.2 — If the decider does not respond when the console opens, then the BC
  shall show that the decider is unreachable.

### R2: Edit a request

- R2.1 — When the console opens, the BC shall show a short example request:
  one sentence as the state and one noul question.
- R2.2 — When a person adds a question, the BC shall append a noul question
  with an empty name and empty instructions.
- R2.3 — The BC shall offer a name, a type, and instructions for every
  question.
- R2.4 — The BC shall offer the types noul, choice, and score.
- R2.5 — While a question is of type noul, the BC shall offer an optional
  description for true and an optional description for false.
- R2.6 — While a question is of type choice, the BC shall let a person add and
  remove options, each with a label and a description.
- R2.7 — While a question is of type score, the BC shall let a person add and
  remove levels, kept in the order entered, lowest first.
- R2.8 — When a person changes the type of a question, the BC shall keep its
  name and its instructions.
- R2.9 — When a person changes the type of a question, the BC shall discard
  the descriptions, options, or levels of the previous type.
- R2.10 — When a person removes a question, the BC shall remove it from the
  request.

### R3: Submit a request

- R3.1 — When a person submits the request, the BC shall send the state and
  every question, each with its type, in the order shown.
- R3.2 — The BC shall send the request as entered, without a check against the
  rules of the decider. _(why: the console also tests the rejections; see D1)_
- R3.3 — If a question has no name, then the BC shall not send the request and
  shall name the position of the question. _(why: the request keys questions
  by name)_
- R3.4 — If two questions carry the same name, then the BC shall not send the
  request and shall name the repeated name.
- R3.5 — The BC shall omit an empty description of true or false from the
  request.
- R3.6 — While a request is in flight, the BC shall accept no further
  submission.
- R3.7 — When a person submits the request, the BC shall remove the answers
  and the rejection of the previous request.
- R3.8 — When the answers arrive, the BC shall show one answer per question,
  under the name of the question, in the order of the questions.
- R3.9 — When a noul answer arrives, the BC shall show the probability of true
  as a number and as a bar.
- R3.10 — When a choice answer arrives, the BC shall show the chosen option,
  the confidence, and one bar per option with its probability.
- R3.11 — When a score answer arrives, the BC shall show the score, the
  confidence, and one bar per level with its label and its probability.
- R3.12 — When the answers arrive, the BC shall show the number of input
  tokens and the latency that the decider reports.
- R3.13 — If the decider rejects the request, then the BC shall show the text
  of the rejection unchanged.
- R3.14 — If the decider fails or does not respond, then the BC shall show the
  failure.

### R4: Copy a request

- R4.1 — When a person copies the request, the BC shall put a curl command on
  the clipboard that sends the request to the address the console was opened
  from.
- R4.2 — The BC shall copy the same request body that a submission sends.
- R4.3 — If a question has no name or two questions carry the same name, then
  the BC shall copy nothing and shall name the question.

### R5: Load an example

- R5.1 — When a person loads the Java example, the BC shall replace the state
  and the questions with a request about a Java application.
- R5.2 — The BC shall give the Java example one question of each type.
- R5.3 — When a person loads the Java example, the BC shall remove the answers
  and the rejection of the previous request.

## Entities

- Decider, Question, Answer

## Decisions

- D1 — The console does not check a request against the rules of the decider;
  the decider is the only judge. _(why: a testing tool must reach the
  rejections; rejected: the console blocks invalid input)_

## References

- [Strands Decider](https://github.com/strands-labs/strands-decider) — the
  request and response the console sends and reads (governs R3, R4)

## Out of scope

- Keeping the state and the questions across a browser reload.
- A raw view of the response.
- A history of requests, or a comparison of two answers.
- Editing the request as raw JSON.
- Reordering questions, options, or levels — remove and add again.
- A question without a type — the console always sends the type.
- Images and audio in the state — the decider accepts text only.
- A chat console for a generator — the console is served for a decider only.
- Confidence thresholds — the client's policy, see the decision BC.
- Checking the decider again after the console opened — a reload does that.
