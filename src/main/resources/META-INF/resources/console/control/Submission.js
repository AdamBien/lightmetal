import { createAction } from "@reduxjs/toolkit";
import store from "../../store.js";
import { toAnswers } from "./Answers.js";
import { curlCommand, decisionAddress, nameProblem, requestBody } from "./RequestBody.js";

const REJECTED = 422;

export const requestSubmittedAction = createAction("requestSubmittedAction");
export const requestRefusedAction = createAction("requestRefusedAction");
export const answersArrivedAction = createAction("answersArrivedAction");
export const requestRejectedAction = createAction("requestRejectedAction");
export const requestFailedAction = createAction("requestFailedAction");
export const requestCopiedAction = createAction("requestCopiedAction");
export const copyRefusedAction = createAction("copyRefusedAction");

const detailOf = async response => {
    try {
        const { detail } = await response.json();
        return typeof detail === "string" ? detail : "";
    } catch {
        return "";
    }
};

const outcomeOf = async (response, questions) => {
    if (response.ok) {
        const { answers, usage, latency_ms } = await response.json();
        return answersArrivedAction({
            answers: toAnswers(questions, answers),
            inputTokens: usage.input_tokens,
            latencyMs: latency_ms
        });
    }
    const detail = await detailOf(response);
    if (response.status === REJECTED) return requestRejectedAction(detail || "The decider rejected the request without a reason.");
    return requestFailedAction(detail || `The decider failed with status ${response.status}.`);
};

/**
 * Sends the current request to the decider and records the answers, the rejection or the failure.
 * @returns {Promise<void>}
 */
export const submitRequest = async () => {
    const { state, questions, pending } = store.getState().console;
    if (pending) return;
    store.dispatch(requestSubmittedAction());
    const problem = nameProblem(questions);
    if (problem) {
        store.dispatch(requestRefusedAction(problem));
        return;
    }
    try {
        const response = await fetch(decisionAddress(), {
            method: "POST",
            headers: { "content-type": "application/json" },
            body: requestBody(state, questions)
        });
        store.dispatch(await outcomeOf(response, questions));
    } catch (cause) {
        console.error(new Error("the decision request failed", { cause }));
        store.dispatch(requestFailedAction("The decider did not respond."));
    }
};

/**
 * Puts the current request on the clipboard as a curl command.
 * @returns {Promise<void>}
 */
export const copyRequest = async () => {
    const { state, questions } = store.getState().console;
    const problem = nameProblem(questions);
    if (problem) {
        store.dispatch(copyRefusedAction(problem));
        return;
    }
    try {
        await navigator.clipboard.writeText(curlCommand(location.origin, requestBody(state, questions)));
        store.dispatch(requestCopiedAction());
    } catch (cause) {
        console.error(new Error("the clipboard is not available", { cause }));
        store.dispatch(copyRefusedAction("The browser refused access to the clipboard."));
    }
};
