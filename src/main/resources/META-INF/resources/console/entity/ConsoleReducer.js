import { createReducer } from "@reduxjs/toolkit";
import { deciderLoadedAction, deciderUnreachableAction } from "../control/DeciderStatus.js";
import {
    levelAddedAction, levelChangedAction, levelRemovedAction,
    optionAddedAction, optionChangedAction, optionRemovedAction,
    exampleLoadedAction, questionAddedAction, questionChangedAction, questionRemovedAction, questionTypeChangedAction,
    stateChangedAction
} from "../control/RequestEditing.js";
import {
    answersArrivedAction, copyRefusedAction, requestCopiedAction, requestFailedAction,
    requestRefusedAction, requestRejectedAction, requestSubmittedAction
} from "../control/Submission.js";
import { JAVA_REQUEST, OPENING_REQUEST } from "./ExampleRequest.js";

/**
 * @typedef {Object} Decider
 * @property {"unknown"|"loaded"|"unreachable"} status
 * @property {string} name
 * @property {number} window the context window in tokens
 */

/**
 * @typedef {Object} Question
 * @property {string} name
 * @property {"noul"|"choice"|"score"} type
 * @property {string} instructions
 * @property {string} trueDescription noul only
 * @property {string} falseDescription noul only
 * @property {{label: string, description: string}[]} options choice only
 * @property {string[]} levels score only, lowest first
 */

/**
 * @typedef {Object} Answer
 * @property {string} name the name of the question
 * @property {"noul"|"choice"|"score"} type
 * @property {string} value the chosen option or the score, empty for noul
 * @property {number} confidence unused for noul
 * @property {{label: string, probability: number}[]} probabilities
 */

/**
 * The state of the console: the decider, the request being edited, and the outcome of the
 * last submission. `rejection` is the decider's reason, unchanged; `refusal` says why the
 * console did not send or copy the request.
 */
const initialState = {
    decider: { status: "unknown", name: "", window: 0 },
    state: OPENING_REQUEST.state,
    questions: OPENING_REQUEST.questions,
    pending: false,
    answered: false,
    answers: [],
    inputTokens: 0,
    latencyMs: 0,
    rejection: "",
    failure: "",
    refusal: "",
    copied: false
};

const TYPE_FIELDS = { trueDescription: "", falseDescription: "", options: [], levels: [] };

/** @returns {Question} */
const newQuestion = () => ({ name: "", type: "noul", instructions: "", ...structuredClone(TYPE_FIELDS) });

const withoutOutcome = state => ({
    ...state,
    answered: false,
    answers: [],
    inputTokens: 0,
    latencyMs: 0,
    rejection: "",
    failure: "",
    refusal: "",
    copied: false
});

export const consoleReducer = createReducer(initialState, (builder) => {
    builder.addCase(deciderLoadedAction, (state, { payload: { name, window } }) => {
        state.decider = { status: "loaded", name, window };
    }).addCase(deciderUnreachableAction, (state) => {
        state.decider = { status: "unreachable", name: "", window: 0 };
    }).addCase(exampleLoadedAction, (state) => (
        { ...withoutOutcome(state), ...structuredClone(JAVA_REQUEST) }
    )).addCase(stateChangedAction, (state, { payload }) => {
        state.state = payload;
    }).addCase(questionAddedAction, (state) => {
        state.questions.push(newQuestion());
    }).addCase(questionRemovedAction, (state, { payload }) => {
        state.questions.splice(payload, 1);
    }).addCase(questionChangedAction, (state, { payload: { question, field, value } }) => {
        state.questions[question][field] = value;
    }).addCase(questionTypeChangedAction, (state, { payload: { question, type } }) => {
        const { name, instructions } = state.questions[question];
        state.questions[question] = { name, type, instructions, ...structuredClone(TYPE_FIELDS) };
    }).addCase(optionAddedAction, (state, { payload }) => {
        state.questions[payload].options.push({ label: "", description: "" });
    }).addCase(optionRemovedAction, (state, { payload: { question, option } }) => {
        state.questions[question].options.splice(option, 1);
    }).addCase(optionChangedAction, (state, { payload: { question, option, field, value } }) => {
        state.questions[question].options[option][field] = value;
    }).addCase(levelAddedAction, (state, { payload }) => {
        state.questions[payload].levels.push("");
    }).addCase(levelRemovedAction, (state, { payload: { question, level } }) => {
        state.questions[question].levels.splice(level, 1);
    }).addCase(levelChangedAction, (state, { payload: { question, level, value } }) => {
        state.questions[question].levels[level] = value;
    }).addCase(requestSubmittedAction, (state) => (
        { ...withoutOutcome(state), pending: true }
    )).addCase(requestRefusedAction, (state, { payload }) => {
        state.pending = false;
        state.refusal = payload;
    }).addCase(answersArrivedAction, (state, { payload: { answers, inputTokens, latencyMs } }) => (
        { ...state, pending: false, answered: true, answers, inputTokens, latencyMs }
    )).addCase(requestRejectedAction, (state, { payload }) => {
        state.pending = false;
        state.rejection = payload;
    }).addCase(requestFailedAction, (state, { payload }) => {
        state.pending = false;
        state.failure = payload;
    }).addCase(requestCopiedAction, (state) => {
        state.refusal = "";
        state.copied = true;
    }).addCase(copyRefusedAction, (state, { payload }) => {
        state.refusal = payload;
        state.copied = false;
    });
});
