import { createAction } from "@reduxjs/toolkit";
import store from "../../store.js";

export const exampleLoadedAction = createAction("exampleLoadedAction");
export const exampleLoaded = _ => {
    store.dispatch(exampleLoadedAction());
};

export const stateChangedAction = createAction("stateChangedAction");
/** @param {string} text */
export const stateChanged = text => {
    store.dispatch(stateChangedAction(text));
};

export const questionAddedAction = createAction("questionAddedAction");
export const questionAdded = _ => {
    store.dispatch(questionAddedAction());
};

export const questionRemovedAction = createAction("questionRemovedAction");
/** @param {number} question position of the question */
export const questionRemoved = question => {
    store.dispatch(questionRemovedAction(question));
};

export const questionChangedAction = createAction("questionChangedAction");
/**
 * @param {number} question position of the question
 * @param {string} field name, instructions, trueDescription or falseDescription
 * @param {string} value
 */
export const questionChanged = (question, field, value) => {
    store.dispatch(questionChangedAction({ question, field, value }));
};

export const questionTypeChangedAction = createAction("questionTypeChangedAction");
/**
 * @param {number} question position of the question
 * @param {string} type noul, choice or score
 */
export const questionTypeChanged = (question, type) => {
    store.dispatch(questionTypeChangedAction({ question, type }));
};

export const optionAddedAction = createAction("optionAddedAction");
/** @param {number} question position of the question */
export const optionAdded = question => {
    store.dispatch(optionAddedAction(question));
};

export const optionRemovedAction = createAction("optionRemovedAction");
/**
 * @param {number} question position of the question
 * @param {number} option position of the option
 */
export const optionRemoved = (question, option) => {
    store.dispatch(optionRemovedAction({ question, option }));
};

export const optionChangedAction = createAction("optionChangedAction");
/**
 * @param {number} question position of the question
 * @param {number} option position of the option
 * @param {string} field label or description
 * @param {string} value
 */
export const optionChanged = (question, option, field, value) => {
    store.dispatch(optionChangedAction({ question, option, field, value }));
};

export const levelAddedAction = createAction("levelAddedAction");
/** @param {number} question position of the question */
export const levelAdded = question => {
    store.dispatch(levelAddedAction(question));
};

export const levelRemovedAction = createAction("levelRemovedAction");
/**
 * @param {number} question position of the question
 * @param {number} level position of the level
 */
export const levelRemoved = (question, level) => {
    store.dispatch(levelRemovedAction({ question, level }));
};

export const levelChangedAction = createAction("levelChangedAction");
/**
 * @param {number} question position of the question
 * @param {number} level position of the level
 * @param {string} value
 */
export const levelChanged = (question, level, value) => {
    store.dispatch(levelChangedAction({ question, level, value }));
};
