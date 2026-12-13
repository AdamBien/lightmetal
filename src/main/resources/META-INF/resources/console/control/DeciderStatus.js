import { createAction } from "@reduxjs/toolkit";
import store from "../../store.js";

const HEALTH_PATH = "/health";

export const deciderLoadedAction = createAction("deciderLoadedAction");
export const deciderUnreachableAction = createAction("deciderUnreachableAction");

/**
 * Asks the decider for its name and context window.
 * @returns {Promise<void>}
 */
export const loadDecider = async () => {
    try {
        const response = await fetch(HEALTH_PATH);
        if (!response.ok) throw new Error(`health answered with status ${response.status}`);
        const { model, max_length } = await response.json();
        store.dispatch(deciderLoadedAction({ name: model, window: max_length }));
    } catch (cause) {
        console.error(new Error("the decider is unreachable", { cause }));
        store.dispatch(deciderUnreachableAction());
    }
};
