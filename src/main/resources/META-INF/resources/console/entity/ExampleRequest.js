/** @import { Question } from "./ConsoleReducer.js" */

const JAVA_STATE = `Our Java 25 order service dies with java.lang.OutOfMemoryError: Java heap space \
after about two hours under load. The heap dump shows millions of byte[] instances held by a static \
HashMap that we use as a cache and never evict. Production went down for the third time this week.`;

/** @type {Question[]} */
const JAVA_QUESTIONS = [
    {
        name: "urgent",
        type: "noul",
        instructions: "Does this report need attention today?",
        trueDescription: "",
        falseDescription: "",
        options: [],
        levels: []
    },
    {
        name: "cause",
        type: "choice",
        instructions: "What is the most likely root cause?",
        trueDescription: "",
        falseDescription: "",
        options: [
            { label: "memory-leak", description: "objects stay reachable, so the heap grows until it is full" },
            { label: "configuration", description: "the heap or the garbage collector settings are too small for the load" },
            { label: "concurrency", description: "a race condition, a deadlock, or thread starvation" }
        ],
        levels: []
    },
    {
        name: "severity",
        type: "score",
        instructions: "How severe is the impact on production?",
        trueDescription: "",
        falseDescription: "",
        options: [],
        levels: ["cosmetic", "degraded", "outage"]
    }
];

/** The request the console opens with: one sentence and one yes-or-no question. */
export const OPENING_REQUEST = {
    state: "Java is a great programming language.",
    questions: [{
        name: "positive",
        type: "noul",
        instructions: "Is this statement positive?",
        trueDescription: "",
        falseDescription: "",
        options: [],
        levels: []
    }]
};

/** The request loaded on demand: an incident report about a Java service, one question of each type. */
export const JAVA_REQUEST = { state: JAVA_STATE, questions: JAVA_QUESTIONS };
