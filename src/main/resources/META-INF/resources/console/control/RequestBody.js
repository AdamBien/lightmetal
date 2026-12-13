/** @import { Question } from "../entity/ConsoleReducer.js" */

const DECISION_PATH = "/v1/systemone";

/**
 * JSON.stringify sorts keys that look like numbers first; the decider answers in the
 * order of the request, so the object text is assembled entry by entry.
 * @param {[string, string][]} entries key and its JSON text
 * @returns {string}
 */
const jsonObject = entries =>
    `{${entries.map(([key, json]) => `${JSON.stringify(key)}:${json}`).join(",")}}`;

const noulCriteria = ({ trueDescription, falseDescription }) => {
    const descriptions = [["true", trueDescription], ["false", falseDescription]]
        .filter(([, description]) => description !== "")
        .map(([value, description]) => [value, JSON.stringify(description)]);
    return descriptions.length === 0 ? [] : [["criteria", jsonObject(descriptions)]];
};

const choiceCriteria = ({ options }) =>
    [["criteria", jsonObject(options.map(({ label, description }) => [label, JSON.stringify(description)]))]];

const scoreCriteria = ({ levels }) => [["criteria", JSON.stringify(levels)]];

const CRITERIA = { noul: noulCriteria, choice: choiceCriteria, score: scoreCriteria };

const questionJson = question => jsonObject([
    ["type", JSON.stringify(question.type)],
    ["instructions", JSON.stringify(question.instructions)],
    ...CRITERIA[question.type](question)
]);

/**
 * @param {Question[]} questions
 * @returns {string} what keeps the questions from a request, empty when nothing does
 */
export const nameProblem = questions => {
    const names = questions.map(({ name }) => name);
    const unnamed = names.findIndex(name => name.trim() === "");
    if (unnamed !== -1) return `Question ${unnamed + 1} has no name.`;
    const repeated = names.find((name, position) => names.indexOf(name) !== position);
    return repeated === undefined ? "" : `The name "${repeated}" is used by more than one question.`;
};

/**
 * @param {string} state
 * @param {Question[]} questions
 * @returns {string} the request in the Strands Decider shape
 */
export const requestBody = (state, questions) => jsonObject([
    ["state", JSON.stringify(state)],
    ["questions", jsonObject(questions.map(question => [question.name, questionJson(question)]))]
]);

/**
 * @param {string} origin the address the console was opened from
 * @returns {string} the address of the decision resource
 */
export const decisionAddress = (origin = "") => `${origin}${DECISION_PATH}`;

/**
 * @param {string} origin the address the console was opened from
 * @param {string} body
 * @returns {string} a curl command that sends the body to the decider
 */
export const curlCommand = (origin, body) =>
    `curl -s ${decisionAddress(origin)} -H 'content-type: application/json' -d '${body.replaceAll("'", "'\\''")}'`;
