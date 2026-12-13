/** @import { Answer, Question } from "../entity/ConsoleReducer.js" */

const noulAnswer = (_, { noul }) => ({
    value: "",
    confidence: 0,
    probabilities: [{ label: "true", probability: noul }]
});

// the options in the order sent: a parsed response sorts labels that look like numbers first
const choiceAnswer = ({ options }, { choice, confidence, probabilities }) => ({
    value: choice,
    confidence,
    probabilities: options
        .filter(({ label }) => Object.hasOwn(probabilities, label))
        .map(({ label }) => ({ label, probability: probabilities[label] }))
});

const scoreAnswer = (_, { score, confidence, probabilities, legend }) => ({
    value: String(score),
    confidence,
    probabilities: Object.entries(probabilities)
        .map(([level, probability]) => ({ label: legend[level] ?? level, probability }))
});

const ANSWERS = { noul: noulAnswer, choice: choiceAnswer, score: scoreAnswer };

/**
 * @param {Question[]} questions the questions as sent
 * @param {Object} answers the answers of the decider, by question name
 * @returns {Answer[]} one answer per question, in the order of the questions
 */
export const toAnswers = (questions, answers) => questions
    .filter(({ name }) => ANSWERS[answers[name]?.type] !== undefined)
    .map(question => {
        const answer = answers[question.name];
        return { name: question.name, type: answer.type, ...ANSWERS[answer.type](question, answer) };
    });
