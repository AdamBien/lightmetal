import BElement from "../../BElement.js";
import { html, nothing } from "lit-html";
import {
    levelAdded, levelChanged, levelRemoved,
    optionAdded, optionChanged, optionRemoved,
    exampleLoaded, questionAdded, questionChanged, questionRemoved, questionTypeChanged,
    stateChanged
} from "../control/RequestEditing.js";
import { copyRequest, submitRequest } from "../control/Submission.js";

const submit = event => {
    event.preventDefault();
    submitRequest();
};

const noulFields = ({ trueDescription, falseDescription }, question) => html`
    <label>Description of true
        <input type="text" name="trueDescription" autocomplete="off" .value="${trueDescription}"
            @input="${({ target: { name, value } }) => questionChanged(question, name, value)}">
    </label>
    <label>Description of false
        <input type="text" name="falseDescription" autocomplete="off" .value="${falseDescription}"
            @input="${({ target: { name, value } }) => questionChanged(question, name, value)}">
    </label>
`;

const choiceFields = ({ options }, question) => html`
    ${options.map(({ label, description }, option) => html`
    <fieldset class="option">
        <legend>Option ${option + 1}</legend>
        <label>Label
            <input type="text" name="label" autocomplete="off" .value="${label}"
                @input="${({ target: { name, value } }) => optionChanged(question, option, name, value)}">
        </label>
        <label>Description
            <input type="text" name="description" autocomplete="off" .value="${description}"
                @input="${({ target: { name, value } }) => optionChanged(question, option, name, value)}">
        </label>
        <button type="button" class="quiet" @click="${_ => optionRemoved(question, option)}">Remove option ${option + 1}</button>
    </fieldset>
    `)}
    <button type="button" class="small" @click="${_ => optionAdded(question)}">Add option</button>
`;

const scoreFields = ({ levels }, question) => html`
    ${levels.map((label, level) => html`
    <div class="level">
        <label>Level ${level + 1}
            <input type="text" name="level" autocomplete="off" .value="${label}"
                @input="${({ target: { value } }) => levelChanged(question, level, value)}">
        </label>
        <button type="button" class="quiet" @click="${_ => levelRemoved(question, level)}">Remove level ${level + 1}</button>
    </div>
    `)}
    <button type="button" class="small" @click="${_ => levelAdded(question)}">Add level</button>
`;

const TYPE_FIELDS = { noul: noulFields, choice: choiceFields, score: scoreFields };

const questionFields = (question, position) => html`
    <fieldset class="question">
        <legend>Question ${position + 1}</legend>
        <div class="pair">
        <label>Name
            <input type="text" name="name" autocomplete="off" .value="${question.name}"
                @input="${({ target: { name, value } }) => questionChanged(position, name, value)}">
        </label>
        <label>Type
            <select name="type" .value="${question.type}"
                @change="${({ target: { value } }) => questionTypeChanged(position, value)}">
                <option>noul</option>
                <option>choice</option>
                <option>score</option>
            </select>
        </label>
        </div>
        <label>Instructions
            <textarea name="instructions" rows="2" .value="${question.instructions}"
                @input="${({ target: { name, value } }) => questionChanged(position, name, value)}"></textarea>
        </label>
        ${TYPE_FIELDS[question.type](question, position)}
        <button type="button" class="quiet remove" @click="${_ => questionRemoved(position)}">Remove question ${position + 1}</button>
    </fieldset>
`;

class Request extends BElement {
    extractState({ console: { state, questions, pending, refusal, copied } }) {
        return { state, questions, pending, refusal, copied };
    }
    view() {
        const { state, questions, pending, refusal, copied } = this.state;
        return html`
        <form @submit="${submit}">
            <div class="heading">
                <h2>Request</h2>
                <button type="button" class="quiet" ?disabled="${pending}" @click="${exampleLoaded}">Load the Java example</button>
            </div>
            <label>State
                <textarea name="state" rows="6" .value="${state}"
                    @input="${({ target: { value } }) => stateChanged(value)}"></textarea>
            </label>
            ${questions.map(questionFields)}
            <button type="button" class="small" @click="${questionAdded}">Add question</button>
            <div class="actions">
                <button type="submit" ?disabled="${pending}">Decide</button>
                <button type="button" @click="${copyRequest}">Copy as curl</button>
            </div>
            ${refusal ? html`<p role="alert">${refusal}</p>` : nothing}
            ${copied ? html`<p role="status">The request is on the clipboard.</p>` : nothing}
        </form>
        `;
    }
}
customElements.define('b-console-request', Request);
