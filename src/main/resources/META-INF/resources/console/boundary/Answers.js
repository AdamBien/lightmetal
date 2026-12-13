import BElement from "../../BElement.js";
import { html, nothing } from "lit-html";

const PERCENT = new Intl.NumberFormat("en", { style: "percent", maximumFractionDigits: 2 });
const VALUE_TERM = { choice: "Chosen option", score: "Score" };

const bar = chosen => ({ label, probability }) => html`
    <li class="${label === chosen ? "chosen" : ""}">
        <label>${label}
            <meter min="0" max="1" value="${probability}"></meter>
        </label>
        <span>${PERCENT.format(probability)}</span>
    </li>
`;

const verdict = ({ type, value, confidence }) => html`
    <dl>
        <dt>${VALUE_TERM[type]}</dt>
        <dd>${value}</dd>
        <dt>Confidence</dt>
        <dd>${PERCENT.format(confidence)}</dd>
    </dl>
`;

const answerView = answer => html`
    <section aria-label="Answer ${answer.name}">
        <div class="heading">
            <h3>${answer.name}</h3>
            <span class="type">${answer.type}</span>
        </div>
        ${answer.type === "noul" ? nothing : verdict(answer)}
        <ul>${answer.probabilities.map(bar(answer.type === "choice" ? answer.value : ""))}</ul>
    </section>
`;

class Answers extends BElement {
    extractState({ console: { pending, answered, answers, inputTokens, latencyMs, rejection, failure } }) {
        return { pending, answered, answers, inputTokens, latencyMs, rejection, failure };
    }
    view() {
        const { pending, answered, answers, inputTokens, latencyMs, rejection, failure } = this.state;
        if (pending) return html`<p role="status">Waiting for the decider…</p>`;
        if (rejection) return html`
            <section aria-label="Rejection">
                <h2>The decider rejected the request</h2>
                <p role="alert">${rejection}</p>
            </section>
        `;
        if (failure) return html`
            <section aria-label="Failure">
                <h2>The decision failed</h2>
                <p role="alert">${failure}</p>
            </section>
        `;
        if (!answered) return html`<p class="placeholder">Answers appear here after a decision.</p>`;
        return html`
        <section aria-label="Answers">
            <h2>Answers</h2>
            ${answers.map(answerView)}
            <p class="usage">${inputTokens} input tokens, ${latencyMs} ms</p>
        </section>
        `;
    }
}
customElements.define('b-console-answers', Answers);
