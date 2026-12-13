import BElement from "../../BElement.js";
import { html } from "lit-html";

const TOKENS = new Intl.NumberFormat("en");

class Decider extends BElement {
    extractState({ console: { decider } }) {
        return decider;
    }
    view() {
        const { status, name, window } = this.state;
        if (status === "unreachable") return html`<p role="alert">The decider is unreachable.</p>`;
        if (status === "unknown") return html`<p role="status">Asking for the decider…</p>`;
        return html`
        <dl>
            <dt>Decider</dt>
            <dd>${name}</dd>
            <dt>Context window</dt>
            <dd>${TOKENS.format(window)} tokens</dd>
        </dl>
        `;
    }
}
customElements.define('b-console-decider', Decider);
