import BElement from "../../BElement.js";
import { html } from "lit-html";
import "./Decider.js";
import "./Request.js";
import "./Answers.js";

class Console extends BElement {
    view() {
        return html`
        <b-console-decider></b-console-decider>
        <b-console-request></b-console-request>
        <b-console-answers></b-console-answers>
        `;
    }
}
customElements.define('b-console', Console);
