// What the YAML editors have in common: the options, the colours (editor.css, one choice for all editors, kept by this
// browser) and what is coloured. The rules of Ace see a number only at the end of a line and leave text without quotation
// marks plain; these tell the parts of YAML apart as Visual Studio Code does, inside { } and [ ] too.
const KEY = 'omfdm.editorColours';
const COLOURS = {
    dark: { cssClass: 'ace-code-dark', isDark: true, cssText: '' },
    light: { cssClass: 'ace-code-light', isDark: false, cssText: '' },
};
const editors = new Set();
let colours = null;

function chosen() {
    if (!colours) {
        let kept = null;
        try { kept = localStorage.getItem(KEY); } catch { /* private window: nothing is kept */ }
        colours = Object.hasOwn(COLOURS, kept) ? kept : 'dark';
    }
    return colours;
}
function show() {
    for (const editor of editors) editor.setTheme(COLOURS[chosen()]);
    for (const button of document.querySelectorAll('[data-editor-colours]')) button.setAttribute('aria-pressed', button.dataset.editorColours === chosen());
}
export function setEditorColours(name) {
    colours = name;
    try { localStorage.setItem(KEY, name); } catch { /* as above */ }
    show();
}

const NUMBER = String.raw`[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?|0x[\da-fA-F]+|0o[0-7]+|[-+]?\.(?:inf|Inf|INF)|\.(?:nan|NaN|NAN)`;
const CONSTANT = '~|null|Null|NULL|true|True|TRUE|false|False|FALSE|yes|no';
const COLON = String.raw`:(?=\s|$)`;

// block: the state of the rules for a scalar in lines, whose text may be anything up to a comment; flow: within { } or [ ],
// where commas and brackets end it. blockText: the rules of Ace for the text after | and >.
export function yamlRules(blockText) {
    const values = (character, end) => {
        const plain = String.raw`(?:[^\s,\[\]{}#&*!|>'"%@\x60:?-]|[-:?](?=\S))(?:(?!\s#|:(?:\s|$))${character})*`;
        const whole = String.raw`(?=\s*${end}|\s+#)`;
        return [
            { token: 'comment', regex: '#.*$' },
            { token: 'meta.tag', regex: String.raw`(?:"(?:\\.|[^"\\])*"|'(?:''|[^'])*')(?=\s*${COLON})` },
            { token: 'meta.tag', regex: `${plain}(?=${COLON})` },
            { token: 'string.quoted.double', regex: String.raw`"(?:\\.|[^"\\])*"?` },
            { token: 'string.quoted.single', regex: "'(?:''|[^'])*'?" },
            { token: 'storage.type', regex: String.raw`![^\s,\[\]{}]*` },
            { token: 'variable', regex: String.raw`[&*][^\s,\[\]{}]+` },
            { token: 'constant.numeric', regex: `(?:${NUMBER})${whole}` },
            { token: 'constant.language', regex: `(?:${CONSTANT})${whole}` },
            { token: 'string.unquoted', regex: plain },
            { token: 'paren.lparen', regex: String.raw`[\[{]`, push: 'flow' },
        ];
    };
    return {
        start: [
            { token: 'list.markup', regex: String.raw`^(?:---|\.\.\.)(?=\s|$)` },
            { token: 'list.markup', regex: String.raw`[-?](?=\s|$)` },
            ...blockText.start,
            ...values('.', '$'),
        ],
        flow: [
            { token: 'paren.rparen', regex: String.raw`[\]}]`, next: 'pop' },
            ...values(String.raw`[^,\[\]{}]`, String.raw`(?:[,\[\]{}]|$)`),
        ],
        ...blockText.states,
    };
}

// The mode of Ace (folding, indentation, the check of the syntax) with these rules.
function yamlMode({ Mode }) {
    const mode = new Mode(), { TextHighlightRules } = ace.require('ace/mode/text_highlight_rules');
    const { start, mlString, mlStringPre } = new mode.HighlightRules().$rules;
    // | and > are keywords, the lines after them text without quotation marks
    const sign = start.filter(rule => rule.next === 'mlString').map(rule => ({ ...rule, token: 'keyword' }));
    const text = rules => rules.map(rule => ({ ...rule, ...(rule.token === 'string' && { token: 'string.unquoted' }), ...(rule.defaultToken && { defaultToken: 'string.unquoted' }) }));
    const rules = yamlRules({ start: sign, states: { mlString: text(mlString), mlStringPre: text(mlStringPre) } });
    mode.HighlightRules = class extends TextHighlightRules {
        constructor() { super(); this.$rules = rules; this.normalizeRules(); }
    };
    const indent = mode.getNextLineIndent;
    // within nested brackets the state is a list, the innermost first
    mode.getNextLineIndent = (state, line, tab) => indent.call(mode, [state].flat()[0] === 'flow' ? 'start' : state, line, tab);
    return mode;
}

export function createYamlEditor(id) {
    const editor = ace.edit(id);
    editor.setOptions({
        enableBasicAutocompletion: true,
        enableLiveAutocompletion: true,
        enableSnippets: false,  // only the suggestions of this application
        showPrintMargin: false,
        fontSize: '14px',
        tabSize: 2,
        useSoftTabs: true
    });
    ace.config.loadModule(['mode', 'ace/mode/yaml'], module => editor.session.setMode(yamlMode(module)));
    editors.add(editor);
    show();
    return editor;
}
