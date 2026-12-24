// The YAML editors: what is coloured (the rules run in the real Ace), and the choice between dark and light.
const {test} = require('node:test'), assert = require('node:assert/strict'), fs = require('node:fs'), path = require('node:path'), vm = require('node:vm');
const {yamlEditorContext, tokensOf} = require('./helpers/ace-mode.cjs');
const read = name => fs.readFileSync(path.join(__dirname, '../public', name), 'utf8').replaceAll('\r\n', '\n');
const run = (context, code) => vm.runInContext(code, context);
// 'type:text' for each part that has a colour of its own, without the spaces around it
const parts = text => tokensOf(yamlEditorContext(), text).map(line => line.filter(([type, value]) => value.trim() && !/^(text|indent|paren|list)/.test(type)).map(([type, value]) => `${type}:${value.trim()}`));

test('numbers, constants and text are told apart in { } and [ ] as on a line of their own', () => {
    assert.deepEqual(parts('mesh: { dx: 0.5e-3, dy: -5, on: true, by: polar }  # mm\ndx: 1.0'), [
        ['meta.tag:mesh', 'meta.tag:dx', 'constant.numeric:0.5e-3', 'meta.tag:dy', 'constant.numeric:-5', 'meta.tag:on', 'constant.language:true', 'meta.tag:by', 'string.unquoted:polar', 'comment:# mm'],
        ['meta.tag:dx', 'constant.numeric:1.0']]);
    assert.deepEqual(parts('rgb: [255, 0x1F,\n  a b, "c", \'d\']\nn: 3'), [
        ['meta.tag:rgb', 'constant.numeric:255', 'constant.numeric:0x1F'],
        ['string.unquoted:a b', 'string.quoted.double:"c"', "string.quoted.single:'d'"], ['meta.tag:n', 'constant.numeric:3']]);
});
test('a value is text as a whole: formulas, addresses, times, numbers within words', () => {
    for (const value of ['$J_peak*sin(2*pi*($step+1)/$N_step)', 'atan2(1, 2) + 3', 'http://host:80/a#b', '12:30', '-$x', '1 2', '0.2 mm', 'trueish'])
        assert.deepEqual(parts(`jz: ${value} # note`), [['meta.tag:jz', `string.unquoted:${value}`, 'comment:# note']], value);
});
test('names with spaces, signs, quotation marks or other scripts are names', () => {
    for (const name of ['air gap', 'key_with-dash.dot', '日本語', '"quoted: name"', "'it''s'"]) assert.deepEqual(parts(`  - ${name}: 1`), [[`meta.tag:${name}`, 'constant.numeric:1']], name);
    assert.deepEqual(parts('# a: 1\nx # y: 2'), [['comment:# a: 1'], ['string.unquoted:x', 'comment:# y: 2']]);
});
test('the lines after | and > are text until the indentation ends', () => {
    assert.deepEqual(parts('a: |\n  b: 1\n  # c\nd: 2'), [['meta.tag:a', 'keyword:|'], ['string.unquoted:b: 1'], ['string.unquoted:# c'], ['meta.tag:d', 'constant.numeric:2']]);
});
test('no character of the shipped files is lost, and a line that is not finished does no harm', () => {
    const context = yamlEditorContext();
    for (const text of [read('../../sample_config.yaml'), read('../../general_materials.yaml'), 'a: { b: [1, "x\nc: }\n]]\n- {\n? x\n&a *b !c\n"'])
        assert.equal(tokensOf(context, text).map(line => line.map(token => token[1]).join('')).join('\n'), text);
});
test('a new line after an open bracket is indented', () => {
    const context = yamlEditorContext();
    const next = (state, line) => run(context, `yamlMode(ace.require('ace/mode/yaml')).getNextLineIndent(${JSON.stringify(state)}, ${JSON.stringify(line)}, '  ')`);
    assert.equal(next('flow', '  mesh: {'), '    ');
    assert.equal(next(['flow', 'flow'], '  a: {'), '    ', 'nested brackets');
    assert.equal(next('start', '  mesh: 1'), '  ');
});

function editors(kept, buttons = [], store = {}) {
    if (kept !== undefined) store['omfdm.editorColours'] = kept;
    const made = [];
    const context = Object.assign(yamlEditorContext(), {
        localStorage: { getItem: key => store[key] ?? null, setItem: (key, value) => { store[key] = value; } },
        document: { querySelectorAll: () => buttons },
        edit: () => { const editor = { setOptions() {}, setTheme(theme) { this.theme = theme.cssClass; }, session: { setMode(mode) { editor.mode = mode; } } }; made.push(editor); return editor; },
    });
    run(context, "ace.edit = edit; ace.config = { loadModule: (name, done) => done(ace.require('ace/mode/yaml')) };");
    return { context, made, store };
}
test('the editors have one choice of colours, which the browser keeps', () => {
    const buttons = ['dark', 'light'].map(name => ({ dataset: { editorColours: name }, setAttribute(key, value) { this[key] = value; } }));
    const { context, made, store } = editors(undefined, buttons);
    run(context, "createYamlEditor('one')");
    assert.equal(made[0].theme, 'ace-code-dark');
    run(context, "setEditorColours('light'); createYamlEditor('two')");
    assert.deepEqual(made.map(editor => editor.theme), ['ace-code-light', 'ace-code-light']);
    assert.deepEqual(buttons.map(button => button['aria-pressed']), [false, true]);
    assert.equal(store['omfdm.editorColours'], 'light');
    assert.ok(made.every(editor => editor.mode.getTokenizer()));
    for (const [kept, expected] of [['light', 'light'], ['solarized', 'dark'], ['toString', 'dark']]) {
        const other = editors(kept);
        run(other.context, "createYamlEditor('one')");
        assert.equal(other.made[0].theme, `ace-code-${expected}`, kept);
    }
});

const light = hex => {
    const digits = hex.length < 6 ? [...hex.slice(1, 4)].map(x => x + x).join('') : hex.slice(1, 7);
    const [r, g, b] = digits.match(/../g).map(x => parseInt(x, 16) / 255).map(x => x <= .04045 ? x / 12.92 : ((x + .055) / 1.055) ** 2.4);
    return .2126 * r + .7152 * g + .0722 * b;
};
const contrast = (a, b) => { const [low, high] = [light(a), light(b)].sort((x, y) => x - y); return (high + .05) / (low + .05); };
const variables = (css, selector) => Object.fromEntries([...css.slice(css.indexOf(`${selector} {`)).split('}')[0].matchAll(/(--[\w-]+):([^;]+);/g)].map(match => [match[1], match[2]]));

test('every text colour can be read on its ground, in the editors and on the pages', () => {
    const css = read('editor.css'), dark = variables(css, '.ace-code-dark'), bright = variables(css, '.ace-code-light');
    assert.deepEqual(Object.keys(dark), Object.keys(bright));
    for (const theme of [dark, bright]) for (const name of ['text', 'key', 'string', 'quoted', 'value', 'constant', 'comment', 'variable', 'keyword', 'number'])
        assert.ok(contrast(theme[`--code-${name}`], theme['--code-back']) >= 4.5, `${name} ${theme[`--code-${name}`]} on ${theme['--code-back']}`);
    const theme = variables(read('theme.css'), ':root');
    for (const [text, ...grounds] of [['ink', 'surface', 'quiet', 'raised', 'canvas'], ['muted', 'surface', 'quiet', 'raised', 'canvas'], ['button-ink', 'raised', 'button-hover'], ['accent-strong', 'surface', 'accent-soft'], ['bad', 'surface', 'bad-soft', 'bad-hover'], ['warn', 'warn-soft'], ['good', 'good-soft']])
        for (const ground of grounds) assert.ok(contrast(theme[`--${text}`], theme[`--${ground}`]) >= 4.5, `${text} on ${ground}: ${contrast(theme[`--${text}`], theme[`--${ground}`]).toFixed(2)}`);
});
