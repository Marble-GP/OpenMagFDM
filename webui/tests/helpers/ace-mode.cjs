'use strict';
// The YAML mode of the editors (public/js/config/yaml-editor.js) with the real Ace, without a browser: only its
// modules for text are used, which need no document.
const fs = require('node:fs'), path = require('node:path'), vm = require('node:vm');
const {moduleScript} = require('./ui-source.cjs');
const vendor = name => fs.readFileSync(path.join(__dirname, '../../public/vendor/ace', name), 'utf8');

function yamlEditorContext() {
    const context = vm.createContext({console, setTimeout, clearTimeout});
    context.window = context;
    // the last statement of the file starts the whole editor, which asks for a document
    try { vm.runInContext(vendor('ace.js'), context, {filename:'ace.js'}); } catch (error) { if (!context.ace?.require) throw error; }
    vm.runInContext(vendor('mode-yaml.js'), context, {filename:'mode-yaml.js'});
    vm.runInContext(moduleScript('config/yaml-editor.js') + '\nglobalThis.yamlMode = yamlMode;', context, {filename:'yaml-editor.js'});
    return context;
}
// The tokens of each line: [type, text] pairs.
function tokensOf(context, text) {
    context.input = text;
    return JSON.parse(vm.runInContext(`(() => {
        const tokenizer = yamlMode(ace.require('ace/mode/yaml')).getTokenizer();
        let state = 'start';
        return JSON.stringify(input.split('\\n').map(line => {
            const { tokens, state: next } = tokenizer.getLineTokens(line, state);
            state = next;
            return tokens.map(token => [token.type, token.value]);
        }));
    })()`, context));
}
module.exports = {yamlEditorContext, tokensOf};
