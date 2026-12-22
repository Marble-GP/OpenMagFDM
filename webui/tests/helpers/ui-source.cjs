'use strict';
// Source access for the WebUI modules (public/js): single declarations and whole modules
// as classic script text, to run them in a vm context with stubbed collaborators.
const fs = require('node:fs'), path = require('node:path');
const {parse} = require('@babel/parser');
const root = path.join(__dirname, '../../public/js');
const files = fs.readdirSync(root, {recursive:true}).map(name => name.replaceAll('\\', '/')).filter(name => name.endsWith('.js')).sort();
const cache = new Map();
function load(file) {
    if (!cache.has(file)) {
        const text = fs.readFileSync(path.join(root, file), 'utf8').replaceAll('\r\n', '\n');
        cache.set(file, {file, text, ast:parse(text, {sourceType:'module'})});
    }
    return cache.get(file);
}
const namesOf = node => node.id ? [node.id.name] : (node.declarations || []).map(d => d.id.name);
// Top-level statements without imports and export keywords. Dynamic imports call
// importModule(path), which the test provides.
function statements(file) {
    const {text, ast} = load(file);
    return ast.program.body.filter(node => node.type !== 'ImportDeclaration').map(node => {
        const inner = node.declaration || node;
        return {file, names:namesOf(inner), text:text.slice(inner.start, inner.end).replace(/\bimport\(/g, 'importModule(')};
    });
}
const moduleScript = file => statements(file).map(s => s.text).join('\n');
// Evaluate modules in a vm context, each in a scope of its own; their exports become globals, where the
// modules after them find their imports.
function evaluate(context, ...names) {
    for (const file of names) {
        const exported = load(file).ast.program.body.filter(node => node.type === 'ExportNamedDeclaration').flatMap(node => namesOf(node.declaration));
        require('node:vm').runInContext(`Object.assign(globalThis, (() => {\n${moduleScript(file)}\nreturn {${exported.join(', ')}};\n})());`, context, {filename:file});
    }
}
function declarations(...names) {
    const all = files.flatMap(statements);
    return names.map(name => {
        const found = all.filter(s => s.names.includes(name));
        if (found.length !== 1) throw Error(`${name}: ${found.length} declarations in public/js`);
        return found[0].text;
    }).join('\n');
}
module.exports = {root, files, load, moduleScript, evaluate, declarations, allText:() => files.map(file => load(file).text).join('\n')};
