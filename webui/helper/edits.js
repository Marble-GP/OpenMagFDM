'use strict';
// Changes a YAML text at given paths and leaves the rest as it is, comments included. A small model writes a few values
// correctly much more often than a whole file.
const YAML = require('yaml');
const error = message => Object.assign(Error(message), { code: 'INVALID_INPUT' });
const MAX_EDITS = 100, MAX_LENGTH = 100 * 1024;

// A number that is not changed stays as it is written: 0.1e-3, not 1e-4.
const asWritten = tags => tags.map(tag => ['tag:yaml.org,2002:int', 'tag:yaml.org,2002:float'].includes(tag.tag) ? { ...tag, stringify: (node, ...rest) => node.source ?? tag.stringify(node, ...rest) } : tag);

// 'transient.slides.0.angle_deg' or 'transient.slides[0].angle_deg'
function keysOf(path) {
    if (typeof path !== 'string' || !path.trim() || path.length > 500) throw error('A path names a value, such as mesh.dx');
    const keys = path.trim().replace(/^\$?\.|\.$/g, '').replace(/\[(\d+)\]/g, '.$1').split('.').map(key => key.trim().replace(/^(["'])(.*)\1$/, '$2'));
    if (keys.some(key => !key) || keys.length > 12) throw error(`${path} is no path; write it as materials.iron.mu_r`);
    return keys;
}
const isIndex = key => /^\d+$/.test(key);
// Lists of plain values on one line, as people write colours and points.
function nodeOf(document, value) {
    const node = document.createNode(value);
    YAML.visit(node, { Seq: (_, list) => { if (list.items.every(YAML.isScalar)) list.flow = true; } });
    return node;
}
// The comment behind a value stays when another one takes its place on the line.
function replacing(old, node) {
    const inLine = value => YAML.isScalar(value) || (YAML.isCollection(value) && value.flow);
    if (inLine(old) && inLine(node)) for (const key of ['comment', 'commentBefore', 'spaceBefore']) if (old[key]) node[key] = old[key];
    // Aliases of the old value now stand for the new one.
    if (old?.anchor && !YAML.isAlias(node)) node.anchor = old.anchor;
    return node;
}
function set(document, path, value) {
    const keys = keysOf(path);
    if (!document.contents || !YAML.isCollection(document.contents)) document.contents = document.createNode({});
    let node = document.contents;
    for (const [k, key] of keys.entries()) {
        const last = k === keys.length - 1;
        if (YAML.isSeq(node)) {
            if (!isIndex(key)) throw error(`${path}: ${keys.slice(0, k).join('.')} is a list; ${key} should be a number from 0 to ${node.items.length}`);
            if (Number(key) > node.items.length) throw error(`${path}: ${keys.slice(0, k).join('.')} has ${node.items.length} entries`);
        }
        // The key 1 of a mapping is a number, not the text '1'.
        const own = YAML.isSeq(node) || (isIndex(key) && !node.has(key) && node.has(Number(key))) ? Number(key) : key;
        if (last) { node.set(own, replacing(node.get(own, true), nodeOf(document, value))); return; }
        let next = node.get(own, true);
        if (YAML.isAlias(next)) throw error(`${path}: an alias cannot be changed`);
        // A value that is no list or mapping gives way to one: what the path asks for could not be there otherwise.
        if (!YAML.isCollection(next)) { next = document.createNode(isIndex(keys[k + 1]) ? [] : {}); node.set(own, next); }
        node = next;
    }
}
// edits: [{path, value}]; remove: [path], which must be there; drop: [path], which need not. Numbers in
// all paths count the entries of a list as it was before. Returns the new text.
function applyEdits(text, { edits = [], remove = [], drop = [] } = {}) {
    if (edits.length + remove.length + drop.length > MAX_EDITS) throw error(`At most ${MAX_EDITS} changes at once`);
    const document = YAML.parseDocument(text, { customTags: asWritten });
    if (document.errors.length) throw error(`The YAML to change cannot be read: ${document.errors[0].message.split('\n')[0]}`);
    const targets = edits.map(({ path }) => keysOf(path)), entries = new Map();
    for (const path of [...remove, ...drop]) {
        const names = keysOf(path), keys = names.map(key => isIndex(key) ? Number(key) : key);
        if (!document.hasIn(keys)) { if (remove.includes(path)) throw error(`${path} is not there and cannot be removed`); continue; }
        const list = document.getIn(keys.slice(0, -1), true), at = keys.at(-1);
        if (!YAML.isSeq(list)) document.deleteIn(keys);
        // An entry that is written anew keeps its place; the others go last, as those behind them move up.
        else if (targets.some(target => names.every((key, k) => key === target[k]))) list.set(at, document.createNode(null));
        else entries.set(list, (entries.get(list) ?? new Set()).add(at));
    }
    for (const { path, value } of edits) set(document, path, value);
    for (const [list, places] of entries) for (const at of [...places].sort((a, b) => b - a)) list.delete(at);
    let result;
    try { result = document.toString({ lineWidth: 0, flowCollectionPadding: false }); }
    catch (e) { throw error(`This change is not possible, another place uses what it removes: ${e.message}`); }
    if (Buffer.byteLength(result) > MAX_LENGTH) throw error('The YAML would be larger than 100 KiB');
    return result;
}
module.exports = { applyEdits, keysOf };
