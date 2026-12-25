'use strict';
// Changes a YAML text at given paths and leaves the rest as it is, comments included. A small model writes a few values
// correctly much more often than a whole file.
const YAML = require('yaml');
const error = message => Object.assign(Error(message), { code: 'INVALID_INPUT' });
const MAX_EDITS = 100, MAX_LENGTH = 100 * 1024;

// A number that is not changed stays as it is written: 0.1e-3, not 1e-4.
const asWritten = tags => tags.map(tag => ['tag:yaml.org,2002:int', 'tag:yaml.org,2002:float'].includes(tag.tag) ? { ...tag, stringify: (node, ...rest) => node.source ?? tag.stringify(node, ...rest) } : tag);

// 'transient.slides.0.angle_deg' or 'transient.slides[0].angle_deg'; a key in quotation marks may have dots:
// 'materials."steel_1.5".mu_r' or 'materials["steel_1.5"].mu_r'
const QUOTED = /\[\s*(["'])(.*?)\1\s*\]|(?<=^|\.)\s*(["'])(.*?)\3\s*(?=[.[]|$)/g;
function keysOf(path) {
    if (typeof path !== 'string' || !path.trim() || path.length > 500) throw error('A path names a value, such as mesh.dx');
    const quoted = [], marked = path.trim().replace(QUOTED, (_, bracket, inside, mark, plain) => `${bracket ? '.' : ''}\0${quoted.push(inside ?? plain) - 1}\0`);
    const keys = marked.replace(/^\$?\.|\.$/g, '').replace(/\[(\d+)\]/g, '.$1').split('.').map(key => { const [, at] = /^\0(\d+)\0$/.exec(key.trim()) ?? []; return at === undefined ? key.trim() : quoted[at]; });
    if (keys.some(key => !key) || keys.length > 12) throw error(`${path} is no path; write it as materials.iron.mu_r`);
    return keys;
}
const isIndex = key => /^\d+$/.test(key);
// The keys of a path as they are in the document: the key 1 of a mapping may be a number or the text '1'.
function present(document, names) {
    let node = document.contents;
    return names.map(name => {
        const key = isIndex(name) && !(YAML.isMap(node) && node.has(name)) ? Number(name) : name;
        node = YAML.isCollection(node) ? node.get(key, true) : null;
        return key;
    });
}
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
const isObject = value => value !== null && typeof value === 'object' && !Array.isArray(value);
// A mapping goes into the one that is there: a small model names only what it adds, and the rest would be gone unnoticed.
// One of another type has other keys and takes the place of the old one. The value null removes a key, also inside a mapping.
const bare = value => isObject(value) ? Object.fromEntries(Object.entries(value).filter(([, entry]) => entry !== null).map(([name, entry]) => [name, bare(entry)])) : value;
function put(document, node, key, value) {
    const old = node.get(key, true);
    if (YAML.isMap(old) && isObject(value) && Object.keys(value).length && !['type', 'pattern', 'kind'].some(name => name in value && value[name] !== null && old.has(name) && old.get(name) !== value[name])) {
        for (const [name, entry] of Object.entries(value)) {
            const own = isIndex(name) && !old.has(name) && old.has(Number(name)) ? Number(name) : name;
            if (entry === null) old.delete(own); else put(document, old, own, entry);
        }
    } else node.set(key, replacing(old, nodeOf(document, bare(value))));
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
        if (last) { put(document, node, own, value); return; }
        let next = node.get(own, true);
        if (YAML.isAlias(next)) throw error(`${path}: an alias cannot be changed`);
        // A value that is no list or mapping gives way to one: what the path asks for could not be there otherwise.
        if (!YAML.isCollection(next)) { next = document.createNode(isIndex(keys[k + 1]) ? [] : {}); node.set(own, next); }
        node = next;
    }
}
// Which lines of two texts are the same: pairs [i, j] of their numbers, -1 where the other text has none. null: too long.
const MAX_MATCH = 2e7;
function align(a, b) {
    let head = 0, tail = 0;
    while (head < a.length && head < b.length && a[head] === b[head]) head++;
    while (tail < a.length - head && tail < b.length - head && a.at(-1 - tail) === b.at(-1 - tail)) tail++;
    const n = a.length - head - tail, m = b.length - head - tail, width = m + 1, pairs = [];
    if (n * m > MAX_MATCH) return null;
    const common = new Uint16Array((n + 1) * width);
    for (let i = n - 1; i >= 0; i--) for (let j = m - 1; j >= 0; j--)
        common[i * width + j] = a[head + i] === b[head + j] ? common[(i + 1) * width + j + 1] + 1 : Math.max(common[(i + 1) * width + j], common[i * width + j + 1]);
    for (let k = 0; k < head; k++) pairs.push([k, k]);
    for (let i = 0, j = 0; i < n || j < m;) {
        if (i < n && j < m && a[head + i] === b[head + j]) pairs.push([head + i++, head + j++]);
        else if (j === m || (i < n && common[(i + 1) * width + j] >= common[i * width + j + 1])) pairs.push([head + i++, -1]);
        else pairs.push([-1, head + j++]);
    }
    for (let k = tail; k > 0; k--) pairs.push([a.length - k, b.length - k]);
    return pairs;
}
const linesOf = text => text.replace(/\r?\n$/, '').split(/\r?\n/);
// The library writes the whole file anew, with its own spaces. Lines that differ only in those stay as the user wrote them,
// when the result still means the same.
function keepLayout(before, after) {
    const old = before.split(/\r?\n/), made = after.split('\n'), key = line => `${/^\s*/.exec(line)[0].length}:${line.replace(/\s+/g, '')}`;
    const pairs = align(old.map(key), made.map(key));
    if (!pairs) return after;
    const kept = pairs.filter(([, j]) => j >= 0).map(([i, j]) => i >= 0 ? old[i] : made[j]).join('\n');
    const meaning = text => JSON.stringify(YAML.parseDocument(text, { customTags: asWritten }).toJS());
    try { return meaning(kept) === meaning(after) ? kept : after; } catch { return after; }
}
// What a person checks before approving: [{sign: '-', '+', ' ' or '…', text}], the changed lines with `around` lines beside them.
function changes(before, after, around = 2) {
    const old = linesOf(before), made = linesOf(after), pairs = align(old, made);
    if (!pairs) return null;
    const near = new Set();
    pairs.forEach(([i, j], at) => { if (i < 0 || j < 0) for (let k = at - around; k <= at + around; k++) near.add(k); });
    const shown = [];
    pairs.forEach(([i, j], at) => {
        if (near.has(at)) shown.push({ sign: i < 0 ? '+' : j < 0 ? '-' : ' ', text: i < 0 ? made[j] : old[i] });
        else if (shown.length && shown.at(-1).sign !== '…') shown.push({ sign: '…', text: '' });
    });
    if (shown.at(-1)?.sign === '…') shown.pop();
    return shown;
}
// edits: [{path, value}]; remove: [path], which must be there; drop: [path], which need not: absent gets those that are
// not. Numbers in all paths count the entries of a list as it was before. Returns the new text.
function applyEdits(given, { edits = [], remove = [], drop = [], absent = [] } = {}) {
    // The line ends of the file stay as they are; the library would leave some of them inside its comments.
    const windows = /\r\n/.test(given), text = given.replace(/\r\n/g, '\n');
    if (edits.length + remove.length + drop.length > MAX_EDITS) throw error(`At most ${MAX_EDITS} changes at once`);
    const document = YAML.parseDocument(text, { customTags: asWritten });
    if (document.errors.length) throw error(`The YAML to change cannot be read: ${document.errors[0].message.split('\n')[0]}`);
    const targets = edits.map(({ path }) => keysOf(path)), entries = new Map();
    for (const path of [...remove, ...drop]) {
        const names = keysOf(path), keys = present(document, names);
        if (!document.hasIn(keys)) { if (remove.includes(path)) throw error(`${path} is not there and cannot be removed`); absent.push(path); continue; }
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
    result = keepLayout(text, result);
    if (windows) result = result.replace(/\n/g, '\r\n');
    if (Buffer.byteLength(result) > MAX_LENGTH) throw error('The YAML would be larger than 100 KiB');
    return result;
}
module.exports = { applyEdits, changes, keysOf };
