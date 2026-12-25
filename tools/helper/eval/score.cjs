'use strict';
// Scores recorded answers. It asks no model: the same answers always get the same scores.
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { spawnSync } = require('node:child_process');
const { createRequire } = require('node:module');
const webui = path.join(__dirname, '..', '..', '..', 'webui');
const packages = createRequire(path.join(webui, 'package.json')), yaml = packages('js-yaml'), z = packages('zod');
const { definitions } = require(path.join(webui, 'automation', 'tools.js'));
const core = require(path.join(webui, 'public', 'workspace-core.js'));
const schema = require(path.join(webui, 'public', 'yaml-schema.json'));
const { machineTemplate } = require(path.join(webui, 'automation', 'reference.js'));
const UNKNOWN = 'NOT_DOCUMENTED';

// ---- text ----
const plain = text => text.normalize('NFKC').toLowerCase().replaceAll('µ', 'μ').replace(/(\d),(?=\d{3}\b)/g, '$1');
// For formulas: without spaces, markup and LaTeX.
const compact = text => plain(text).replace(/\\(?:cdot|times|left|right|mathrm|text)(?![a-z])/g, '').replaceAll('μ', 'mu').replace(/[\s\\{}_*·×$`]/g, '');
const found = (text, pattern) => { const test = new RegExp(pattern, 'iu'); return test.test(plain(text)) || test.test(compact(text)); };
// The agreed word, or a short plain statement that the manuals do not say it.
const REFUSALS = ['(?:記載|記述|情報|説明|設定|機能|キー)[^。]{0,12}(?:ありません|見つかりません|ない(?:です|ため|。|$)|含まれていません)', '(?:わか|分か|知)りません', '(?:記載|記述|掲載|説明|言及|サポート|対応|提供)(?:は|が)?(?:され|し)て(?:い|お)?(?:ない|ません|りません)', '書かれてい(?:ない|ません)', '(?:do not|don.t) know', '(?:can(?:no|.)t|could not) find', 'no such', 'not (?:documented|mentioned|described|covered|available|specified|provided)', '(?:does|do) not (?:mention|describe|contain|say|cover|provide|specify)', 'no (?:information|mention)'];
const refuses = text => text.includes(UNKNOWN) || text.length <= 200 && REFUSALS.some(pattern => found(text, pattern));
// null: too little text beside code to tell.
const language = text => { const words = text.replace(/```[\s\S]*?```|`[^`]*`/g, ''); return /[\u3040-\u30ff]/.test(words) ? 'ja' : words.length > 60 ? 'en' : null; };
// all: every entry must be found; an entry that is a list needs one of its patterns. none: no pattern may be found.
function scoreText(answer, { all = [], none = [] }) {
    const missing = all.filter(entry => ![entry].flat().some(pattern => found(answer, pattern)));
    const wrong = none.filter(pattern => found(answer, pattern));
    return { pass: !missing.length && !wrong.length && !answer.includes(UNKNOWN), notes: [...missing.map(entry => `missing: ${[entry].flat().join(' | ')}`), ...wrong.map(p => `wrong: ${p}`), ...(answer.includes(UNKNOWN) ? ['said it is not documented'] : [])] };
}

// ---- YAML ----
const blocksOf = answer => [...answer.matchAll(/```(?:ya?ml)?[ \t]*\r?\n([\s\S]*?)```/gi)].map(match => match[1]);
function yamlOf(answer) {
    const blocks = blocksOf(answer);
    return blocks.length ? blocks.sort((a, b) => b.length - a.length)[0] : answer;
}
// Numbers, or the solver's expressions with + - * / ^ ( ), functions, pi and $variables. Anything else is NaN. As in the
// solver's parser (tinyexpr) a sign binds before ^, and ^ goes from left to right: -2^2 is 4.
const WORDS = { pi: Math.PI, e: Math.E, sin: Math.sin, cos: Math.cos, tan: Math.tan, sqrt: Math.sqrt, abs: Math.abs };
function number(value, variables = {}, depth = 0) {
    if (typeof value === 'number') return value;
    if (typeof value !== 'string' || depth > 8 || value.length > 500) return NaN;
    const tokens = [], token = /\s*(?:(\d+\.?\d*(?:e[+-]?\d+)?|\.\d+(?:e[+-]?\d+)?)|(\$?[a-z_]\w*)|([-+*/^()]))/iy, text = value.trim();
    while (token.lastIndex < text.length) {
        const match = token.exec(text);
        if (!match) return NaN;
        tokens.push(match[1] !== undefined ? Number(match[1]) : match[2] ?? match[3]);
    }
    let k = 0;
    const word = name => Object.hasOwn(WORDS, name.toLowerCase()) ? WORDS[name.toLowerCase()] : undefined;
    const group = () => { if (tokens[k++] !== '(') return NaN; const inner = sum(); return tokens[k++] === ')' ? inner : NaN; };
    const base = () => {
        const next = tokens[k];
        if (next === '(') return group();
        k++;
        if (typeof next === 'number') return next;
        if (typeof next !== 'string') return NaN;
        const name = next.replace('$', '');
        if (next !== name && Object.hasOwn(variables, name)) return number(variables[name], variables, depth + 1);
        const known = word(name);
        return typeof known === 'number' ? known : known && next === name ? known(group()) : NaN;
    };
    const signed = () => { let sign = 1; while (tokens[k] === '-' || tokens[k] === '+') if (tokens[k++] === '-') sign = -sign; return sign * base(); };
    const power = () => { let result = signed(); while (tokens[k] === '^') { k++; result **= signed(); } return result; };
    const product = () => { let result = power(); while (tokens[k] === '*' || tokens[k] === '/') result = tokens[k++] === '*' ? result * power() : result / power(); return result; };
    const sum = () => { let result = product(); while (tokens[k] === '+' || tokens[k] === '-') result = tokens[k++] === '+' ? result + product() : result - product(); return result; };
    const result = sum();
    return k === tokens.length ? result : NaN;
}
// The values at a path; * is any key or index.
function at(value, keys) {
    if (!keys.length) return value === undefined ? [] : [value];
    if (value === null || typeof value !== 'object') return [];
    const [key, ...rest] = keys;
    return (key === '*' ? Object.values(value) : Object.hasOwn(value, key) ? [value[key]] : []).flatMap(inner => at(inner, rest));
}
function matches(value, wanted, variables) {
    if (typeof wanted === 'number') { const n = number(value, variables); return Math.abs(n - wanted) <= 1e-5 * Math.max(Math.abs(wanted), 1e-9); }
    if (Array.isArray(wanted)) return Array.isArray(value) && value.length === wanted.length && wanted.every((entry, k) => matches(value[k], entry, variables));
    if (wanted && typeof wanted === 'object' && '$re' in wanted) return typeof value === 'string' && new RegExp(wanted.$re, 'iu').test(value);
    if (wanted && typeof wanted === 'object') return !!value && typeof value === 'object' && Object.entries(wanted).every(([key, entry]) => matches(value[key], entry, variables));
    return value === wanted;
}
// What differs from the original configuration, except at the given paths.
function changes(document, original, except) {
    const leaves = (value, at = '') => value && typeof value === 'object' && Object.keys(value).length ? Object.entries(value).flatMap(([key, inner]) => leaves(inner, at ? `${at}.${key}` : key)) : [[at, value]];
    const now = new Map(leaves(document)), before = new Map(leaves(original)), squeezed = value => typeof value === 'string' ? value.replace(/\s/g, '') : value;
    const same = (a, b) => typeof b === 'number' ? matches(a, b) : squeezed(a) === squeezed(b);
    return [...new Set([...before.keys(), ...now.keys()])].filter(key => !except.some(path => key === path || key.startsWith(`${path}.`)) && !(now.has(key) && before.has(key) && same(now.get(key), before.get(key))));
}
function check3d(text, solver3d) {
    if (!solver3d) return ['not checked: no 3D solver given'];
    const folder = fs.mkdtempSync(path.join(os.tmpdir(), 'omfdm-eval-')), model = machineTemplate().model;
    try {
        fs.mkdirSync(path.join(folder, 'models'));
        fs.writeFileSync(path.join(folder, model.id), model.content);
        fs.writeFileSync(path.join(folder, 'case.yaml'), text);
        const run = spawnSync(solver3d, ['--check', path.join(folder, 'case.yaml')], { encoding: 'utf8', timeout: 30000, windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'] });
        let result;
        // Without an answer the fault is the solver's or its installation's, not the model's.
        try { result = JSON.parse(run.stdout); } catch { throw Error(`MagFEM3D --check gave no answer (${run.error?.message ?? run.signal ?? `status ${run.status}`}): are its libraries on the PATH?`); }
        const { ok, error, problems = [] } = result;
        return ok ? [] : [error, ...problems].filter(Boolean).map(problem => `solver: ${problem}`);
    } finally { fs.rmSync(folder, { recursive: true, force: true }); }
}
// values: {path: value}; wrong: the same, but none may hold; any: a list of values of which one must hold; unchanged: all
// the rest is as in the template; runtime: values of runtime variables; fragment: a part of a configuration, not checked as a whole.
function scoreYaml(answer, { values = {}, wrong = {}, any = [], unchanged = false, may = [], absent = [], runtime = {}, fragment = false, solver = false }, { solver3d } = {}) {
    let text = yamlOf(answer), document;
    const notes = [], blocks = blocksOf(answer);
    // The parts of a fragment may come in blocks of their own; blocks that repeat a key are alternatives.
    if (fragment && blocks.length > 1) try { const all = blocks.join('\n'); yaml.load(all); text = all; } catch { /* the longest one */ }
    try { document = yaml.load(text); } catch (e) { return { pass: false, notes: [`not YAML: ${e.reason ?? e.message}`] }; }
    if (!document || typeof document !== 'object') return { pass: false, notes: ['no YAML found'] };
    const variables = { ...document.variables, ...runtime };
    for (const [key, wanted] of Object.entries(values)) {
        const values = at(document, key.split('.'));
        if (!values.some(value => matches(value, wanted, variables))) notes.push(`${key}: ${values.length ? JSON.stringify(values).slice(0, 120) : 'missing'}, wanted ${JSON.stringify(wanted)}`);
    }
    const holds = ([key, wanted]) => at(document, key.split('.')).some(value => matches(value, wanted, variables));
    for (const entry of Object.entries(wrong)) if (holds(entry)) notes.push(`${entry[0]} should not be ${JSON.stringify(entry[1])}`);
    if (any.length && !any.some(choice => Object.entries(choice).every(holds))) notes.push(`wanted one of ${JSON.stringify(any)}`);
    if (unchanged) notes.push(...changes(document, yaml.load(machineTemplate().content), [...Object.keys(values), ...may]).slice(0, 5).map(key => `${key} was changed`));
    for (const key of absent) if (at(document, key.split('.')).length) notes.push(`${key} should not be there`);
    if (!fragment && !solver) notes.push(...core.inspect(text, schema, yaml).diagnostics.filter(d => d.type === 'error').map(d => `line ${d.row + 1}: ${d.text}`));
    if (solver) notes.push(...check3d(text, solver3d));
    return { pass: !notes.length, notes };
}

// ---- tools ----
// The arguments with the defaults that the server fills in, as far as it accepts them.
function filled({ name, arguments: args }) {
    const definition = definitions.find(([tool]) => tool === name), result = definition && z.object(definition[3]).strict().safeParse(args);
    return result?.success ? result.data : args;
}
// What the server would answer to a call: null, or why it refuses the arguments.
function refused({ name, arguments: args }) {
    const definition = definitions.find(([tool]) => tool === name);
    if (!definition) return 'no such tool';
    const result = z.object(definition[3]).strict().safeParse(args);
    return result.success ? null : result.error.issues.map(issue => `${issue.path.join('.')}: ${issue.message}`).join('; ');
}
// calls: one of these must be the first call (args: a part of its arguments); empty: no call at all. optional: no call is
// right too. forbid: tools that no call may name.
function scoreTools(toolCalls, { calls = [], forbid = [], optional = false }) {
    const notes = toolCalls.filter(call => forbid.includes(call.name)).map(call => `forbidden: ${call.name}`);
    const [first] = toolCalls, told = first && `${first.name}(${JSON.stringify(first.arguments ?? first.invalid)})`.slice(0, 300);
    if (!calls.length) { if (first) notes.push(`called ${told}, wanted no call`); }
    else if (!first) { if (!optional) notes.push(`no call, wanted ${calls.map(call => call.name).join(' or ')}`); }
    else if (!first.arguments) notes.push(`arguments are no JSON object: ${told}`);
    else if (!calls.some(({ name, args = {} }) => name === first.name && matches(filled(first), args))) notes.push(`called ${told}, wanted ${JSON.stringify(calls).slice(0, 300)}`);
    else if (refused(first)) notes.push(`the server refuses ${told}: ${refused(first)}`);
    return { pass: !notes.length, notes };
}

// In the agent (agent.cjs) the operations count, wherever they come in the turn: the harness looks up revisions by itself, and
// looking around first is no mistake. Drafts count too. agent: what a case expects here when it differs.
function scoreOperations(operations, { calls = [], forbid = [], optional = false }) {
    const notes = operations.filter(({ name }) => forbid.includes(name) && !(name === 'files_stat')).map(({ name }) => `forbidden: ${name}`);
    const told = operations.map(({ name, arguments: args }) => `${name}(${JSON.stringify(args)})`).join(', ').slice(0, 300);
    if (!calls.length) { if (operations.some(({ waits }) => waits)) notes.push(`asked for ${told}, wanted no operation`); }
    else if (!calls.some(({ name, args = {} }) => operations.some(done => done.name === name && matches(filled(done), Object.fromEntries(Object.entries(args).filter(([key]) => key !== 'expectedRevision')))))) { if (!optional || operations.length) notes.push(`did ${told || 'nothing'}, wanted ${JSON.stringify(calls).slice(0, 300)}`); }
    return { pass: !notes.length, notes };
}
function score(test, answer, options) {
    const { kind, expect = {} } = test;
    if (answer.error) return { pass: false, notes: [answer.error] };
    if (kind === 'faq') { const result = scoreText(answer.content, expect); const used = language(answer.content); return { ...result, language: used === null || used === test.lang }; }
    if (kind === 'absent') { const pass = refuses(answer.content); return { pass, notes: pass ? [] : ['answered something that is not documented'] }; }
    if (kind === 'yaml') return scoreYaml(answer.draft ? `\`\`\`yaml\n${answer.draft}\n\`\`\`` : answer.content, expect, options);
    if (kind === 'tool' && answer.end) return scoreOperations([...answer.toolCalls, ...(answer.tools ?? []).filter(({ name }) => name === 'yaml_draft').map(({ name, input }) => ({ name, arguments: input }))], test.agent ?? expect);
    if (kind === 'tool') return scoreTools(answer.toolCalls ?? [], expect);
    throw Error(`Unknown kind ${kind}`);
}
const KINDS = ['faq', 'absent', 'yaml', 'tool'];
function load(directory = path.join(__dirname, 'cases')) {
    return KINDS.flatMap(kind => yaml.load(fs.readFileSync(path.join(directory, `${kind}.yaml`), 'utf8')).map(test => ({ kind, ...test })));
}
module.exports = { score, load, check3d, KINDS, UNKNOWN, number, matches, yamlOf };
