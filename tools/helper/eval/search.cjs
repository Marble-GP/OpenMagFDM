'use strict';
// Measures the search of webui/helper/retrieval.js: how often the section that answers a question is among the first.
//   node tools/helper/eval/search.cjs [--files DIR] [--cases] [--misses] [--no-notes]
// Without --files the words alone search. --cases: the faq cases (for measuring only), else search.yaml (for tuning).
const fs = require('node:fs');
const path = require('node:path');
const { createRequire } = require('node:module');
const { load: loadCases } = require('./score.cjs');
const list = require('../../../webui/helper/catalog.json');
const root = path.join(__dirname, '..', '..', '..'), webui = path.join(root, 'webui');
const yaml = createRequire(path.join(webui, 'package.json'))('js-yaml');
const { Retrieval, load, notesOf } = require(path.join(webui, 'helper', 'retrieval.js'));
const { ChatProvider } = require(path.join(webui, 'helper', 'provider.js'));
const { start } = require(path.join(webui, 'helper', 'runtime.js'));
const { installed } = require(path.join(webui, 'helper', 'models.js'));

// The search with the embedding model of DIR: {retrieval, stop}.
async function open(files, { notes = true, weights, folder = path.join(root, 'docs') } = {}) {
    const passages = await load(folder), options = { notes: notes ? notesOf() : [], weights };
    if (!files) return { retrieval: new Retrieval(passages, options), stop: async () => {} };
    const entry = list.models['embeddinggemma-2'], model = await installed(path.join(files, 'gguf'), entry);
    if (!model) throw Error(`embeddinggemma-2 is not in ${files}; get it with tools/helper/fetch.cjs`);
    const executable = path.join(files, 'runtime', list.runtime.version, process.platform === 'win32' ? 'llama-server.exe' : 'llama-server');
    const server = await start({ executable, model, context: 4096, embedding: true });
    try {
        const provider = new ChatProvider(server), retrieval = new Retrieval(passages, { ...options, embed: (input, signal) => provider.embed(input, signal) });
        await retrieval.prepare({ cache: path.join(files, 'cache', 'manual-vectors.json'), model: entry.sha256 });
        return { retrieval, stop: server.stop };
    } catch (e) { await server.stop(); throw e; }
}
const questions = cases => cases
    ? loadCases().filter(test => test.kind === 'faq').map(test => ({ question: test.question, sections: [test.source, ...(test.also ?? [])].map(({ doc, section }) => `${doc.replace('.md', '')} / ${section}`) }))
    : yaml.load(fs.readFileSync(path.join(__dirname, 'search.yaml'), 'utf8')).map(line => { const [question, ...sections] = line.split(' | '); return { question, sections }; });
// The different sections in the order of their first passage; a subsection counts for its parents too.
function rankOf(found, sections) {
    const seen = [];
    for (const { document, path: names } of found) if (!seen.some(s => s.key === `${document}/${names.join('/')}`)) seen.push({ key: `${document}/${names.join('/')}`, names: names.map(name => `${document.replace('.md', '')} / ${name}`) });
    const at = seen.findIndex(({ names }) => names.some(name => sections.includes(name)));
    return at < 0 ? Infinity : at + 1;
}
async function main() {
    const args = process.argv.slice(2), flag = name => args.includes(name), files = args[args.indexOf('--files') + 1 || args.length];
    const { retrieval, stop } = await open(files, { notes: !flag('--no-notes') });
    try {
        const all = questions(flag('--cases'));
        const known = new Set(retrieval.passages.flatMap(p => p.path.map(name => `${p.document.replace('.md', '')} / ${name}`)));
        for (const { sections } of all) for (const section of sections) if (!known.has(section)) throw Error(`There is no section "${section}"`);
        for (const [name, weights] of Object.entries(retrieval.vectors ? { words: { words: 1, meaning: 0 }, 'meaning (used)': { words: 0, meaning: 1 }, 'meaning, a quarter words': { words: 0.25, meaning: 1 } } : { words: { words: 1, meaning: 0 } })) {
            retrieval.weights = weights;
            const ranks = [];
            for (const { question, sections } of all) ranks.push(rankOf(await retrieval.search(question, { limit: 40 }), sections));
            const within = n => `${ranks.filter(rank => rank <= n).length}/${all.length}`;
            console.log(`${name}: first ${within(1)}, first 3 ${within(3)}, first 5 ${within(5)}`);
            if (flag('--misses')) all.forEach(({ question, sections }, i) => { if (ranks[i] > 3) console.log(`   ${ranks[i]}  ${question}  [${sections.join(' | ')}]`); });
        }
    } finally { await stop(); }
}
if (require.main === module) main().catch(e => { console.error(e.message); process.exitCode = 1; });
module.exports = { open, questions, rankOf };
