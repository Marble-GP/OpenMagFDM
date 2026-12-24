'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const yaml = require('js-yaml');
const { Retrieval, load, passagesOf, wordsOf, notesOf, contextOf } = require('../helper/retrieval');
const { headings } = require('../automation/reference');
const root = path.join(__dirname, '..', '..'), docs = path.join(root, 'docs');
// Texts with a common word are near each other: enough to follow the way of the vectors.
const TOPICS = ['magnet', 'server', 'mesh'];
const embed = async texts => texts.map(text => [...TOPICS.map(word => text.toLowerCase().split(word).length - 1), 0.01]);
const sample = ['# Manual', 'Intro.', '## Parts', 'About the magnet.', '### Inner', '- one', '  more', '- two', '', '```yaml', '# no heading', 'a: 1', '', 'b: 2', '```', '## Server', 'Start the server.'].join('\r\n');

test('Passages: the own text of each heading, code and list items in one piece, none of it lost', () => {
    const passages = passagesOf('M.md', sample, 20);
    assert.deepEqual(passages.map(p => [p.section, p.path.join('/')]), [['Manual', 'Manual'], ['Parts', 'Parts'], ['Inner', 'Parts/Inner'], ['Inner', 'Parts/Inner'], ['Server', 'Server']]);
    assert.equal(passages[2].text, '- one\n  more\n\n- two');
    assert.match(passages[3].text, /^```yaml\n# no heading\na: 1\n\nb: 2\n```$/);
    for (const name of fs.readdirSync(docs).filter(name => name.endsWith('.md'))) {
        const text = fs.readFileSync(path.join(docs, name), 'utf8').replace(/\r\n/g, '\n'), titles = new Set(headings(text).map(h => h.start));
        let at = 0;
        const plain = text.split('\n').filter(line => { const start = at; at += line.length + 1; return !titles.has(start); }).join('').replace(/\s/g, '');
        assert.equal(passagesOf(name, text).map(p => p.text).join('').replace(/\s/g, ''), plain, name);
    }
});
test('Words: keys whole and in parts, Japanese in pairs', () => {
    assert.deepEqual(wordsOf('max_nodes 磁束密度'), ['max_nodes', 'max', 'nodes', 'node', '磁束', '束密', '密度']);
});
test('Search by words without an embedding model, by meaning with one', async () => {
    const passages = passagesOf('M.md', sample);
    assert.equal((await new Retrieval(passages).search('start server'))[0].section, 'Server');
    assert.deepEqual(await new Retrieval(passages).search('zzz'), []);
    const retrieval = new Retrieval(passages, { embed });
    await retrieval.prepare();
    assert.equal((await retrieval.search('which magnet'))[0].section, 'Parts');
    let asked;
    retrieval.embed = async texts => { [asked] = texts; return embed(texts); };
    assert.equal((await retrieval.search(`${'a: 1\n'.repeat(5000)}which magnet`))[0].section, 'Parts');
    assert.ok(asked.length < 4200, 'a long question is cut to what the model takes');
});
test('A document can be left out of the search, its FAQ entries too', async () => {
    const retrieval = new Retrieval(['A.md', 'B.md'].map((document, k) => ({ id: String(k), document, section: 'Mesh', path: ['Mesh'], text: 'mesh size' })), { notes: [{ note: true, document: 'B.md', section: 'Mesh', title: 'FAQ', text: 'mesh size' }] });
    assert.equal((await retrieval.search('mesh size')).length, 3);
    assert.deepEqual((await retrieval.search('mesh size', { without: 'B.md' })).map(({ document }) => document), ['A.md']);
});
test('The vectors are kept in a file and made anew when texts or model change', async t => {
    const folder = fs.mkdtempSync(path.join(os.tmpdir(), 'retrieval-')), cache = path.join(folder, 'a', 'vectors.json');
    t.after(() => fs.rmSync(folder, { recursive: true, force: true }));
    let calls = 0;
    const counted = async texts => { calls++; return embed(texts); };
    const run = async (text, model) => { const r = new Retrieval(passagesOf('M.md', text), { embed: counted }); await r.prepare({ cache, model }); return r; };
    const first = await run(sample, 'm'), again = await run(sample, 'm');
    assert.equal(calls, 1);
    assert.deepEqual(again.vectors, first.vectors);
    await run(sample, 'other'); await run(sample + ' More.', 'other');
    assert.equal(calls, 3);
    fs.writeFileSync(cache, '{');
    await run(sample, 'm');
    assert.equal(calls, 4);
    assert.deepEqual(fs.readdirSync(path.dirname(cache)), ['vectors.json']);
    // A place that cannot be written costs only the cache.
    const blocked = new Retrieval(passagesOf('M.md', sample), { embed });
    await blocked.prepare({ cache: path.join(cache, 'below-a-file', 'vectors.json') });
    assert.equal((await blocked.search('which magnet'))[0].section, 'Parts');
});
test('The context names its sources, holds the FAQ and keeps to its limit', async () => {
    const retrieval = new Retrieval(await load(docs), { notes: notesOf() });
    for (const limit of [500, 3000, 9000]) {
        const { text, sources } = contextOf(retrieval, await retrieval.search('MagFEM3D memory_limit_gb estimate', { limit: 8 }), { characters: limit });
        assert.ok(text.length <= limit, `${text.length} of ${limit}`);
        assert.equal((text.match(/^## \S+\.md > /gm) ?? []).length, sources.length);
    }
    const note = notesOf()[0], found = contextOf(retrieval, [note]);
    assert.ok(found.text.includes(note.text) && found.sources.length === 1);
    assert.ok(found.text.length > note.text.length + 200, 'the section of the FAQ entry comes along');
    assert.deepEqual(contextOf(retrieval, []), { text: '', sources: [] });
});
test('The context has a section once, and what was found before the rest of its section', () => {
    const rows = Array.from({ length: 6 }, (_, i) => `- item ${i} ${'x'.repeat(80)}`).join('\n');
    const passages = passagesOf('M.md', `# M\n## Parts\nText.\n### Inner\n${rows}`, 100);
    const retrieval = new Retrieval(passages, { notes: [{ note: true, document: 'M.md', section: 'Inner', title: 'FAQ', text: 'A question' }] });
    const last = passages.at(-1), note = retrieval.entries.at(-1), found = [last, note];
    const whole = contextOf(retrieval, found);
    assert.equal(whole.sources.length, 1);
    assert.equal(whole.text.split('item 0').length, 2);
    const short = contextOf(retrieval, found, { characters: 300 });
    assert.ok(short.text.length <= 300 && short.text.includes('item 5') && short.text.includes('A question'));
    assert.ok(contextOf(retrieval, [{ ...note, text: 'y'.repeat(500) }], { characters: 300 }).text.length <= 300);
});
test('Every FAQ entry has both languages and names a section that exists', async () => {
    const known = new Set((await load(docs)).map(p => `${p.document}/${p.section}`)), notes = notesOf();
    assert.ok(notes.length >= 80);
    for (const note of notes) assert.ok(known.has(`${note.document}/${note.section}`), `${note.document} / ${note.section}`);
    for (const { section, ...languages } of yaml.load(fs.readFileSync(path.join(__dirname, '..', 'helper', 'faq.yaml'), 'utf8'))) {
        assert.deepEqual(Object.keys(languages), ['ja', 'en'], section);
        for (const entry of Object.values(languages)) assert.ok(entry.length === 2 && entry.every(text => typeof text === 'string' && text.length > 5), `${section}: ${JSON.stringify(entry)}`);
    }
});
test('FAQ, tuning questions and measuring cases do not repeat each other', () => {
    const cases = ['faq', 'absent', 'yaml', 'tool'].flatMap(kind => yaml.load(fs.readFileSync(path.join(root, 'tools', 'helper', 'eval', 'cases', `${kind}.yaml`), 'utf8'))).map(c => c.question).filter(Boolean);
    const tuning = yaml.load(fs.readFileSync(path.join(root, 'tools', 'helper', 'eval', 'search.yaml'), 'utf8')).map(line => line.split(' | ')[0]);
    const faq = notesOf().map(note => note.text.split('\n')[0]);
    const pieces = text => { const plain = text.normalize('NFKC').toLowerCase().replace(/[^a-z0-9\u3040-\u9fff]+/g, ' '); return new Set(/[\u3040-\u9fff]/.test(plain) ? [...plain.matchAll(/(?=(.{3}))/g)].map(m => m[1]) : plain.trim().split(/\s+/)); };
    const alike = (a, b) => { const x = pieces(a), y = pieces(b); return [...x].filter(p => y.has(p)).length / Math.min(x.size, y.size); };
    for (const [one, other] of [[faq, cases], [tuning, cases], [faq, tuning]]) for (const a of one) for (const b of other) assert.ok(alike(a, b) < 0.7, `${a}  ~  ${b}: ${alike(a, b).toFixed(2)}`);
});
