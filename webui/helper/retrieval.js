'use strict';
// Finds the passages of the manuals that belong to a question: by its meaning with an embedding model, which also leads
// from a Japanese question to the English manuals, and without that model by its words (BM25; Japanese as pairs of
// characters). weights joins the two rankings; on the tuning questions the words added nothing to the meaning.
const crypto = require('node:crypto');
const fs = require('node:fs/promises');
const { readFileSync } = require('node:fs');
const path = require('node:path');
const yaml = require('js-yaml');
const { headings } = require('../automation/reference');
const DOCUMENTS = ['CONFIGURATION.md', 'CONFIGURATION_3D.md', 'OPERATIONS.md', 'CLI.md', 'MCP_INTEGRATION.md', 'EMF_FILTER.md', 'REST_API.md'];
const PASSAGE = 600;

// Blocks of a section that stay together: a code block, a paragraph, a list item with its continuation, a table row.
function blocksOf(text) {
    const blocks = [];
    let block = [], code = false;
    const close = () => { if (block.some(line => line.trim())) blocks.push(block.join('\n')); block = []; };
    for (const line of text.split('\n')) {
        const fence = line.trimStart().startsWith('```');
        if (!code && !fence && (/^(?:[-*] |\d+\. |\|)/.test(line) || !line.trim())) close();
        block.push(line);
        if (fence) { code = !code; if (!code) close(); }
    }
    close();
    return blocks;
}
// [{id, document, section, path, text}]: the own text of every heading (without its subsections), in passages.
function passagesOf(document, source, size = PASSAGE) {
    const text = source.replace(/\r\n/g, '\n'), all = headings(text), passages = [];
    all.forEach((heading, k) => {
        const parents = all.slice(0, k).filter(h => h.level < heading.level && h.end >= heading.end && h.level > 1).map(h => h.section);
        const own = text.slice(heading.start, all[k + 1]?.start ?? text.length).split('\n').slice(1).join('\n').trim();
        let part = 0, held = '';
        const add = () => {
            if (held.trim()) passages.push({ id: `${document}#${heading.section}#${part++}`, document, section: heading.section, path: [...parents, heading.section], text: held.trim() });
            held = '';
        };
        for (const block of blocksOf(own)) {
            if (held && held.length + block.length > size) add();
            held += (held ? (held.startsWith('|') && block.startsWith('|') ? '\n' : '\n\n') : '') + block;
        }
        add();
    });
    return passages;
}
function wordsOf(text) {
    const words = [], lower = text.normalize('NFKC').toLowerCase();
    for (const [word] of lower.matchAll(/[a-z0-9]+(?:[_.-][a-z0-9]+)*/g)) {
        words.push(word);
        const parts = word.split(/[_.-]/);
        if (parts.length > 1) words.push(...parts);
        for (const part of parts) if (part.length > 4 && part.endsWith('s')) words.push(part.slice(0, -1));
    }
    for (const [run] of lower.matchAll(/[\u3040-\u30ff\u3400-\u9fff々]+/g)) {
        if (run.length === 1) words.push(run);
        for (let i = 0; i + 1 < run.length; i++) words.push(run.slice(i, i + 2));
    }
    return words;
}
class Words {
    constructor(texts, { k1 = 1.2, b = 0.75 } = {}) {
        this.counts = texts.map(text => { const count = new Map(); for (const word of wordsOf(text)) count.set(word, (count.get(word) ?? 0) + 1); return count; });
        this.lengths = this.counts.map(count => [...count.values()].reduce((a, x) => a + x, 0));
        this.mean = this.lengths.reduce((a, x) => a + x, 0) / Math.max(1, texts.length);
        this.df = new Map();
        for (const count of this.counts) for (const word of count.keys()) this.df.set(word, (this.df.get(word) ?? 0) + 1);
        Object.assign(this, { k1, b });
    }
    scores(query) {
        const n = this.counts.length, words = [...new Set(wordsOf(query))].filter(word => this.df.has(word));
        return this.counts.map((count, i) => words.reduce((sum, word) => {
            const f = count.get(word) ?? 0, df = this.df.get(word);
            return f ? sum + Math.log(1 + (n - df + 0.5) / (df + 0.5)) * f * (this.k1 + 1) / (f + this.k1 * (1 - this.b + this.b * this.lengths[i] / this.mean)) : sum;
        }, 0));
    }
}
const unit = vector => { const norm = Math.hypot(...vector) || 1; return Float32Array.from(vector, x => x / norm); };
const dot = (a, b) => { let sum = 0; for (let i = 0; i < a.length; i++) sum += a[i] * b[i]; return sum; };
const titleOf = passage => `${passage.document.replace(/\.md$/, '').replace(/_/g, ' ')} > ${passage.path.join(' > ')}`;
// The forms that the embedding model was trained with.
const EMBEDDINGGEMMA = { query: text => `task: search result | query: ${text}`, passage: (title, text) => `title: ${title} | text: ${text}` };

// A long question, such as one with a file pasted into it, is more than the model takes: its beginning and end count.
const QUESTION = 4000;
const shortened = text => text.length <= QUESTION ? text : `${text.slice(0, QUESTION / 2)}\n${text.slice(-QUESTION / 2)}`;
// 1 / (RANKS + rank) of each ranking is added up (reciprocal rank fusion): their scores have no common scale.
const RANKS = 20;
function fuse(rankings) {
    const total = new Map();
    for (const { scores, weight = 1 } of rankings)
        scores.map((score, i) => ({ score, i })).filter(({ score }) => score > 0).sort((a, b) => b.score - a.score || a.i - b.i)
            .forEach(({ i }, rank) => total.set(i, (total.get(i) ?? 0) + weight / (RANKS + rank + 1)));
    return [...total].map(([i, score]) => ({ i, score })).sort((a, b) => b.score - a.score || a.i - b.i);
}
class Retrieval {
    // notes: [{document, section, text}] more texts that lead to a section, such as the FAQ.
    constructor(passages, { embed, notes = [], form = EMBEDDINGGEMMA, weights = {} } = {}) {
        this.passages = passages;
        // A note names only its section; with the section's whole path it belongs to the passages found there.
        const pathOf = ({ document, section }) => passages.find(p => p.document === document && p.section === section)?.path ?? [section];
        this.entries = [...passages.map((passage, i) => ({ title: titleOf(passage), text: passage.text, passage: i })), ...notes.map(note => ({ ...note, path: pathOf(note) }))];
        Object.assign(this, { embed, form, weights: { words: embed ? 0 : 1, meaning: 1, ...weights }, vectors: null });
        this.words = new Words(this.entries.map(entry => `${entry.title}\n${entry.title}\n${entry.text}`));
    }
    // cache: a file for the vectors; model: names the embedding model, so that another one makes its own.
    async prepare({ cache, model = '', signal } = {}) {
        if (!this.embed || this.vectors) return;
        const inputs = this.entries.map(entry => this.form.passage(entry.title, entry.text));
        const key = crypto.createHash('sha256').update(JSON.stringify([model, inputs])).digest('hex');
        if (cache) try {
            const saved = JSON.parse(await fs.readFile(cache, 'utf8'));
            if (saved.key === key && saved.vectors.length === inputs.length) {
                this.vectors = saved.vectors.map(text => { const b = Buffer.from(text, 'base64'); return new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length)); });
                return;
            }
        } catch { /* made anew */ }
        const vectors = [];
        for (let i = 0; i < inputs.length; i += 16) vectors.push(...(await this.embed(inputs.slice(i, i + 16), signal)).map(unit));
        this.vectors = vectors;
        if (!cache) return;
        // Without the file the search works all the same; only the next start makes the vectors again.
        const temporary = `${cache}.${process.pid}.tmp`;
        try {
            await fs.mkdir(path.dirname(cache), { recursive: true });
            await fs.writeFile(temporary, JSON.stringify({ key, vectors: vectors.map(v => Buffer.from(v.buffer, v.byteOffset, v.byteLength).toString('base64')) }));
            await fs.rename(temporary, cache);
        } catch { await fs.rm(temporary, { force: true }).catch(() => {}); }
    }
    // without: a document that is left out.
    async search(question, { limit = 6, without, signal } = {}) {
        const rankings = this.weights.words || !this.vectors ? [{ scores: this.words.scores(question), weight: this.weights.words || 1 }] : [];
        if (this.vectors) {
            const query = unit((await this.embed([this.form.query(shortened(question))], signal))[0]);
            rankings.push({ scores: this.vectors.map(vector => dot(vector, query)), weight: this.weights.meaning });
        }
        return fuse(rankings).filter(({ i }) => !without || (this.entries[i].document ?? this.passages[this.entries[i].passage].document) !== without).slice(0, limit).map(({ i, score }) => ({ ...this.entries[i], score, ...(this.entries[i].passage === undefined ? {} : this.passages[this.entries[i].passage]) }));
    }
}
// The FAQ (faq.yaml), an entry for each language: a question finds the one in its own language best.
function notesOf(text = readFileSync(path.join(__dirname, 'faq.yaml'), 'utf8')) {
    return yaml.load(text).flatMap(({ section: place, ...languages }) => {
        const [document, section] = [place.slice(0, place.indexOf(' / ')), place.slice(place.indexOf(' / ') + 3)];
        return Object.entries(languages).map(([language, [question, answer]]) =>
            ({ note: true, language, document: `${document}.md`, section, path: [section], title: `FAQ > ${section}`, text: `${question}\n${answer}` }));
    });
}
// What a model gets to read: the first sections found with the FAQ entries among them. The best section comes whole, as
// the line with the answer is often not in the passage that was found; the others whole when they are short (whole: the
// limits by rank), else the passages found with their neighbours. {text, sources: [{document, section}]}; characters limits
// the text: where it does not suffice, the FAQ entries and the passages found go before the rest of their section.
function contextOf(retrieval, found, { sections = 4, characters = 14000, whole = [9000, 4000, 2400] } = {}) {
    const chosen = new Map();
    for (const item of found) {
        const key = `${item.document}\n${item.path.join('\n')}`;
        if (!chosen.has(key) && chosen.size >= sections) continue;
        if (!chosen.has(key)) chosen.set(key, { document: item.document, section: item.section, path: item.path, notes: [], hits: new Set() });
        const entry = chosen.get(key);
        if (item.note) entry.notes.push(item.text); else entry.hits.add(item.id);
    }
    const parts = [], sources = [];
    let left = characters;
    for (const [rank, { document, section, path: names, notes, hits }] of [...chosen.values()].entries()) {
        const own = retrieval.passages.filter(p => p.document === document && p.section === section && (p.path.join('\n') === names.join('\n') || !hits.size));
        const short = own.reduce((sum, p) => sum + p.text.length, 0) <= whole[Math.min(rank, whole.length - 1)];
        const body = own.filter((p, i) => short || [i - 1, i, i + 1].some(k => hits.has(own[k]?.id)) || (!hits.size && i < 3));
        const title = `## ${document} > ${(own[0]?.path ?? names).join(' > ')}`;
        let size = title.length + 2;
        const fits = text => { if (size + text.length + 2 > left) return false; size += text.length + 2; return true; };
        const faq = notes.map(note => `FAQ: ${note}`).filter(fits), kept = new Set(body.filter(p => hits.has(p.id) && fits(p.text)));
        for (const p of body) if (!kept.has(p)) { if (!fits(p.text)) break; kept.add(p); }
        if (!faq.length && !kept.size) continue;
        parts.push([title, ...faq, ...body.filter(p => kept.has(p)).map(p => p.text)].join('\n\n'));
        sources.push({ document, section });
        left -= size;
    }
    return { text: parts.join('\n\n'), sources };
}
async function load(folder, documents = DOCUMENTS) {
    const texts = await Promise.all(documents.map(document => fs.readFile(path.join(folder, document), 'utf8')));
    return documents.flatMap((document, i) => passagesOf(document, texts[i]));
}
module.exports = { Retrieval, load, passagesOf, wordsOf, notesOf, contextOf, DOCUMENTS };
