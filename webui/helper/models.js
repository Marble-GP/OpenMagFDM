'use strict';
// Files of the helper's language models: one pinned revision of a Hugging Face repository, checked by size and SHA-256.
// A download that was interrupted continues where it stopped. Nothing here chooses a model: see tools/helper/models.json
// (development) and, later, the signed catalogue.
const fs = require('node:fs/promises');
const path = require('node:path');
const crypto = require('node:crypto');
const { createReadStream } = require('node:fs');

const HOST = 'https://huggingface.co';
const error = (code, message) => Object.assign(Error(message), { code });

// Throws unless the entry names exactly one file of one revision; a catalogue comes from the network.
function checkEntry(entry) {
    const { repo, revision, file, size, sha256 } = entry ?? {};
    if (!/^[\w.-]{1,96}\/[\w.-]{1,96}$/.test(repo ?? '') || repo.split('/').some(part => /^\.+$/.test(part))) throw error('MODEL_ENTRY', 'Invalid model repository');
    if (!/^[a-f0-9]{40}$/.test(revision ?? '')) throw error('MODEL_ENTRY', 'A model needs the full commit of its revision');
    if (!/^[\w][\w.-]{0,190}\.gguf$/.test(file ?? '')) throw error('MODEL_ENTRY', 'Invalid model file name');
    if (!Number.isSafeInteger(size) || size <= 0) throw error('MODEL_ENTRY', 'Invalid model size');
    if (!/^[a-f0-9]{64}$/.test(sha256 ?? '')) throw error('MODEL_ENTRY', 'Invalid model checksum');
    return entry;
}
// The checksum is in the name of the folder: two revisions of a file never overwrite each other, so going back is possible.
const modelPath = (directory, entry) => path.join(directory, checkEntry(entry).sha256.slice(0, 16), entry.file);
const modelURL = entry => `${HOST}/${checkEntry(entry).repo}/resolve/${entry.revision}/${entry.file}`;
const sizeOf = async file => { try { return (await fs.stat(file)).size; } catch (e) { if (e.code === 'ENOENT') return null; throw e; } };

async function digest(file, hash = crypto.createHash('sha256'), signal) {
    for await (const chunk of createReadStream(file, { highWaterMark: 1024 * 1024, signal })) hash.update(chunk);
    return hash;
}
// Whether the file is there; with verify also whether its contents are the expected ones.
async function installed(directory, entry, { verify = false } = {}) {
    const file = modelPath(directory, entry);
    if (await sizeOf(file) !== entry.size) return null;
    return !verify || (await digest(file)).digest('hex') === entry.sha256 ? file : null;
}
// One download of a file at a time: two would write into the same part. The lock holds the process id, so that one left
// behind by a process that ended does not count.
async function lock(file) {
    for (let attempt = 0; ; attempt++) {
        try { await fs.writeFile(file, String(process.pid), { flag: 'wx' }); return () => fs.rm(file, { force: true }); }
        catch (e) { if (e.code !== 'EEXIST') throw e; }
        const owner = Number(await fs.readFile(file, 'utf8').catch(() => ''));
        let alive = !owner; // still being written, or just removed
        if (owner) try { process.kill(owner, 0); alive = true; } catch (e) { alive = e.code === 'EPERM'; }
        if (alive || attempt) throw error('MODEL_BUSY', `Another download of this model is running; if there is none, delete ${file}`);
        await fs.rm(file, { force: true });
    }
}
async function download(directory, entry, options = {}) {
    const target = modelPath(directory, entry), ready = await installed(directory, entry, { verify: true });
    if (ready) return ready;
    await fs.mkdir(path.dirname(target), { recursive: true });
    const unlock = await lock(`${target}.lock`);
    try { return await installed(directory, entry, { verify: true }) ?? await fetchFile(target, entry, options); }
    finally { await unlock(); }
}
async function fetchFile(target, entry, { signal, onProgress = () => {}, fetch = globalThis.fetch, freeBytes }) {
    const part = `${target}.part`;
    let have = await sizeOf(part) ?? 0;
    if (have > entry.size) { await fs.rm(part); have = 0; }
    const free = freeBytes ?? await fs.statfs(path.dirname(target)).then(s => s.bavail * s.bsize);
    // Some room must remain for the analyses' results.
    if (free < entry.size - have + 1024 ** 3) throw error('MODEL_DISK', `Not enough disk space for ${entry.file}: ${(entry.size / 1e9).toFixed(1)} GB and 1 GB in reserve`);
    let hash = crypto.createHash('sha256');
    if (have) await digest(part, hash, signal);
    if (have < entry.size) {
        const response = await fetch(modelURL(entry), { signal, headers: have ? { Range: `bytes=${have}-` } : {} });
        if (!response.ok) throw error('MODEL_DOWNLOAD', `The model server answered ${response.status} for ${entry.file}`);
        // A server that ignores the range, or answers with another one, sends the file from its beginning.
        const from = response.status === 206 ? Number(/^bytes (\d+)-/.exec(response.headers.get('content-range') ?? '')?.[1]) : 0;
        if (from !== have) {
            if (from !== 0) { await response.body?.cancel(); throw error('MODEL_DOWNLOAD', `The model server sent another part of ${entry.file} than asked for`); }
            have = 0; hash = crypto.createHash('sha256');
        }
        const handle = await fs.open(part, have ? 'a' : 'w');
        try {
            for await (const chunk of response.body) {
                have += chunk.length;
                if (have > entry.size) break;
                await handle.writeFile(chunk);
                hash.update(chunk);
                onProgress(have, entry.size);
            }
        } finally { await handle.close(); }
        if (have < entry.size) throw error('MODEL_DOWNLOAD', `The download of ${entry.file} ended early; start it again to continue`);
    }
    if (have !== entry.size || hash.digest('hex') !== entry.sha256) {
        await fs.rm(part, { force: true });
        throw error('MODEL_CHECKSUM', `${entry.file} is not the expected file; it was removed`);
    }
    await fs.rename(part, target);
    return target;
}
module.exports = { checkEntry, modelPath, modelURL, installed, download };
