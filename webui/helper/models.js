'use strict';
// Files of the helper's language models: one pinned revision of a Hugging Face repository, checked by size and SHA-256.
// A download that was interrupted continues where it stopped. The program that runs them, llama.cpp, comes the same way from
// its release on GitHub. What there is to get is in catalog.json.
const fs = require('node:fs/promises');
const path = require('node:path');
const crypto = require('node:crypto');
const { createReadStream } = require('node:fs');
const { execFile } = require('node:child_process');
const { promisify } = require('node:util');

const HOST = 'https://huggingface.co';
const error = (code, message, statusCode) => Object.assign(Error(message), { code, statusCode });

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
async function installed(directory, entry, { verify = false, signal } = {}) {
    const file = modelPath(directory, entry);
    if (await sizeOf(file) !== entry.size) return null;
    return !verify || (await digest(file, undefined, signal)).digest('hex') === entry.sha256 ? file : null;
}
// One download of a file at a time: two would write into the same part. The lock holds the process id, so that one left
// behind by a process that ended does not count. held: those of this process, as a new one may get the id of the last (in a
// container it always does).
const held = new Set();
async function lock(file) {
    const busy = () => error('MODEL_BUSY', `Another download of this model is running; if there is none, delete ${file}`);
    if (held.has(file)) throw busy();
    held.add(file);
    try { await writeLock(file, busy); } catch (e) { held.delete(file); throw e; }
    return async () => { try { await fs.rm(file, { force: true }); } finally { held.delete(file); } };
}
async function writeLock(file, busy) {
    for (let attempt = 0; ; attempt++) {
        try { return await fs.writeFile(file, String(process.pid), { flag: 'wx' }); }
        catch (e) { if (e.code !== 'EEXIST') throw e; }
        const owner = Number(await fs.readFile(file, 'utf8').catch(() => ''));
        let alive = !owner; // still being written, or just removed
        if (owner && owner !== process.pid) try { process.kill(owner, 0); alive = true; } catch (e) { alive = e.code === 'EPERM'; }
        if (alive || attempt) throw busy();
        await fs.rm(file, { force: true });
    }
}
async function download(directory, entry, options = {}) {
    // Reading a large file for its checksum takes long: the signal ends that too.
    const check = { verify: true, signal: options.signal }, target = modelPath(directory, entry), ready = await installed(directory, entry, check);
    if (ready) return ready;
    await fs.mkdir(path.dirname(target), { recursive: true });
    const unlock = await lock(`${target}.lock`);
    try { return await installed(directory, entry, check) ?? await fetchFile(target, entry, options); }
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
        const response = await fetch(entry.url ?? modelURL(entry), { signal, headers: have ? { Range: `bytes=${have}-` } : {} });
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
// ---- models that an administrator adds ----
// What a public repository has to offer: {repo, revision, license, files: [{file, size, sha256}]}, the smallest file first.
async function repository(name, { fetch = globalThis.fetch, signal = AbortSignal.timeout(20000) } = {}) {
    const repo = String(name).trim().replace(/^https:\/\/huggingface\.co\//, '').replace(/\/+$/, '');
    if (!/^[\w.-]{1,96}\/[\w.-]{1,96}$/.test(repo) || repo.split('/').some(part => /^\.+$/.test(part))) throw error('MODEL_LOOKUP', 'Give the name of a repository, as in google/gemma-4-E4B-it-qat-q4_0-gguf', 400);
    let response, found;
    try {
        response = await fetch(`${HOST}/api/models/${repo}?blobs=true`, { signal });
        found = await response.json();
    } catch { throw error('MODEL_LOOKUP', response ? `Hugging Face answered ${response.status}` : 'huggingface.co cannot be reached from this computer', 502); }
    if ([401, 403, 404].includes(response.status)) throw error('MODEL_LOOKUP', `Hugging Face has no public repository ${repo}`, 404);
    if (!response.ok) throw error('MODEL_LOOKUP', `Hugging Face answered ${response.status}`, 502);
    if (found.gated) throw error('MODEL_LOOKUP', `${repo} gives its files only after a registration at Hugging Face; choose one without it`, 409);
    if (found.gguf?.causal === false || (found.gguf && !found.gguf.chat_template)) throw error('MODEL_LOOKUP', `${repo} is not a model for conversations`, 409);
    // Not the parts for pictures and for guessing ahead, and nothing that is cut into several files.
    const files = (found.siblings ?? []).filter(({ rfilename }) => /\.gguf$/.test(rfilename) && !/^(mmproj|mtp)-|-\d{5}-of-\d{5}\./i.test(rfilename)).flatMap(({ rfilename: file, size, lfs }) => {
        try { checkEntry({ repo, revision: found.sha, file, size, sha256: lfs?.sha256 }); return [{ file, size, sha256: lfs.sha256 }]; } catch { return []; }
    }).sort((a, b) => a.size - b.size);
    if (!files.length) throw error('MODEL_LOOKUP', `${repo} has no GGUF file in one piece; look for a repository whose name ends with GGUF`, 409);
    const license = found.cardData?.license;
    return { repo, revision: found.sha, license: typeof license === 'string' ? license.slice(0, 60) : 'no license given', files };
}
// ---- the program that runs the models ----
const WINDOWS = process.platform === 'win32';
const assetOf = runtime => runtime.assets[`${process.platform}-${process.arch}`] ?? null;
const runtimePath = (directory, runtime) => path.join(directory, 'runtime', runtime.version, WINDOWS ? 'llama-server.exe' : 'llama-server');
const runtimeInstalled = async (directory, runtime) => { const file = runtimePath(directory, runtime); return await sizeOf(file) === null ? null : file; };
async function unpack(archive, folder, signal) {
    // Not through PATH: Git for Windows has a tar that cannot read ZIP files.
    await promisify(execFile)(WINDOWS ? path.join(process.env.SystemRoot, 'System32', 'tar.exe') : 'tar', ['-xf', archive, '-C', folder], { windowsHide: true, signal });
}
async function installRuntime(directory, runtime, { extract = unpack, ...options } = {}) {
    const ready = await runtimeInstalled(directory, runtime), asset = assetOf(runtime);
    if (ready) return ready;
    if (!asset) throw error('HELPER_RUNTIME', `There is no llama.cpp build for ${process.platform}-${process.arch} to download: install llama-server and give its path with "helper set-runtime" in the server console`);
    const target = runtimePath(directory, runtime), folder = path.dirname(target), archive = path.join(path.dirname(folder), asset.file), fresh = `${folder}.new`;
    await fs.mkdir(path.dirname(folder), { recursive: true });
    const unlock = await lock(`${folder}.lock`);
    try {
        await fetchFile(archive, { ...asset, url: `https://github.com/ggml-org/llama.cpp/releases/download/${runtime.version}/${asset.file}` }, options);
        await fs.rm(fresh, { recursive: true, force: true });
        await fs.mkdir(fresh);
        await extract(archive, fresh, options.signal);
        if (await sizeOf(path.join(fresh, path.basename(target))) === null) throw error('HELPER_RUNTIME', `${asset.file} has no ${path.basename(target)}`);
        await fs.rm(folder, { recursive: true, force: true });
        await fs.rename(fresh, folder);
        return target;
    } finally {
        for (const rest of [archive, fresh]) await fs.rm(rest, { recursive: true, force: true }).catch(() => {});
        await unlock();
    }
}
module.exports = { checkEntry, modelPath, modelURL, installed, download, repository, assetOf, runtimePath, runtimeInstalled, installRuntime };
