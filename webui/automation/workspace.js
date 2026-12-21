'use strict';
// The only filesystem boundary exposed to automation. IDs are logical, never OS paths.
const fs = require('node:fs/promises');
const fsSync = require('node:fs');
const path = require('node:path');
const crypto = require('node:crypto');
const { pipeline } = require('node:stream/promises');
const roots = Object.freeze({ configs: 'configs', libraries: 'user-libs', images: 'uploads', models: 'models', results: 'outputs' });
const queues = new Map();
class WorkspaceError extends Error {
    constructor(code, message, status = 400) { super(message); this.code = code; this.statusCode = status; }
}
function fail(code, message, status) { throw new WorkspaceError(code, message, status); }
function userKey(user) {
    if (typeof user !== 'string' || !/^[A-Za-z0-9_-]{1,128}$/.test(user)) fail('INVALID_USER', 'Invalid workspace identity');
    return require('./identity-context').authorizeUser(process.platform === 'win32' ? user.toLowerCase() : user);
}
function segments(value, internal = false) {
    if (typeof value !== 'string' || !value || value.length > 1024 || /[\\:\x00-\x1f\x7f%]/.test(value)) fail('INVALID_PATH', 'Use a workspace file ID, not a filesystem path');
    const parts = value.split('/');
    for (const [index,s] of parts.entries()) {
        const snapshot = parts[0] === 'results' && index === 2 && s === '.inputs';
        if (!s || s === '.' || s === '..' || /[. ]$/.test(s) || /[<>"|?*]/.test(s) || (!internal && s.startsWith('.') && !snapshot) || /^(con|prn|aux|nul|com[0-9]|lpt[0-9])(?:\.|$)/i.test(s)) fail('INVALID_PATH', 'Invalid workspace file ID');
    }
    return parts;
}
async function noLinks(target, { missing = false } = {}) {
    const absolute = path.resolve(target);
    const parsed = path.parse(absolute);
    let current = parsed.root;
    for (const piece of absolute.slice(parsed.root.length).split(path.sep).filter(Boolean)) {
        current = path.join(current, piece);
        try {
            const st = await fs.lstat(current);
            if (st.isSymbolicLink()) fail('UNSAFE_PATH', 'Links and junctions are not allowed');
            if (st.isFile() && st.nlink > 1) fail('UNSAFE_PATH', 'Hard-linked files are not allowed');
            const real = await fs.realpath(current);
            if (path.relative(current, real) !== '') fail('UNSAFE_PATH', 'Redirected filesystem paths are not allowed');
        } catch (e) { if (missing && e.code === 'ENOENT') return; throw e; }
    }
}
function locked(key, fn) {
    const previous = queues.get(key) || Promise.resolve();
    const pending = previous.catch(() => {}).then(fn);
    queues.set(key, pending);
    return pending.finally(() => { if (queues.get(key) === pending) queues.delete(key); });
}
async function digest(filename) {
    const hash = crypto.createHash('sha256');
    await pipeline(fsSync.createReadStream(filename), hash);
    return hash.digest('hex');
}
class Workspace {
    constructor(base, user, { guard = () => {}, busy = () => false } = {}) {
        this.base = path.resolve(base); this.user = userKey(user); this.guard = guard; this.busy = busy;
        this.lockKey = `${this.base}:${this.user}`;
    }
    async resolve(id, { create = false, internal = false } = {}) {
        const [category, ...tail] = segments(id, internal);
        if (!Object.hasOwn(roots, category) || !tail.length) fail('INVALID_PATH', 'A category and filename are required');
        const root = path.join(require('./storage').root(this.base, roots[category]), this.user);
        const target = path.join(root, ...tail);
        if (!path.relative(root, target) || path.relative(root, target).startsWith('..') || path.isAbsolute(path.relative(root, target))) fail('INVALID_PATH', 'Invalid target');
        await noLinks(target, { missing: create });
        return target;
    }
    async init() {
        for (const folder of Object.values(roots)) {
            const root = path.join(require('./storage').root(this.base, folder), this.user);
            await noLinks(root, { missing: true });
            await fs.mkdir(root, { recursive: true });
        }
    }
    async describe(id) {
        const p = await this.resolve(id); const stat = await fs.lstat(p);
        if (!stat.isFile() && !stat.isDirectory()) fail('UNSAFE_PATH', 'Only regular files and directories are supported');
        if (stat.isFile()) return { id, name: path.basename(p), kind: 'file', size: stat.size, modified: stat.mtime.toISOString(), revision: await digest(p) };
        const hash = crypto.createHash('sha256');
        hash.update(JSON.stringify([stat.mtimeMs, stat.ctimeMs]));
        let size = 0, count = 0;
        // Stream metadata: a large result must remain inspectable/deletable even
        // when it exceeds the bounded transfer/listing operation budget.
        await this.scan(id, e => {
            hash.update(JSON.stringify([e.id, e.size, e.modified, e.changed])); size += e.size; count++;
        });
        return { id, name: path.basename(p), kind: 'directory', size, modified: stat.mtime.toISOString(), revision: hash.digest('hex'), count };
    }
    async scan(prefix, accept, limit = Infinity) {
        let visited = 0;
        const visit = async (dir, id, depth = 0, hidden = false) => {
            if (depth > 64) fail('LIMIT_EXCEEDED', 'Directory nesting exceeds 64 levels', 413);
            await noLinks(dir);
            const children = (await fs.readdir(dir, { withFileTypes: true })).sort((a,b) => a.name.localeCompare(b.name));
            for (const e of children) {
                if (++visited > limit) fail('LIMIT_EXCEEDED', `Directory exceeds the ${limit}-entry operation limit`, 413);
                const nextId = `${id}/${e.name}`;
                const snapshot = /^results\/[^/]+$/.test(id) && e.name === '.inputs';
                const isHidden = hidden || (e.name.startsWith('.') && !snapshot);
                segments(nextId, isHidden);
                // Ancestors were checked on entering this directory. Inspect
                // each child once instead of re-statting all its ancestors.
                const p = path.join(dir, e.name);
                const st = await fs.lstat(p);
                if (st.isSymbolicLink() || (st.isFile() && st.nlink > 1)) fail('UNSAFE_PATH', 'Links, junctions and hard-linked files are not allowed');
                if (st.isDirectory()) await visit(p, nextId, depth + 1, isHidden);
                else if (st.isFile()) {
                    if (!isHidden) accept({ id: nextId, name: e.name, size: st.size, modified: st.mtime.toISOString(), changed: st.ctimeMs, kind: 'file' });
                }
                else fail('UNSAFE_PATH', 'Non-regular workspace entry');
            }
        };
        if (Object.hasOwn(roots, prefix)) {
            const root = path.join(require('./storage').root(this.base, roots[prefix]), this.user);
            try { await visit(root, prefix); } catch (e) { if (e.code !== 'ENOENT') throw e; }
        } else await visit(await this.resolve(prefix), prefix);
    }
    async walk(prefix) {
        const entries = [];
        await this.scan(prefix, entry => entries.push(entry), 10000);
        return entries;
    }
    async list({ category, prefix, offset = 0, limit = 50 } = {}) {
        const categories = category ? [category] : Object.keys(roots);
        const items = []; let total = 0;
        for (const c of prefix ? [prefix.split('/')[0]] : categories) {
            if (!Object.hasOwn(roots, c)) fail('INVALID_PATH', 'Unknown category');
            if (category && prefix && category !== c) fail('INVALID_PATH', 'Prefix and category must agree');
            const parent = prefix || c;
            const dir = prefix ? await this.resolve(prefix, {create: true}) : path.join(require('./storage').root(this.base, roots[c]), this.user);
            await noLinks(dir, {missing: true});
            let handle;
            try { handle = await fs.opendir(dir); } catch (e) { if (e.code === 'ENOENT') continue; throw e; }
            for await (const e of handle) {
                if (e.name.startsWith('.') && !(e.name === '.inputs' && /^results\/[^/]+$/.test(parent))) continue;
                if (++total > 100000) fail('LIMIT_EXCEEDED', 'Directory exceeds the 100000-entry listing limit', 413);
                if (total <= offset || items.length >= limit) continue;
                const id = `${parent}/${e.name}`, p = await this.resolve(id), stat = await fs.lstat(p);
                if (!stat.isDirectory() && !stat.isFile()) fail('UNSAFE_PATH', 'Non-regular workspace entry');
                items.push({id, name:e.name, kind:stat.isDirectory()?'directory':'file', size:stat.isFile()?stat.size:null, modified:stat.mtime.toISOString()});
            }
        }
        return {items, total, nextOffset:offset + items.length < total ? offset + items.length : null};
    }
    async read(id, options = {}) {
        return locked(this.lockKey, () => this.readUnlocked(id, options));
    }
    // Internal only: callers already holding lockKey (input snapshot creation).
    async readUnlocked(id, { offset = 0, length = 256 * 1024, text = false } = {}) {
        if (!Number.isSafeInteger(offset) || offset < 0 || !Number.isInteger(length) || length < 1 || length > 512 * 1024) fail('LIMIT_EXCEEDED', 'Read length must be 1..524288 bytes');
        const meta = await this.describe(id);
        if (meta.kind !== 'file') fail('INVALID_PATH', 'Expected a file');
        const p = await this.resolve(id); const h = await fs.open(p, 'r');
        try {
            const b = Buffer.alloc(Math.min(length, Math.max(0, meta.size - offset)));
            const { bytesRead } = await h.read(b, 0, b.length, offset);
            return { ...meta, offset, nextOffset: offset + bytesRead < meta.size ? offset + bytesRead : null, encoding: text ? 'utf8' : 'base64', content: b.subarray(0, bytesRead).toString(text ? 'utf8' : 'base64') };
        } finally { await h.close(); }
    }
    async checkRevision(id, expected) {
        if (expected !== null && (typeof expected !== 'string' || !/^[a-f0-9]{64}$/.test(expected))) fail('PRECONDITION_REQUIRED', 'A revision (or null for creation) is required', 428);
        let current = null;
        try { current = await this.describe(id); } catch (e) { if (e.code !== 'ENOENT') throw e; }
        if ((current?.revision ?? null) !== expected) fail('REVISION_CONFLICT', 'The target changed; retrieve its current revision before retrying', 409);
        return current;
    }
    async write(id, buffer, expectedRevision, options = {}) {
        return this.store(id, buffer.length, temporary => fs.writeFile(temporary, buffer, { flag: 'wx', mode: 0o600 }), expectedRevision, options);
    }
    // As write, for content that is not in memory: fill creates the given temporary file.
    async store(id, size, fill, expectedRevision, { permission = 'edit', authorize = this.guard, internal = false } = {}) {
        return locked(this.lockKey, async () => {
            const p = await this.resolve(id, { create: true, internal });
            const current = await this.checkRevision(id, expectedRevision);
            if (current?.kind === 'directory') fail('INVALID_PATH', 'Cannot replace a directory');
            authorize(permission); if (current) authorize('replace');
            if (this.busy(id)) fail('BUSY', 'An active analysis owns this output', 409);
            const category = id.split('/')[0];
            const limits = require('./limits').effective(require('./storage').settings(this.base), this.user);
            const limit = limits[category];
            if (category==='results') await require('./limits').checkResultWrite(this,id,size,current);
            else if (!current && Number.isInteger(limit) && (await this.walk(category)).length >= limit) fail('QUOTA_EXCEEDED', `${category} file limit (${limit}) reached; ask the administrator to adjust limits. No files were removed`, 409);
            await noLinks(path.dirname(p), { missing: true }); await fs.mkdir(path.dirname(p), { recursive: true });
            const temporary = path.join(path.dirname(p), `.write-${crypto.randomUUID()}`);
            try {
                await fill(temporary);
                await this.resolve(id, { create: true, internal });
                authorize(permission); if (current) authorize('replace');
                await fs.rename(temporary, p);
            } finally { await fs.rm(temporary, { force: true }); }
            return this.describe(id);
        });
    }
    async rename(id, targetId, expectedRevision) {
        return locked(this.lockKey, async () => {
            if (id.split('/')[0] !== targetId.split('/')[0]) fail('INVALID_PATH', 'Renaming must stay in the same category');
            const original = await this.checkRevision(id, expectedRevision); await this.checkRevision(targetId, null);
            if (!original) fail('NOT_FOUND', 'Target not found', 404);
            if (this.busy(id) || this.busy(targetId)) fail('BUSY', 'An active analysis owns this output', 409);
            if(id.startsWith('results/')&&original.kind==='directory') {
                const increase=Number(targetId.split('/').length===2)-Number(id.split('/').length===2);
                if(increase>0)await require('./limits').checkResults(this.base,this.user,{newResults:increase});
            }
            const from = await this.resolve(id), to = await this.resolve(targetId, { create: true });
            await noLinks(path.dirname(to)); this.guard('edit');
            await fs.rename(from, to); return this.describe(targetId);
        });
    }
    async remove(id, expectedRevision) {
        return locked(this.lockKey, async () => {
            if (this.busy(id)) fail('BUSY', 'An active analysis owns this output', 409);
            const meta = await this.checkRevision(id, expectedRevision);
            if (!meta) fail('NOT_FOUND', 'Target not found', 404);
            if (this.busy(id)) fail('BUSY', 'An active analysis owns this output', 409);
            const p = await this.resolve(id);
            // checkRevision already scanned the complete tree, including hidden
            // entries, and rejected unsafe links. Do not repeat that scan here.
            this.guard('delete');
            await fs.rm(p, { recursive: meta.kind === 'directory', force: false, maxRetries:3, retryDelay:100 });
            return { deleted: id, permanent: true, bytes: meta.size };
        });
    }
}
module.exports = { Workspace, WorkspaceError, fail, roots, userKey, segments, noLinks, locked, digest };
