'use strict';
// The surfaces of CAD models for the 3D view, so that Gmsh meshes a model once. In the private server folder:
//   model-cache/KEY/{model.vtu, model.json}, KEY from the contents of the model file, the solver and Gmsh;
//   model-cache/work-*: being made.
// What was not used for the longest time goes when the room (cacheMib of view3d-settings.js) is full, or after 30 days.
const fs = require('node:fs/promises');
const path = require('node:path');
const crypto = require('node:crypto');
const { locked, digest } = require('./workspace');
const limits = require('./view3d-settings');
const MIB = 1024 * 1024, MAX_AGE_MS = 30 * 86400000;
const inUse = new Map(); // folder => how many requests read or write it now
const remove = folder => fs.rm(folder, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 }); // Gmsh may still be ending
const missing = error => { if (error.code === 'ENOENT') return null; throw error; };

class ModelCache {
    constructor(base) { this.base = base; this.directory = path.join(require('./access').privateDirectory(base), 'model-cache'); }
    // a request begins (1) or ends (-1) to use a folder of the cache
    use(name, change) {
        const folder = path.join(this.directory, name), count = (inUse.get(folder) || 0) + change;
        if (count > 0) inUse.set(folder, count); else inUse.delete(folder);
    }
    get room() { return limits.of(this.base).cacheMib * MIB; }
    async key(filename, tools) {
        return crypto.createHash('sha256').update(JSON.stringify([1, path.extname(filename).toLowerCase(), await digest(filename), tools])).digest('hex');
    }
    // A new folder to make a surface in: {folder, done()}
    async work() {
        await fs.mkdir(this.directory, { recursive: true, mode: 0o700 });
        const name = `work-${crypto.randomUUID()}`, folder = path.join(await fs.realpath(this.directory), name);
        this.use(name, 1);
        const done = async () => { try { await remove(folder); } finally { this.use(name, -1); } };
        try { await fs.mkdir(folder, { mode: 0o700 }); } catch (error) { await done(); throw error; }
        return { folder, done };
    }
    // {file, answer, done()} or null; the entry stays until done().
    take(key) { return locked(this.directory, () => this.taken(key)); }
    async taken(key) {
        const folder = path.join(this.directory, key), file = path.join(folder, 'model.vtu'), note = path.join(folder, 'model.json');
        try {
            const answer = JSON.parse(await fs.readFile(note, 'utf8')), now = new Date();
            await fs.access(file);
            await fs.utimes(note, now, now);
            this.use(key, 1);
            return { file, answer, done: async () => this.use(key, -1) };
        } catch { return null; } // none, or one that is not whole: trim() removes it
    }
    // Moves model.vtu of a work folder into the cache; gives what take() gives, or null when it is not kept.
    async keep(key, folder, answer) {
        const file = path.join(folder, 'model.vtu'), { size } = await fs.stat(file);
        if (size > this.room) return null;
        const entry = path.join(folder, 'entry'), target = path.join(this.directory, key);
        let moved = path.join(entry, 'model.vtu');
        const kept = await locked(this.directory, async () => {
            try {
                await fs.mkdir(entry);
                await fs.writeFile(path.join(entry, 'model.json'), JSON.stringify(answer));
                await fs.rename(file, moved);
                await remove(target); // one that is not whole
                await fs.rename(entry, target);
                moved = path.join(target, 'model.vtu');
                const taken = await this.taken(key);
                if (!taken) throw Error('the new entry cannot be read');
                return taken;
            } catch (error) {
                console.error('The surface of a CAD model could not be kept:', error.code || error.message);
                await fs.rename(moved, file).catch(missing); // the caller still shows it
                return null;
            }
        });
        if (kept) await this.trim().catch(error => console.error('The cache of CAD models could not be trimmed:', error.code || error.message));
        return kept;
    }
    // [{folder, bytes, used}], the last used first; used is 0 for what is not whole
    async entries() {
        const found = [];
        for (const { name } of await fs.readdir(this.directory, { withFileTypes: true }).catch(missing) || []) {
            const folder = path.join(this.directory, name), [mesh, note] = await Promise.all(['model.vtu', 'model.json'].map(file => fs.stat(path.join(folder, file)).catch(() => null)));
            found.push({ folder, bytes: (mesh?.size || 0) + (note?.size || 0), used: /^[0-9a-f]{64}$/.test(name) && mesh && note ? note.mtimeMs : 0 });
        }
        return found.sort((a, b) => b.used - a.used);
    }
    // Removes what the room does not hold. Gives how many it removed.
    trim(room = this.room) {
        return locked(this.directory, async () => {
            let total = 0, removed = 0;
            for (const { folder, bytes, used } of await this.entries()) {
                if (inUse.has(folder) || (room > 0 && used > Date.now() - MAX_AGE_MS && total + bytes <= room)) { total += bytes; continue; }
                await remove(folder); ++removed;
            }
            return removed;
        });
    }
    async status() {
        const whole = (await this.entries()).filter(({ used }) => used);
        return { models: whole.length, mib: Math.round(whole.reduce((sum, { bytes }) => sum + bytes, 0) / MIB * 10) / 10 };
    }
}
module.exports = { ModelCache };
