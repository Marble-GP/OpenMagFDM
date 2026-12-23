'use strict';
// The 3D solver (MagFEM3D) for the automation tools: its queries and the files a 3D analysis names.
const fs = require('node:fs/promises');
const os = require('node:os');
const path = require('node:path');
const { spawn } = require('node:child_process');
const yaml = require('js-yaml');
const { fail } = require('./workspace');
const { groupOptions, markGroup, signal } = require('./process-group');

const isFem3d = config => Boolean(config) && String(config.dimension) === '3';

// ---- the files named by a 3D analysis: workspace IDs in the YAML, plain names in the snapshot ----
const CAD = ['.step', '.stp', '.iges', '.igs', '.brep'];
const FILE_KEYS = [
    { key: ['section', 'polygons'], category: 'models', types: ['.json'], name: 'section' },
    { key: ['section', 'image', 'file'], category: 'images', types: ['.png', '.jpg', '.jpeg', '.bmp'], name: 'section' },
    { key: ['section', 'cad', 'file'], category: 'models', types: ['.step', '.stp', '.stl'], name: 'section' },
    { key: ['section', 'cad', 'part_data'], category: 'models', types: ['.json'], name: 'part_data' },
    { key: ['mesh_3d', 'cad'], category: 'models', types: CAD, name: 'model' },
    { key: ['mesh_3d', 'msh'], category: 'models', types: ['.msh'], name: 'mesh' }
];
const mapping = value => value && typeof value === 'object' && !Array.isArray(value) ? value : null;
// [{key: 'section.polygons', id, name: 'section.json', set(value)}]: each file reference of the parsed YAML.
function fileReferences(config) {
    if (mapping(config.mesh_3d) && config.mesh_3d.gmsh !== undefined)
        fail('INVALID_CONFIG', 'mesh_3d.gmsh names a program and is not accepted here: the server finds Gmsh itself (OMFDM_GMSH, the PATH, FreeCAD)');
    const references = [];
    for (const { key, category, types, name } of FILE_KEYS) {
        const holder = key.slice(0, -1).reduce((at, part) => mapping(at?.[part]), config);
        const value = holder?.[key.at(-1)];
        if (value === undefined || value === null) continue;
        const label = key.join('.');
        const extension = typeof value === 'string' ? path.extname(value).toLowerCase() : '';
        if (typeof value !== 'string' || !value.startsWith(`${category}/`) || !types.includes(extension))
            fail('INVALID_CONFIG', `${label}: expected a workspace file ID ${category}/NAME (${types.join(', ')})`);
        references.push({ key: label, id: value, name: name + extension, set: replacement => { holder[key.at(-1)] = replacement; } });
    }
    if (!references.length) fail('INVALID_CONFIG', 'A 3D analysis names its model: section.polygons, section.image.file, section.cad.file, mesh_3d.cad or mesh_3d.msh');
    return references;
}
// The file a reference names, on this computer.
async function referencedFile(ws, { key, id }) {
    try { const filename = await ws.resolve(id); await fs.access(filename); return filename; }
    catch (e) { if (e.code === 'ENOENT') fail('NOT_FOUND', `${key}: ${id} is not in this workspace`, 404); throw e; }
}

// ---- texts for clients: no paths of this computer ----
function pathPattern(filename) {
    const parts = path.resolve(filename).split(/[\\/]+/).filter(Boolean).map(part => part.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'));
    return new RegExp(`${process.platform === 'win32' ? '' : '/'}${parts.join('[\\\\/]+')}(?![\\w-])`, process.platform === 'win32' ? 'gi' : 'g');
}
// (text) => the text with each [path, label] replaced; the first match wins, so give the longer paths first.
function scrubber(pairs) {
    const patterns = pairs.filter(([filename]) => filename).map(([filename, label]) => [pathPattern(filename), label]);
    return text => patterns.reduce((out, [pattern, label]) => out.replace(pattern, () => label), String(text));
}
function scrubDeep(value, scrub) {
    if (typeof value === 'string') return scrub(value);
    if (Array.isArray(value)) return value.map(item => scrubDeep(item, scrub));
    if (value && typeof value === 'object') return Object.fromEntries(Object.entries(value).map(([key, item]) => [scrub(key), scrubDeep(item, scrub)]));
    return value;
}

// ---- the solver's queries: short runs that print one JSON object ----
const QUERY_TIMEOUT_MS = 50000, MAX_QUERY_BYTES = 8 * 1024 * 1024, MAX_QUERIES = 2;
const cancelledError = () => fail('CANCELLED', 'The request was cancelled', 499);
// The queries' own places beside the analyses: `total` at the same time, one for each owner (a workspace). The others wait
// in their order; one whose owner has a query running lets those behind it pass.
class Turns {
    constructor(total) { this.total = total; this.busy = new Set(); this.waiting = []; }
    async run(owner, cancelled, work) {
        if (cancelled?.aborted) cancelledError();
        await new Promise((resolve, reject) => {
            const leave = () => { this.waiting.splice(this.waiting.indexOf(turn), 1); try { cancelledError(); } catch (e) { reject(e); } };
            const turn = { owner, start: () => { cancelled?.removeEventListener('abort', leave); resolve(); } };
            cancelled?.addEventListener('abort', leave, { once: true });
            this.waiting.push(turn);
            this.next();
        });
        try { return await work(); } finally { this.busy.delete(owner); this.next(); }
    }
    next() {
        for (const turn of [...this.waiting]) {
            if (this.busy.size >= this.total) return;
            if (this.busy.has(turn.owner)) continue;
            this.waiting.splice(this.waiting.indexOf(turn), 1);
            this.busy.add(turn.owner);
            turn.start();
        }
    }
}
class Solver3d {
    // locate: () => ({path, available}); environment: () => the environment of a solver, with the server's limits
    constructor(locate, { timeout = QUERY_TIMEOUT_MS, environment = () => process.env } = {}) {
        this.locate = locate; this.timeout = timeout; this.environment = environment; this.known = null; this.gmsh = null;
        this.children = new Set(); this.turns = new Turns(MAX_QUERIES); this.pending = new Set(); this.closed = false;
    }
    require() {
        const solver = this.locate();
        if (!solver.available) fail('SOLVER_UNAVAILABLE', 'This server has no 3D solver (MagFEM3D): put it next to MagFDMsolver or set SOLVER3D_PATH', 503);
        return solver.path;
    }
    // temporary: a folder of the caller for the solver's own temporary files, which stay behind when it is killed;
    // cancelled: an AbortSignal of the caller, which ends the solver
    run(args, { temporary, cancelled } = {}) {
        if (cancelled?.aborted) cancelledError();
        if (this.closed) fail('NOT_READY', 'The server is stopping', 503); // a query that waited for its turn
        const executable = this.require();
        return new Promise((resolve, reject) => {
            const child = markGroup(spawn(executable, args, { cwd: os.tmpdir(), windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'], env: { ...this.environment(), ...(temporary ? { TMP: temporary, TEMP: temporary, TMPDIR: temporary } : {}) }, ...groupOptions }));
            this.children.add(child);
            const chunks = []; let size = 0, stopped = null;
            const stop = reason => { stopped ||= reason; try { signal(child, 'SIGKILL'); } catch {} };
            const timer = setTimeout(() => stop('TIMEOUT'), this.timeout), cancel = () => stop('CANCELLED');
            cancelled?.addEventListener('abort', cancel, { once: true });
            child.stdout.on('data', chunk => { size += chunk.length; if (size > MAX_QUERY_BYTES) stop('SIZE'); else chunks.push(chunk); });
            child.stderr.resume();
            const done = action => { clearTimeout(timer); cancelled?.removeEventListener('abort', cancel); this.children.delete(child); action(); };
            child.once('error', () => done(() => { try { fail('SOLVER_FAILED', 'The 3D solver could not be started', 502); } catch (e) { reject(e); } }));
            child.once('close', code => done(() => {
                try {
                    if (stopped === 'CANCELLED') cancelledError();
                    if (stopped === 'TIMEOUT') fail('TIMEOUT', `The 3D solver did not answer within ${Math.round(this.timeout / 1000)} s`, 504);
                    if (stopped === 'SIZE') fail('LIMIT_EXCEEDED', 'The 3D solver\'s answer is too large');
                    let answer;
                    try { answer = JSON.parse(Buffer.concat(chunks).toString('utf8')); }
                    catch { fail('SOLVER_FAILED', `The 3D solver gave no answer (exit code ${code}): it may be older than this server, or miss a library`, 502); }
                    resolve(answer);
                } catch (e) { reject(e); }
            }));
        });
    }
    // owner: the workspace that asks
    query(args, { owner = '', ...options } = {}) { return this.turns.run(owner, options.cancelled, () => this.run(args, options)); }
    kill() { for (const child of this.children) try { signal(child, 'SIGKILL'); } catch {} }
    // Resolves when the queries have ended and removed their temporary folders.
    async close() { this.closed = true; this.kill(); await Promise.allSettled(this.pending); }
    // work(folder) with a temporary folder that goes afterwards, also when the solver was killed in it.
    async inFolder(prefix, work) {
        const task = (async () => {
            const folder = await fs.mkdtemp(path.join(await fs.realpath(os.tmpdir()), prefix));
            try { return await work(folder); } finally {
                // on Windows a killed Gmsh may hold its files for a moment
                await fs.rm(folder, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 }).catch(e => console.error('A temporary folder of the 3D solver could not be removed:', e.code || e.message));
            }
        })();
        this.pending.add(task);
        try { return await task; } finally { this.pending.delete(task); }
    }
    // {available, version, imageSections, cadSections, gmsh}; asked again when the executable changes. this.gmsh: where
    // Gmsh is, for the texts to leave out.
    async capabilities() {
        const solver = this.locate();
        if (!solver.available) return { available: false };
        const { mtimeMs, size } = await fs.stat(solver.path);
        const key = `${solver.path}:${mtimeMs}:${size}`;
        if (this.known?.key !== key || Date.now() > this.known.expires) {
            const value = this.run(['--capabilities']).then(
                a => { this.gmsh = a.gmsh; return { available: true, version: a.version, imageSections: a.image_sections, cadSections: a.cad_sections, gmsh: Boolean(a.gmsh) }; },
                e => ({ available: false, error: e.message }));
            this.known = { key, value, expires: Date.now() + 60000 };
        }
        return this.known.value;
    }
    // The case as the solver reads it (--check): config is the parsed YAML with workspace IDs.
    async check(ws, config, cancelled) {
        this.require();
        const references = fileReferences(config), labels = [];
        for (const reference of references) {
            const filename = await referencedFile(ws, reference);
            labels.push([filename, reference.id]);
            reference.set(filename);
        }
        return this.inFolder('omfdm-check-', async folder => {
            const filename = path.join(folder, 'config.yaml');
            await fs.writeFile(filename, yaml.dump(config, { lineWidth: -1 }), { flag: 'wx', mode: 0o600 });
            return scrubDeep(await this.query(['--check', filename], { owner: ws.user, temporary: folder, cancelled }), scrubber([...labels, [filename, 'the configuration'], [folder, '[temporary]'], [this.gmsh, 'gmsh']]));
        });
    }
    async inspect(ws, id, cancelled) {
        const filename = await ws.resolve(id);
        return this.inFolder('omfdm-query-', async folder =>
            scrubDeep(await this.query(['--inspect', filename], { owner: ws.user, temporary: folder, cancelled }), scrubber([[filename, id], [folder, '[temporary]'], [os.tmpdir(), '[temporary]'], [this.gmsh, 'gmsh']])));
    }
    // What decides the picture of a model besides its file: the solver and Gmsh; null without a solver.
    async tools() {
        if (!(await this.capabilities()).available) return null;
        return Promise.all([this.locate().path, this.gmsh].filter(Boolean).map(async file => { const { mtimeMs, size } = await fs.stat(file).catch(() => ({})); return [file, mtimeMs, size]; }));
    }
    // The model as triangles or tetrahedra by part, written to the file `output`, in a folder of its own.
    async preview(ws, id, output, cancelled) {
        const filename = await ws.resolve(id);
        await fs.access(filename);
        return scrubDeep(await this.query(['--preview', filename, '--output', output], { owner: ws.user, temporary: path.dirname(output), cancelled }), scrubber([[filename, id], [path.dirname(output), '[temporary]'], [os.tmpdir(), '[temporary]'], [this.gmsh, 'gmsh']]));
    }
}

module.exports = { isFem3d, fileReferences, referencedFile, scrubber, scrubDeep, Solver3d };
