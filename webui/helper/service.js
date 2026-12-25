'use strict';
// The helper in the server: gets the models, starts their servers when somebody asks and stops them when nobody does, or
// connects to the service that an administrator chose instead (external.js), and keeps the conversations, which exist only in
// memory. One turn runs at a time: there is one model.
const fs = require('node:fs/promises');
const os = require('node:os');
const path = require('node:path');
const yaml = require('js-yaml');
const { Workspace, WorkspaceError, fail } = require('../automation/workspace');
const { operate } = require('../automation/tools');
const { manualFolder, headings, readManual } = require('../automation/reference');
const settings = require('./settings');
const models = require('./models');
const devices = require('./devices');
const external = require('./external');
const { catalog } = settings;

const EMBEDDING = 'embeddinggemma-2';
const CONTEXT = 16384;
const PER_WORKSPACE = 5, FORGET_MS = 2 * 60 * 60 * 1000;
// Beside the model itself: its working memory and the search model.
const RESERVE = 1.5 * 1024 ** 3;
// A model of a service may think without telling how much; its answer comes after that.
const SERVICE_LIMITS = { thinking: 6000 };
// Reading a large model from a slow disk takes longer than the usual limit for a start: 50 MB/s at least.
const startTime = size => Math.max(180000, size / 50000);
const gigabytes = bytes => (bytes / 1e9).toFixed(1);
const until = (signal, work) => !signal ? work : new Promise((resolve, reject) => {
    const leave = () => reject(signal.reason);
    if (signal.aborted) return leave();
    signal.addEventListener('abort', leave, { once: true });
    work.then(resolve, reject).finally(() => signal.removeEventListener('abort', leave));
});

class HelperService {
    // automation: async () => the initialised automation runtime, whose operations the helper uses with the rights of its user
    constructor(base, { automation, start = options => require('./runtime').start(options), get = models, diagnose = devices.diagnose, freeMemory = os.freemem, memory = os.totalmem(), now = Date.now } = {}) {
        Object.assign(this, { base, automation, start, get, look: diagnose, freeMemory, memory, now });
        this.usage = new external.Usage(base, { now });
        this.known = undefined; // where the conversations have gone so far
        this.conversations = new Map();
        this.children = new Set();
        this.current = null; this.opening = null; this.leaving = null; this.turning = null; this.task = null; this.timer = null; this.closed = false; this.renew = false;
        this.found = null; this.looking = null;
        // The server may end without close(): the models must not stay behind in memory.
        this.lastResort = () => { for (const child of this.children) try { child.kill(); } catch {} };
        process.once('exit', this.lastResort);
    }
    settings() { return settings.of(this.base); }
    models(folder = this.settings().folder) { return path.join(folder, 'gguf'); }
    async runtime({ folder, runtime } = this.settings()) {
        if (!runtime) return this.get.runtimeInstalled(folder, catalog.runtime);
        return fs.access(runtime).then(() => runtime, () => null);
    }
    // Where the messages go: 'local', or the host of the service.
    destination({ place, service } = this.settings()) { return place === 'service' ? external.hostOf(service.url) : 'local'; }
    connection({ service, key = null }) { return new external.Connection({ ...service, key, usage: this.usage, limit: () => this.settings().tokensPerDay }); }
    async status() {
        const values = this.settings(), { enabled, model, folder, runtime, place, service, tokensPerDay } = values, directory = this.models(folder);
        const present = async entry => Boolean(await this.get.installed(directory, entry)), { found } = this;
        const list = await Promise.all(Object.entries(settings.choices(values)).map(async ([id, entry]) => {
            const { name, tier = null, tested = null, size, repo, license } = entry, needed = size + RESERVE;
            return { id, name, tier, tested, added: Object.hasOwn(values.added, id), size, repo, license, memory: needed, fit: found && devices.fitOf(found, { size, needed }, this.memory), installed: await present(entry) };
        }));
        const asset = models.assetOf(catalog.runtime), program = Boolean(await this.runtime(values)), search = await present(catalog.models[EMBEDDING]), { size, repo } = catalog.models[EMBEDDING];
        const complete = program && search && list.find(({ id }) => id === model).installed;
        return {
            enabled, place, destination: this.destination(values), service: service && { ...service, key: await external.keyFor(this.base, service.url) !== null },
            usage: { today: (await this.usage.read()).total, limit: tokensPerDay }, ready: place === 'service' || complete, model, models: list.sort((a, b) => a.added - b.added || a.size - b.size), devices: found,
            // what a download would bring besides the model
            parts: [{ id: 'runtime', name: `llama.cpp ${catalog.runtime.version}`, size: asset?.size ?? null, source: 'github.com/ggml-org/llama.cpp', installed: program, own: Boolean(runtime) }, { id: EMBEDDING, name: 'Search model', size, source: `huggingface.co/${repo}`, installed: search }],
            installed: complete, running: Boolean(this.current), busy: Boolean(this.turning), install: this.task && { ...this.task.told }
        };
    }
    // Looks which graphics processors can be used, for status(); needs the program.
    async diagnose() {
        const executable = await this.runtime();
        if (!executable) fail('HELPER_NOT_INSTALLED', 'llama.cpp finds out what this computer can do: download it first', 409);
        const work = this.looking ??= this.look(executable);
        try {
            const found = await work;
            // After a change of the settings (changed()) the answer may be about another llama-server.
            if (this.looking === work) this.found = found;
            return found;
        } finally { if (this.looking === work) this.looking = null; }
    }
    // ---- downloads ----
    // Starts to get what the chosen model needs, only the program, or what the search in the manuals needs; status() tells how
    // far it is.
    install({ only } = {}) {
        if (this.closed) fail('NOT_READY', 'The server is stopping', 503);
        if (this.task?.told.active) fail('HELPER_BUSY', 'A download is running already', 409);
        const values = this.settings(), { model, folder, runtime } = values, directory = this.models(folder), cancel = new AbortController(), { signal } = cancel;
        const jobs = [
            ...(runtime ? [] : [['llama.cpp', models.assetOf(catalog.runtime)?.size ?? 0, options => this.get.installRuntime(folder, catalog.runtime, options)]]),
            ...(only === 'runtime' ? [] : only === 'search' ? [catalog.models[EMBEDDING]] : [catalog.models[EMBEDDING], settings.choices(values)[model]]).map(entry => [entry.name, entry.size, options => this.get.download(directory, entry, options)])
        ];
        if (!jobs.length) return;
        const told = { active: true, model, what: jobs[0][0], done: 0, total: jobs.reduce((sum, [, size]) => sum + size, 0), error: null, cancelled: false };
        const work = (async () => {
            let before = 0;
            try {
                for (const [what, size, run] of jobs) {
                    signal.throwIfAborted();
                    Object.assign(told, { what, done: before });
                    await run({ signal, onProgress: done => { told.done = before + done; } });
                    told.done = before += size;
                }
            } catch (e) {
                if (signal.aborted) told.cancelled = true;
                // Messages of our own say what to do; those of the system may name folders of this computer.
                else told.error = /^(MODEL|HELPER)_/.test(e.code) ? e.message : `The download failed (${e.cause?.code || e.code || 'network'}); start it again to continue`;
            } finally { told.active = false; }
            // A service works meanwhile, but without the search model; the next question loads it.
            if (this.destination() !== 'local') { if (this.turning) this.renew = true; else if (this.current) await this.release(); }
        })();
        this.task = { told, cancel, work };
    }
    async cancelInstall() { const { task } = this; task?.cancel.abort(); await task?.work; }
    async remove(id) {
        const values = this.settings(), { [id]: own, ...added } = values.added, entry = Object.hasOwn(settings.choices(values), id) && settings.choices(values)[id];
        if (!entry) fail('NOT_FOUND', 'There is no such model', 404);
        if (this.task?.told.active) fail('HELPER_BUSY', 'A download is running', 409);
        if (id === values.model) { if (this.turning) fail('HELPER_BUSY', 'The helper is answering', 409); await this.release(); }
        await fs.rm(path.dirname(this.get.modelPath(this.models(), entry)), { recursive: true, force: true });
        // One that was added leaves the list too.
        if (own) await settings.save(this.base, { added, ...(id === values.model ? { model: null } : {}) });
    }
    // What a repository at Hugging Face has to offer, and one of its files for the list. It is downloaded only when chosen.
    async repository(name) {
        const { files, ...found } = await this.get.repository(name);
        return { ...found, files: files.map(({ file, size }) => ({ file, size, fit: this.found && devices.fitOf(this.found, { size, needed: size + RESERVE }, this.memory) })) };
    }
    async add(name, file) {
        const { repo, revision, license, files } = await this.get.repository(name), chosen = files.find(entry => entry.file === file);
        if (!chosen) fail('NOT_FOUND', `${repo} has no such file`, 404);
        const values = this.settings(), known = settings.choices(values), id = file.slice(0, -'.gguf'.length).toLowerCase();
        if (Object.values(known).some(({ sha256 }) => sha256 === chosen.sha256)) fail('INVALID_INPUT', `${file} is in the list already`);
        if (Object.hasOwn(known, id) || Object.hasOwn(catalog.models, id)) fail('INVALID_INPUT', `Another model in the list has the name ${id}: remove it first`);
        await settings.save(this.base, { added: { ...values.added, [id]: { name: file.slice(0, -'.gguf'.length), license, repo, revision, ...chosen } } });
    }
    // ---- the service ----
    // Saves the service and works with it from now on. key: undefined keeps the one that was given for this address, null
    // forgets it.
    async useService({ url, model, key }) {
        const service = { url: external.addressOf(url), model: external.modelOf(model) };
        if (key !== undefined) await external.saveKey(this.base, service.url, key);
        await settings.save(this.base, { service, place: 'service' });
        await this.changed();
    }
    // Forgets the service and its key.
    async dropService() {
        await external.saveKey(this.base, null, null);
        await settings.save(this.base, { service: null, place: null });
        await this.changed();
    }
    // Tries a service before it is saved: the names of its models, or with a model whether that one answers and uses tools.
    async checkService({ url, model, key }, signal) {
        const address = external.addressOf(url), limit = AbortSignal.timeout(60000), either = signal ? AbortSignal.any([signal, limit]) : limit;
        const connection = this.connection({ service: { url: address, model: model ? external.modelOf(model) : '' }, key: key ? external.checkedKey(key) : await external.keyFor(this.base, address) });
        try { return { url: address, ...(model ? await connection.check(either) : { models: await connection.models(either) }) }; }
        catch (e) { if (limit.aborted) fail('HELPER_SERVICE', `${external.hostOf(address)} did not answer within a minute`, 504); throw e; }
    }
    // ---- the model servers ----
    async open(signal) {
        clearTimeout(this.timer);
        // Never an old connection, whoever changed the settings.
        if (this.current && this.current.destination !== this.destination()) void this.release();
        while (this.leaving) await this.leaving; // the memory of the last ones comes free first
        if (this.closed) fail('NOT_READY', 'The server is stopping', 503);
        if (this.current) return this.current;
        if (!this.opening) {
            const cancel = new AbortController(), work = this.load(cancel.signal);
            this.opening = { cancel, work };
            work.catch(() => {}).finally(() => { this.opening = null; });
        }
        return until(signal, this.opening.work);
    }
    async load(signal) {
        const values = this.settings(), { model, folder, idleMinutes } = values, directory = this.models(folder), entry = settings.choices(values)[model], search = catalog.models[EMBEDDING];
        const service = values.place === 'service' ? this.connection({ ...values, key: await external.keyFor(this.base, values.service.url) }) : null;
        const [executable, chatFile, searchFile] = await Promise.all([this.runtime(values), service ? null : this.get.installed(directory, entry), this.get.installed(directory, search)]);
        if (!service && (!executable || !chatFile || !searchFile)) fail('HELPER_NOT_INSTALLED', 'The files of the helper are not complete: download them first', 409);
        // macOS counts only untouched memory as free, which says nothing about what a program can get.
        const free = process.platform === 'darwin' ? Infinity : this.freeMemory();
        let needed = service ? 0 : entry.size + RESERVE;
        // What goes to the memory of a graphics card does not need the computer's. Looked at anew: the last diagnosis may be
        // from a time when a model was in that memory.
        if (free < needed) needed -= devices.onCard(await this.diagnose(), entry.size);
        if (free < needed) fail('HELPER_MEMORY', `${entry.name} needs about ${gigabytes(needed)} GB of free memory; ${gigabytes(free)} GB are free. Close other programs, wait for running analyses, or choose a smaller model`, 503);
        const failed = new AbortController(), either = AbortSignal.any([signal, failed.signal]), begun = [];
        const begin = options => {
            const server = this.start({
                executable, signal: either, ...options,
                // The server's own sleep is for the case that this process was killed: then nobody else frees the memory.
                idleSeconds: idleMinutes * 60 + 120,
                onSpawn: child => { this.children.add(child); for (const end of ['exit', 'error']) child.once(end, () => this.children.delete(child)); }
            });
            begun.push(server);
            server.catch(() => {}); // awaited below
            return server;
        };
        try {
            const manuals = await manualFolder(this.base), { Retrieval, load, notesOf } = require('./retrieval'), { ChatProvider } = require('./provider');
            const chat = service ? service.server : begin({ model: chatFile, context: CONTEXT, startTimeoutMs: startTime(entry.size) }), passages = await load(manuals), notes = notesOf();
            // The search in the manuals stays on this computer. With a service it does without its model where that is not
            // there or does not start: then it finds only the same words.
            let retrieval = new Retrieval(passages, { notes });
            if (!service || (executable && searchFile && free > RESERVE)) try {
                const provider = new ChatProvider(await begin({ model: searchFile, context: 4096, embedding: true })), exact = new Retrieval(passages, { notes, embed: (input, stop) => provider.embed(input, stop) });
                await exact.prepare({ cache: path.join(folder, 'cache', 'manual-vectors.json'), model: search.sha256, signal: either });
                retrieval = exact;
            } catch (e) { if (!service || either.aborted) throw e; }
            const server = await chat, current = { destination: this.destination(values), servers: (await Promise.allSettled(begun)).filter(({ value }) => value).map(({ value }) => value) };
            signal.throwIfAborted();
            const { Helper } = require('./agent');
            this.approvals ??= new (require('./policy').Approvals)(); // they outlive the servers: a request may wait that long
            current.helper = new Helper({ server, retrieval, ...(service ? { limits: SERVICE_LIMITS } : {}), approvals: this.approvals, operate: (name, input, permission, user) => this.operate(name, input, permission, user), check3d: (content, user) => this.check3d(content, user) });
            // One that ends by itself takes the other along; the next question starts them anew.
            for (const { ended } of current.servers) void ended?.then(() => { if (this.current === current) void this.release(); });
            return this.current = current;
        } catch (e) {
            failed.abort();
            for (const { value } of await Promise.allSettled(begun)) await value?.stop();
            throw e;
        }
    }
    // Stops the model servers and frees their memory; the conversations stay.
    async release() {
        clearTimeout(this.timer);
        const { opening, current, leaving } = this;
        this.current = null;
        this.renew = false; // true: to be done after the answer
        opening?.cancel.abort();
        const left = (async () => { await leaving; await opening?.work.catch(() => {}); await Promise.allSettled((current?.servers ?? []).map(server => server.stop())); })();
        this.leaving = left;
        await left;
        if (this.leaving === left) this.leaving = null;
    }
    rest() {
        clearTimeout(this.timer);
        if (!this.closed) { this.timer = setTimeout(() => { if (!this.turning) void this.release(); }, this.settings().idleMinutes * 60 * 1000); this.timer.unref(); }
    }
    // After a change of the settings: what runs with the old ones ends.
    async changed() {
        const { enabled } = this.settings();
        this.turning?.abort();
        this.redirected();
        this.found = this.looking = null; // another llama-server may see other devices
        if (!enabled) { await this.cancelInstall(); this.drop(...this.conversations.keys()); }
        await this.release();
    }
    // What was said to one place is not told to another one: there the conversations begin anew.
    redirected() {
        const now = this.destination();
        if (this.known !== undefined && this.known !== now) this.drop(...this.conversations.keys());
        this.known = now;
        return now;
    }
    async close() {
        this.closed = true;
        this.turning?.abort();
        await Promise.all([this.cancelInstall(), this.release(), this.usage.saving]);
        process.removeListener('exit', this.lastResort);
    }
    // ---- operations ----
    actor(user) {
        const permissions = ['read', 'edit', 'run', 'cancel'];
        return { id: `helper:${user}`, user, name: 'Helper', permissions, guard: permission => {
            if (!this.settings().enabled) fail('FORBIDDEN', 'The helper is turned off', 403);
            if (!permissions.includes(permission)) fail('FORBIDDEN', `The helper may not do this (${permission})`, 403);
        } };
    }
    async operate(name, input, permission, user) { return operate(name, input, permission, this.actor(user), await this.automation()); }
    async check3d(content, user) {
        const { solver3d } = await this.automation();
        try {
            const { ok, error, problems = [] } = await solver3d.check(new Workspace(this.base, user), yaml.load(content));
            return ok ? [] : [error, ...problems].filter(Boolean).map(problem => `solver: ${problem}`);
        } catch (e) {
            // Without the solver, or without the model files (which the draft reports itself), there is nothing to tell.
            if (['SOLVER_UNAVAILABLE', 'NOT_FOUND', 'ENOENT'].includes(e.code)) return [];
            if (e instanceof WorkspaceError) return [`solver: ${e.message}`];
            throw e;
        }
    }
    // ---- conversations ----
    // Ends conversations, with the requests that nobody has answered.
    drop(...ids) { for (const id of ids) { this.conversations.delete(id); this.approvals?.forget(id); } }
    conversation(user, id) {
        const time = this.now();
        for (const [key, entry] of this.conversations) if (time - entry.used > FORGET_MS && !entry.conversation.busy) this.drop(key);
        if (id !== undefined) {
            const entry = this.conversations.get(id);
            if (entry?.conversation.user !== user) fail('HELPER_CONVERSATION', 'This conversation has ended; begin a new one', 404);
            entry.used = time;
            return entry.conversation;
        }
        const own = [...this.conversations.values()].filter(entry => entry.conversation.user === user).sort((a, b) => a.used - b.used);
        for (const { conversation } of own.slice(0, Math.max(0, own.length - PER_WORKSPACE + 1))) this.drop(conversation.id);
        const conversation = new (require('./agent').Conversation)(user);
        this.conversations.set(conversation.id, { conversation, used: time });
        return conversation;
    }
    forget(user, id) { if (this.conversations.get(id)?.conversation.user === user) this.drop(id); }
    // One turn: a message (text) or the answers to its requests (decisions). Gives {events}, the events of agent.js and
    // before them conversation {id} and starting; throws at once when the turn cannot begin.
    // destination: where the page tells its user that the message goes. When that is out of date, nothing is sent.
    async turn(user, { conversation: id, text, decisions, editor, refused, destination }, signal) {
        if (!this.settings().enabled) fail('HELPER_DISABLED', 'The helper is turned off', 403);
        const now = this.redirected();
        if (destination !== undefined && destination !== now) fail('HELPER_DESTINATION', `The assistant now works ${now === 'local' ? 'on the computer of this server' : `with ${now}`}. Send the message again if that suits you`, 409);
        if (this.closed) fail('NOT_READY', 'The server is stopping', 503);
        if (this.turning) fail('HELPER_BUSY', 'The helper is answering another message; try again in a moment', 409);
        if (decisions !== undefined && id === undefined) fail('INVALID_INPUT', 'The conversation is missing');
        const conversation = this.conversation(user, id), stop = new AbortController(), either = signal ? AbortSignal.any([signal, stop.signal]) : stop.signal, service = this;
        this.turning = stop;
        return { events: (async function* () {
            try {
                yield { type: 'conversation', id: conversation.id };
                if (!service.current) yield { type: 'starting' };
                let current;
                try { current = await service.open(either); }
                catch (e) { if (!either.aborted) throw e; yield { type: 'stopped', reason: 'user' }; return; }
                yield* decisions === undefined ? current.helper.send(conversation, text, { signal: either, editor, refused }) : current.helper.decide(conversation, decisions, { signal: either });
            } finally {
                if (service.turning === stop) service.turning = null;
                if (service.renew && !service.turning) void service.release(); else service.rest();
            }
        })() };
    }
    // A section of the manuals that an answer names.
    async manual(document, section) {
        const text = await readManual(this.base, document), found = headings(text).find(heading => heading.section === section);
        if (!found) fail('NOT_FOUND', 'There is no such section', 404);
        return { document, section, content: text.slice(found.start, found.end).trim() };
    }
}
module.exports = { HelperService };
