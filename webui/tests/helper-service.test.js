'use strict';
// The helper in the server: settings, downloads, the life of the model servers, conversations and the routes.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const os = require('node:os');
const path = require('node:path');
const http = require('node:http');
const crypto = require('node:crypto');
const { once, EventEmitter } = require('node:events');
const express = require('express');
const settings = require('../helper/settings');
const models = require('../helper/models');
const { HelperService } = require('../helper/service');
const { installHelperRoutes } = require('../helper/routes');
const { Workspace } = require('../automation/workspace');
const { privateDirectory } = require('../automation/access');
const page = name => import(`../public/js/helper/${name}.js`);
// A computer with a graphics card of 12 GB, as devices.js tells it.
const CARD = { state: 'usable', library: null, devices: [{ name: 'Card', total: 12e9, free: 11e9, own: 12e9 }], problems: [] };
const SMALL = { file: 'My-Model-Q4_0.gguf', size: 2e9, sha256: 'c'.repeat(64) }, REPOSITORY = { repo: 'someone/My-Model-GGUF', revision: 'a'.repeat(40), license: 'mit', files: [SMALL] };
const until = async (condition, what) => { for (let i = 0; i < 200; i++) { if (await condition()) return; await new Promise(resolve => setTimeout(resolve, 10)); } assert.fail(what); };

// A server for both roles: it sorts, embeds, and answers by the script, whose entries are texts, {calls} or 'hang'.
async function modelServer(script, task) {
    const server = http.createServer(async (request, response) => {
        let body = '';
        for await (const chunk of request) body += chunk;
        body = JSON.parse(body);
        if (request.url === '/v1/embeddings') return response.end(JSON.stringify({ data: body.input.map((_, index) => ({ index, embedding: [1, index % 7] })) }));
        const sorts = /^Sort the last message/.test(body.messages[0].content);
        if (sorts) { response.writeHead(200, { 'content-type': 'application/json' }); return response.end(JSON.stringify({ id: 's', object: 'chat.completion', created: 1, model: 'm', choices: [{ index: 0, message: { role: 'assistant', content: task }, finish_reason: 'stop' }] })); }
        const next = script.length > 1 ? script.shift() : script[0];
        if (next === 'hang') return;
        response.writeHead(200, { 'content-type': 'text/event-stream' });
        const send = (delta, finish = null) => response.write(`data: ${JSON.stringify({ id: 'x', object: 'chat.completion.chunk', created: 1, model: 'm', choices: [{ index: 0, delta, finish_reason: finish }] })}\n\n`);
        if (typeof next === 'string') send({ content: next }); else next.calls.forEach(([name, input], index) => send({ tool_calls: [{ index, id: `c${crypto.randomUUID()}`, type: 'function', function: { name, arguments: JSON.stringify(input) } }] }));
        send({}, typeof next === 'string' ? 'stop' : 'tool_calls');
        response.end('data: [DONE]\n\n');
    }).listen(0, '127.0.0.1');
    await once(server, 'listening');
    return server;
}
async function world(t, { script = ['In metres.'], task = 'question', enabled = true, present = true, identity, ...options } = {}) {
    const root = await fs.mkdtemp(path.join(await fs.realpath(os.tmpdir()), 'omfdm-service-')), base = path.join(root, 'data');
    // The private folder is found through the environment.
    const before = { LOCALAPPDATA: process.env.LOCALAPPDATA, HOME: process.env.HOME };
    process.env.LOCALAPPDATA = process.env.HOME = path.join(root, 'private');
    await fs.mkdir(privateDirectory(base), { recursive: true });
    await fs.mkdir(path.join(base, 'configs', 'user_a'), { recursive: true });
    await fs.writeFile(path.join(base, 'configs', 'user_a', 'motor.yaml'), 'coordinate_system: cartesian\n');
    if (enabled) await settings.save(base, { enabled: true });
    const model = await modelServer(script, task), started = [], stopped = [], audit = [];
    const start = async given => {
        const child = new EventEmitter();
        child.kill = () => child.emit('exit');
        given.onSpawn(child);
        given.signal.throwIfAborted();
        started.push(given);
        const ended = once(child, 'exit');
        return { baseURL: `http://127.0.0.1:${model.address().port}/v1`, apiKey: 'k', child, ended, stop: async () => { stopped.push(given.model); child.kill(); } };
    };
    const gone = new Set(present ? [] : ['all']);
    const get = { ...models, installed: async (_, entry) => gone.has('all') ? null : entry.file, runtimeInstalled: async () => gone.has('all') ? null : 'llama-server', installRuntime: async () => {}, download: async () => {} };
    const automation = { base, backend: {}, access: { audit: (actor, name, target, code) => audit.push([actor.name, actor.user, name, code]), state: { connections: [] } }, jobs: { busy: () => false, list: () => [], renameResult: async (...names) => { audit.push(names); } }, solver3d: { capabilities: async () => ({ available: false }) } };
    const service = new HelperService(base, { automation: async () => automation, start, get, diagnose: async () => CARD, freeMemory: () => 64e9, memory: 64e9, ...options });
    const app = express();
    app.use(express.json({ limit: '1mb' }));
    app.use((req, res, next) => { req.identity = identity; next(); });
    installHelperRoutes(app, base, service);
    const server = app.listen(0, '127.0.0.1');
    await once(server, 'listening');
    t.after(async () => {
        await service.close();
        for (const one of [server, model]) { one.closeAllConnections(); one.close(); }
        for (const [key, value] of Object.entries(before)) if (value === undefined) delete process.env[key]; else process.env[key] = value;
        await fs.rm(root, { recursive: true, force: true });
    });
    const url = `http://127.0.0.1:${server.address().port}/api/helper/`;
    const ask = async (place, method = 'GET', body, signal) => {
        const response = await fetch(url + place, { method, signal, headers: { 'content-type': 'application/json' }, ...(body ? { body: JSON.stringify({ userId: 'user_a', ...body }) } : {}) });
        if (!/event-stream/.test(response.headers.get('content-type'))) return { status: response.status, ...await response.json() };
        const events = [], { reader } = await page('stream');
        const feed = reader(event => events.push(event)), decoder = new TextDecoder();
        for await (const chunk of response.body) feed(decoder.decode(chunk, { stream: true }));
        return events;
    };
    return { base, url, service, ask, started, stopped, audit, gone, files: () => fs.readdir(path.join(base, 'configs', 'user_a')) };
}
const types = events => events.map(({ type }) => type);

test('settings are checked before they are saved, and it is off at first', async t => {
    const w = await world(t, { enabled: false });
    assert.equal(settings.of(w.base).enabled, false);
    assert.ok(!settings.of(w.base).folder.startsWith(w.base), 'the models outlive the program folder');
    for (const change of [{ enabled: 'yes' }, { model: 'qwen3.5-4b' }, { model: 'constructor' }, { folder: 'models' }, { idleMinutes: 0 }, { other: 1 }])
        await assert.rejects(settings.save(w.base, change), { code: 'INVALID_INPUT' }, JSON.stringify(change));
    assert.equal((await settings.save(w.base, { idleMinutes: 9 })).idleMinutes, 9);
    assert.equal((await settings.save(w.base, { idleMinutes: null })).idleMinutes, 5);
    assert.deepEqual([(await w.ask('chat', 'POST', { text: 'x' })).code, w.started.length], ['HELPER_DISABLED', 0]);
    assert.equal((await w.ask('settings', 'PUT', { enabled: true })).enabled, true);
    assert.equal((await w.ask('settings', 'PUT', { folder: 'C:/x' })).code, 'INVALID_INPUT', 'a page cannot set paths of the server');
});
test('a page of another site cannot start a download', async t => {
    const w = await world(t), post = (place, body) => fetch(`${w.url}${place}`, { method: 'POST', headers: { 'content-type': 'text/plain' }, body });
    for (const place of ['install', 'devices']) for (const body of ['x', undefined]) assert.equal((await post(place, body)).status, 415, place);
    assert.equal((await w.ask('status')).install, null);
});
test('a user of a shared server can ask, but not change the settings', async t => {
    const w = await world(t, { identity: { role: 'user', workspaces: ['user_a'] } });
    for (const [place, method] of [['settings', 'PUT'], ['install', 'POST'], ['install', 'DELETE'], ['models/gemma-4-e4b', 'DELETE'], ['devices', 'POST'], ['repository?name=a/b', 'GET'], ['models', 'POST']])
        assert.equal((await w.ask(place, method, method === 'GET' ? undefined : { enabled: false })).status, 403, `${method} ${place}`);
    w.service.found = CARD;
    assert.deepEqual((({ editable, devices }) => [editable, devices])(await w.ask('status')), [false, null]);
    assert.equal(types(await w.ask('chat', 'POST', { text: 'Which unit has mesh.dx?' })).at(-1), 'done');
});
test('the models start with the first question, serve the next ones and leave when idle or changed', async t => {
    const w = await world(t);
    const first = await w.ask('chat', 'POST', { text: 'Which unit has mesh.dx?' });
    assert.deepEqual(types(first).slice(0, 3), ['conversation', 'starting', 'sorting']);
    assert.equal(first.at(-1).documented, true);
    assert.equal(w.started.length, 2);
    const second = await w.ask('chat', 'POST', { text: 'Really?', conversation: first[0].id });
    assert.equal(second[0].id, first[0].id);
    assert.ok(!types(second).includes('starting'));
    assert.equal(w.started.length, 2);
    await w.service.release();
    assert.deepEqual([w.stopped.length, w.service.children.size, (await w.ask('status')).running], [2, 0, false]);
    assert.equal((await w.ask('chat', 'POST', { text: 'And now?', conversation: first[0].id })).at(-1).type, 'done', 'the conversation goes on with new servers');
    // One that ends by itself takes the other along.
    w.service.current.servers[0].child.kill();
    await until(() => !w.service.current && w.service.children.size === 0, 'both servers are gone');
    assert.equal((await w.ask('chat', 'POST', { text: 'x', conversation: 'someone else' })).code, 'HELPER_CONVERSATION');
    await assert.rejects(w.service.turn('user_b', { conversation: first[0].id, text: 'x' }), { code: 'HELPER_CONVERSATION' }, 'of another workspace');
    assert.equal(w.service.turning, null);
});
test('without the files or the memory nothing starts, and a failed start leaves nothing', async t => {
    const missing = await world(t, { present: false });
    assert.equal((await missing.ask('status')).installed, false);
    assert.equal((await missing.ask('chat', 'POST', { text: 'x' })).at(-1).code, 'HELPER_NOT_INSTALLED');
    if (process.platform !== 'darwin') {
        const small = await world(t, { freeMemory: () => 3e9, diagnose: async () => ({ ...CARD, devices: [] }) }), last = (await small.ask('chat', 'POST', { text: 'x' })).at(-1);
        assert.equal(last.code, 'HELPER_MEMORY');
        assert.match(last.message, /3\.0 GB are free/);
        assert.equal(small.started.length, 0);
        const free = await world(t, { freeMemory: () => 3e9 });
        free.service.found = { ...CARD, devices: [] };
        await free.service.open();
        assert.ok(free.service.current, 'the graphics card is looked at anew: its memory may have become free');
        let answer;
        free.service.look = () => new Promise(resolve => { answer = resolve; });
        const looked = free.service.diagnose();
        await until(() => answer, 'the diagnosis runs');
        await free.service.changed();
        answer(CARD);
        await looked;
        assert.equal(free.service.found, null, 'an answer about the old settings is not kept');
    }
    const broken = await world(t), { start } = broken.service;
    broken.service.start = async options => { if (options.embedding) throw Object.assign(Error('The model server did not start'), { code: 'HELPER_RUNTIME' }); return start(options); };
    assert.equal((await broken.ask('chat', 'POST', { text: 'x' })).at(-1).code, 'HELPER_RUNTIME');
    assert.deepEqual([broken.stopped.length, broken.service.children.size, broken.service.current, broken.service.turning], [1, 0, null, null]);
});
test('the program comes first and tells what the computer can do', async t => {
    const w = await world(t, { present: false }), { get } = w.service, got = [];
    assert.equal((await w.ask('devices', 'POST', {})).code, 'HELPER_NOT_INSTALLED');
    get.installRuntime = async () => { got.push('program'); };
    get.download = async (_, entry) => { got.push(entry.name); };
    assert.equal((await w.ask('install', 'POST', { only: 'models' })).code, 'INVALID_INPUT');
    assert.equal((await w.ask('install', 'POST', { only: 'runtime' })).install.total, models.assetOf(settings.catalog.runtime)?.size ?? 0);
    await w.service.task.work;
    assert.deepEqual(got, ['program']);
    get.runtimeInstalled = async () => 'llama-server';
    const before = await w.ask('status'), after = await w.ask('devices', 'POST', {});
    assert.deepEqual([before.devices, before.models[0].fit], [null, null]);
    assert.deepEqual(after.devices, CARD);
    assert.deepEqual(after.models.map(({ id, fit }) => [id, fit]), [['gemma-4-e2b', 'graphics'], ['gemma-4-e4b', 'graphics'], ['gemma-4-12b', 'graphics'], ['gemma-4-26b-a4b', 'partly'], ['gemma-4-31b', 'partly']]);
    // What goes to the memory of the card does not need the computer's.
    const card = await world(t, { freeMemory: () => 4e9 });
    assert.equal((await card.ask('chat', 'POST', { text: 'x' })).at(-1).type, 'done');
});
test('an administrator adds a model of Hugging Face, uses it and removes it', async t => {
    const w = await world(t), asked = [];
    w.service.get.repository = async name => { asked.push(name); return REPOSITORY; };
    assert.deepEqual((await w.ask('repository?name=someone/My-Model-GGUF')).files, [{ file: SMALL.file, size: 2e9, fit: null }]);
    assert.equal((await w.ask('models', 'POST', { repo: 'someone/My-Model-GGUF', file: 'other.gguf' })).code, 'NOT_FOUND');
    assert.equal((await w.ask('models', 'POST', { repo: 'someone/My-Model-GGUF' })).code, 'INVALID_INPUT');
    const added = (await w.ask('models', 'POST', { repo: 'someone/My-Model-GGUF', file: SMALL.file })).models.at(-1);
    assert.deepEqual([added.id, added.name, added.added, added.tested, added.license], ['my-model-q4_0', 'My-Model-Q4_0', true, null, 'mit']);
    assert.match((await w.ask('models', 'POST', { repo: 'x/y', file: SMALL.file })).error, /in the list already/);
    assert.equal((await w.ask('settings', 'PUT', { model: added.id })).model, added.id);
    await w.ask('chat', 'POST', { text: 'x' });
    assert.ok(w.started.some(({ model }) => model === SMALL.file));
    // The settings of the program itself do not lose it, and a broken entry does not take it along.
    await settings.save(w.base, { idleMinutes: 7 });
    assert.equal(settings.of(w.base).model, added.id);
    await assert.rejects(settings.save(w.base, { added: { x: { ...SMALL, repo: '../x' } } }), { code: 'INVALID_INPUT' });
    const after = await w.ask(`models/${added.id}`, 'DELETE');
    assert.deepEqual([after.model, after.models.some(({ id }) => id === added.id)], ['gemma-4-e4b', false]);
    assert.equal((await w.ask(`models/${added.id}`, 'DELETE')).code, 'NOT_FOUND');
});
test('new model servers wait until all of the old ones are gone', async t => {
    const w = await world(t);
    await w.ask('chat', 'POST', { text: 'x' });
    let free;
    const { stop } = w.service.current.servers[0];
    w.service.current.servers[0].stop = async () => { await new Promise(resolve => { free = resolve; }); await stop(); };
    const first = w.service.release(), second = w.service.release(), next = w.ask('chat', 'POST', { text: 'again' });
    await until(() => free && w.service.turning, 'the next turn waits');
    await new Promise(resolve => setTimeout(resolve, 50));
    assert.equal(w.started.length, 2);
    free();
    await Promise.all([first, second]);
    assert.equal((await next).at(-1).type, 'done');
    assert.equal(w.started.length, 4);
});
test('only an administrator sees messages that name folders of the server', async t => {
    for (const [identity, seen] of [[{ role: 'user', workspaces: ['user_a'] }, false], [{ role: 'admin', workspaces: [] }, true]]) {
        const w = await world(t, { identity });
        w.service.start = async () => { throw Object.assign(Error('did not start: C:/secret/model.gguf'), { code: 'HELPER_RUNTIME' }); };
        w.service.task = { told: { active: false, error: 'delete C:/secret/model.lock' }, cancel: new AbortController() };
        assert.equal(/secret/.test((await w.ask('chat', 'POST', { text: 'x' })).at(-1).message), seen);
        assert.equal(/secret/.test((await w.ask('status')).install.error), seen);
    }
});
test('one answer at a time; leaving the page ends it', async t => {
    const w = await world(t, { script: ['hang', 'In metres.'] }), leave = new AbortController();
    const left = w.ask('chat', 'POST', { text: 'slow' }, leave.signal).catch(e => e.name);
    await until(() => w.service.current && w.service.turning, 'the turn runs');
    assert.deepEqual([(await w.ask('chat', 'POST', { text: 'x' })).code, (await w.ask('status')).busy], ['HELPER_BUSY', true]);
    leave.abort();
    assert.equal(await left, 'AbortError');
    await until(() => !w.service.turning, 'the turn has ended');
    assert.equal((await w.ask('chat', 'POST', { text: 'again' })).at(-1).type, 'done');
});
test('a change waits for the answer of its user, runs with the rights of the helper and is recorded', async t => {
    const w = await world(t, { task: 'operation', script: [{ calls: [['files_rename', { id: 'configs/motor.yaml', targetId: 'configs/new.yaml' }]] }, 'Renamed.', { calls: [['workspace_status', {}]] }, 'Fine.'] });
    const events = await w.ask('chat', 'POST', { text: 'rename it' }), [conversation, request] = [events[0].id, events.find(({ type }) => type === 'approval')];
    assert.equal(events.at(-1).type, 'waiting');
    assert.deepEqual(await w.files(), ['motor.yaml']);
    assert.equal((await w.ask('decisions', 'POST', { decisions: { [request.id]: 'yes' }, conversation })).code, 'INVALID_INPUT');
    assert.equal((await w.ask('decisions', 'POST', { decisions: { [request.id]: true } })).code, 'INVALID_INPUT');
    // The request outlives the model servers.
    await w.service.release();
    const after = await w.ask('decisions', 'POST', { decisions: { [request.id]: true }, conversation });
    assert.equal(after.at(-1).type, 'done');
    assert.deepEqual(after.filter(({ type }) => type === 'result'), [{ type: 'result', name: 'files_rename', ok: true }]);
    assert.deepEqual(await w.files(), ['new.yaml']);
    assert.deepEqual(w.audit.filter(([, , name]) => name === 'files_rename'), [['Helper', 'user_a', 'files_rename', undefined]]);
    const status = await w.ask('chat', 'POST', { text: 'status', conversation });
    assert.deepEqual(status.filter(({ type }) => type === 'result').map(({ ok }) => ok), [true], 'the status needs no MCP connection');
    // Nothing goes on after it was turned off, whatever is still open.
    await w.ask('settings', 'PUT', { enabled: false });
    for (const permission of ['delete', 'replace']) assert.throws(() => w.service.actor('user_a').guard(permission), { code: 'FORBIDDEN' });
    assert.equal((await w.service.operate('files_list', { category: 'configs', offset: 0, limit: 5 }, 'read', 'user_a')).error.code, 'FORBIDDEN');
});
test('a renamed result keeps its job', async t => {
    const w = await world(t), folder = name => path.join(w.base, 'outputs', 'user_a', name);
    await fs.mkdir(folder('run_1'), { recursive: true });
    const { data: { revision } } = await w.service.operate('files_stat', { id: 'results/run_1' }, 'read', 'user_a');
    assert.equal((await w.service.operate('files_rename', { id: 'results/run_1', targetId: 'results/run_2', revision }, 'edit', 'user_a')).error, undefined);
    await fs.access(folder('run_2'));
    assert.ok(w.audit.some(entry => entry.join() === 'user_a,results/run_1,results/run_2'));
});
test('a workspace keeps its last conversations for some time', async t => {
    let now = 0;
    const w = await world(t, { now: () => now }), ids = [];
    for (let k = 0; k < 7; k++) { now++; ids.push(w.service.conversation('user_a').id); }
    const other = w.service.conversation('user_b').id;
    assert.deepEqual(ids.map(id => w.service.conversations.has(id)), [false, false, true, true, true, true, true]);
    w.service.forget('user_a', other);
    assert.ok(w.service.conversations.has(other));
    now += 3 * 3600 * 1000;
    w.service.conversation('user_c');
    assert.equal(w.service.conversations.size, 1);
});
test('a download tells how far it is, can be stopped and names its error', async t => {
    const w = await world(t, { present: false }), { get } = w.service;
    let fail = null;
    get.download = async (_, entry, { signal, onProgress }) => { onProgress(entry.size / 2); await new Promise((resolve, reject) => { fail = reject; signal.addEventListener('abort', () => reject(signal.reason)); }); };
    assert.equal((await w.ask('install', 'POST', {})).install.active, true);
    await until(() => fail, 'the download runs');
    const { install } = await w.ask('status');
    assert.ok(install.done > 0 && install.done < install.total);
    assert.equal((await w.ask('install', 'POST', {})).code, 'HELPER_BUSY');
    assert.equal((await w.ask('models/gemma-4-e4b', 'DELETE')).code, 'HELPER_BUSY');
    assert.deepEqual((({ active, cancelled, error }) => [active, cancelled, error])((await w.ask('install', 'DELETE')).install), [false, true, null]);
    fail = null;
    await w.ask('install', 'POST', {});
    await until(() => fail, 'it runs again');
    fail(Object.assign(Error('C:/secret/place'), { code: 'EACCES' }));
    await until(async () => !(await w.ask('status')).install.active, 'it ended');
    const { error } = (await w.ask('status')).install;
    assert.match(error, /EACCES/);
    assert.doesNotMatch(error, /secret/);
    assert.equal((await w.ask('models/constructor', 'DELETE')).code, 'NOT_FOUND');
});
test('the runtime is unpacked beside the models and only when it is the expected file', async t => {
    const directory = await fs.mkdtemp(path.join(os.tmpdir(), 'omfdm-runtime-')), data = crypto.randomBytes(5000);
    t.after(() => fs.rm(directory, { recursive: true, force: true }));
    const runtime = { version: 'b1', assets: { [`${process.platform}-${process.arch}`]: { file: 'llama.zip', size: data.length, sha256: crypto.createHash('sha256').update(data).digest('hex') } } };
    const extract = async (_, folder) => fs.writeFile(path.join(folder, path.basename(models.runtimePath(directory, runtime))), 'x'), asked = [];
    await assert.rejects(models.installRuntime(directory, runtime, { extract, fetch: async () => new Response(Buffer.alloc(5000)) }), { code: 'MODEL_CHECKSUM' });
    await assert.rejects(models.installRuntime(directory, runtime, { extract: async () => {}, fetch: async () => new Response(data) }), { code: 'HELPER_RUNTIME' });
    assert.equal(await models.runtimeInstalled(directory, runtime), null);
    const file = await models.installRuntime(directory, runtime, { extract, fetch: async url => { asked.push(url); return new Response(data); } });
    assert.equal(file, models.runtimePath(directory, runtime));
    assert.deepEqual(asked, ['https://github.com/ggml-org/llama.cpp/releases/download/b1/llama.zip']);
    assert.deepEqual(await fs.readdir(path.join(directory, 'runtime')), ['b1']);
    await assert.rejects(models.installRuntime(directory, { ...runtime, version: 'b2', assets: {} }), { code: 'HELPER_RUNTIME' });
});
test('what the editor shows is checked before it goes to the model', async t => {
    const w = await world(t), chat = editor => w.ask('chat', 'POST', { text: 'x', editor }), good = { name: 'motor.yaml', yaml: 'a: 1\n', saved: true };
    for (const change of [{ name: '../motor.yaml' }, { name: 'motor.txt' }, { yaml: 5 }, { yaml: 'x'.repeat(101 * 1024) }, { saved: 'yes' }]) assert.equal((await chat({ ...good, ...change })).code, 'INVALID_INPUT', JSON.stringify(Object.keys(change)));
    assert.equal((await chat('motor.yaml')).code, 'INVALID_INPUT');
    const events = await chat(good);
    assert.equal(events.at(-1).type, 'done');
    assert.deepEqual(w.service.conversation('user_a', events[0].id).editor, good);
});
test('a source leads to its section of the manuals, and to no other file', async t => {
    const w = await world(t);
    assert.match((await w.ask(`manual?${new URLSearchParams({ document: 'CLI.md', section: '3. Jobs (running server)' })}`)).content, /^## 3\. Jobs/);
    for (const query of [{ document: '../README.md', section: 'OpenMagFDM' }, { document: 'CLI.md', section: 'nothing' }]) assert.equal((await w.ask(`manual?${new URLSearchParams(query)}`)).status, 404);
});
test('the page tells for every fault what to do, and links only to the maker', async () => {
    const { remedy } = await page('setup'), given = { maker: 'NVIDIA', page: 'https://www.nvidia.com/en-us/drivers/', name: 'Card', version: '1.2', date: '2020-01-31', code: 43 };
    globalThis.document = { createElement: tag => ({ tag, append() {} }) };
    try {
        for (const [fault, reason] of [['missing', /no driver/], ['faulty', /code 43/], ['unsuitable', /version 1\.2 of 2020-01-31\) does not offer Vulkan/], ['disabled', /disabled/]]) {
            const told = remedy({ ...given, fault }), links = told.steps.flat().filter(part => part.href);
            assert.match(told.reason, reason);
            assert.deepEqual(links.map(({ href, rel }) => [href, rel]), fault === 'disabled' ? [] : [[given.page, 'noreferrer']]);
            assert.match(told.steps.at(-1).join(), /Check again/);
        }
    } finally { delete globalThis.document; }
});
test('answers and requests on the page', async () => {
    const { parts, described, stoppedText } = await page('answers'), { reader } = await page('stream');
    assert.deepEqual(parts('Set `mesh.dx`, **not** <b>:\n```yaml\nmesh:\n  dx: 1\n```\nDone.'), [
        { kind: 'text', text: 'Set ' }, { kind: 'code', text: 'mesh.dx' }, { kind: 'text', text: ', ' }, { kind: 'bold', text: 'not' }, { kind: 'text', text: ' <b>:\n' },
        { kind: 'block', text: 'mesh:\n  dx: 1' }, { kind: 'text', text: 'Done.' }]);
    const events = [], feed = reader(event => events.push(event));
    for (const piece of ['data: {"a"', ':1}\n', '\n: still there\n\ndata: {"a":2}\n\n']) feed(piece);
    assert.deepEqual(events, [{ a: 1 }, { a: 2 }]);
    const save = described({ tool: 'yaml_write', input: { id: 'configs/a.yaml', content: 'x: 1', expectedRevision: null } });
    assert.deepEqual(save, { title: 'Save a configuration', facts: [['File', 'configs/a.yaml'], ['Effect', 'a new file']], content: 'x: 1' });
    // What the page does not know is shown too.
    assert.deepEqual(described({ tool: 'new_tool', input: { force: true } }), { title: 'new_tool', facts: [['force', 'true']], content: undefined });
    assert.match(stoppedText('time'), /too long/);
});
