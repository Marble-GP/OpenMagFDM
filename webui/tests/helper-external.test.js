'use strict';
// The assistant with a language model of another service: the address, the key, what services refuse, the count of the tokens
// and what the users of the server get to see of it.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const http = require('node:http');
const os = require('node:os');
const path = require('node:path');
const { once } = require('node:events');
const external = require('../helper/external');
const settings = require('../helper/settings');
const storage = require('../automation/storage');
const { privateDirectory } = require('../automation/access');
const { world } = require('./helpers/helper-world.cjs');
const { KEY, standIn } = require('./helpers/service-stand-in.cjs');

const types = events => events.map(({ type }) => type);
const said = events => events.filter(({ type }) => type === 'text').map(({ text }) => text).join('');
const serviceServer = async (t, options) => { const service = await standIn(options); t.after(service.close); return service; };
async function folder(t) {
    const root = await fs.mkdtemp(path.join(await fs.realpath(os.tmpdir()), 'omfdm-external-')), before = { LOCALAPPDATA: process.env.LOCALAPPDATA, HOME: process.env.HOME };
    process.env.LOCALAPPDATA = process.env.HOME = path.join(root, 'private');
    const base = path.join(root, 'data');
    await fs.mkdir(privateDirectory(base), { recursive: true });
    t.after(async () => {
        for (const [name, value] of Object.entries(before)) if (value === undefined) delete process.env[name]; else process.env[name] = value;
        await fs.rm(root, { recursive: true, force: true });
    });
    return base;
}
const asked = (connection, body = {}, signal) => connection.fetch(`${connection.url}/chat/completions`, { headers: connection.headers(), signal, body: JSON.stringify({ model: connection.model, messages: [{ role: 'user', content: 'x'.repeat(300) }], ...body }) });
const connected = async (t, service, more) => {
    const base = await folder(t), usage = new external.Usage(base, more);
    return new external.Connection({ url: service.url, model: 'small-1', key: KEY, usage, ...more });
};

test('an address is saved without what belongs to one request, and leaves the own network only encrypted', () => {
    for (const [given, saved] of [
        ['https://api.example.com/v1', 'https://api.example.com/v1'], [' https://api.example.com/v1/ ', 'https://api.example.com/v1'], ['https://api.example.com/v1/chat/completions', 'https://api.example.com/v1'],
        ['https://api.example.com/v1/models', 'https://api.example.com/v1'], ['https://api.example.com', 'https://api.example.com'], ['http://localhost:11434/v1', 'http://localhost:11434/v1'],
        ['http://192.168.1.20:1234/v1', 'http://192.168.1.20:1234/v1'], ['http://172.20.0.3/v1', 'http://172.20.0.3/v1'], ['http://workstation:8080/v1', 'http://workstation:8080/v1'], ['http://[::1]:8080/v1', 'http://[::1]:8080/v1']
    ]) assert.equal(external.addressOf(given), saved, given);
    for (const given of ['', 'api.example.com/v1', 'ftp://api.example.com', 'http://api.example.com/v1', 'http://172.32.0.1/v1', 'http://10.example.com/v1', 'https://me:secret@api.example.com/v1', 'https://api.example.com/v1?key=1', 'https://api.example.com/v1#a', 'file:///etc/passwd'])
        assert.throws(() => external.addressOf(given), { code: 'INVALID_INPUT' }, given);
    for (const given of ['', ' ', 'two\nlines', 'x'.repeat(301), 7]) assert.throws(() => external.modelOf(given), { code: 'INVALID_INPUT' });
    assert.equal(external.modelOf('C:\\My models\\a.gguf'), 'C:\\My models\\a.gguf');
});

test('the key lies in the private folder and belongs to one address', async t => {
    const base = await folder(t);
    assert.equal(await external.keyFor(base, 'https://api.example.com/v1'), null);
    await external.saveKey(base, 'https://api.example.com/v1', ` ${KEY} `);
    assert.equal(await external.keyFor(base, 'https://api.example.com/v2'), KEY);
    for (const other of ['https://api.example.org/v1', 'http://api.example.com/v1', 'https://api.example.com:8443/v1']) assert.equal(await external.keyFor(base, other), null, other);
    await assert.rejects(external.saveKey(base, 'https://api.example.com/v1', 'two\nlines'), { code: 'INVALID_INPUT' });
    await settings.save(base, { service: { url: 'https://api.example.com/v1', model: 'm' }, place: 'service' });
    assert.ok(!(await fs.readFile(path.join(privateDirectory(base), 'server-settings.json'), 'utf8')).includes(KEY));
    assert.deepEqual((await fs.readdir(privateDirectory(base))).filter(name => name.startsWith('helper')), ['helper-service.json']);
    await external.saveKey(base, 'https://api.example.com/v1', null);
    assert.equal(await external.keyFor(base, 'https://api.example.com/v1'), null);
});

test('the place needs a service, and a damaged entry falls back to this computer', async t => {
    const base = await folder(t);
    await assert.rejects(settings.save(base, { place: 'service' }), { code: 'INVALID_INPUT' });
    for (const service of [{ url: 'http://api.example.com/v1', model: 'm' }, { url: 'https://api.example.com/v1/', model: 'm' }, { url: 'https://api.example.com/v1' }, 'https://api.example.com/v1'])
        await assert.rejects(settings.save(base, { service }), { code: 'INVALID_INPUT' }, JSON.stringify(service));
    for (const tokensPerDay of [-1, 5, 20000.5, '20000']) await assert.rejects(settings.save(base, { tokensPerDay }), { code: 'INVALID_INPUT' });
    await settings.save(base, { service: { url: 'https://api.example.com/v1', model: 'm' }, place: 'service', tokensPerDay: 0 });
    assert.deepEqual((({ place, service, tokensPerDay }) => ({ place, service, tokensPerDay }))(settings.of(base)), { place: 'service', service: { url: 'https://api.example.com/v1', model: 'm' }, tokensPerDay: 0 });
    const saved = storage.readSettings(base);
    saved.helper.service.url = 'http://elsewhere.example.com';
    storage.configure(base, saved);
    assert.deepEqual([settings.of(base).place, settings.of(base).service, settings.of(base).tokensPerDay], ['local', null, 0]);
});

test('what a service does not accept is sent in another way, from then on at once', async t => {
    const service = await serviceServer(t, { refuses: ['max_tokens', 'long', 'temperature', 'stream_options', 'tool_choice'] }), connection = await connected(t, service);
    const body = { max_tokens: 8000, temperature: 0, stream: true, stream_options: { include_usage: true }, tool_choice: 'required', tools: [] };
    assert.equal((await asked(connection, body)).status, 200);
    const sent = service.requests.at(-1).body;
    assert.deepEqual([sent.max_tokens, sent.max_completion_tokens, sent.temperature, sent.stream_options, sent.tool_choice], [undefined, 2500, undefined, undefined, 'auto']);
    const before = service.requests.length;
    await asked(connection, body);
    assert.equal(service.requests.length, before + 1);
    // One that refuses whatever comes is not asked for ever.
    const stubborn = await serviceServer(t, { refuses: ['other'] });
    await assert.rejects(asked(await connected(t, stubborn), body), e => e.code === 'HELPER_SERVICE' && e.detail === 'The request is wrong');
    assert.equal(stubborn.requests.length, 1);
});

test('a refusal says what it is about, without the key', async t => {
    let reply;
    const service = await serviceServer(t, { answer: () => reply }), connection = await connected(t, service);
    for (const [given, code, message] of [
        [{ status: 402, json: { error: { message: 'Insufficient balance' } } }, 'HELPER_SERVICE', /no credit left/],
        [{ status: 429, json: { error: { type: 'insufficient_quota', message: 'You exceeded your current quota' } } }, 'HELPER_SERVICE', /no credit left/],
        [{ status: 429, json: { error: { message: 'slow down' } } }, 'HELPER_SERVICE', /no room.*later/],
        [{ status: 404, json: { error: { message: 'model not found' } } }, 'HELPER_SERVICE', /does not know this address or the model small-1/],
        [{ status: 503, page: '<html>down</html>' }, 'HELPER_SERVICE', /has a fault \(503\)/],
        [{ status: 400, json: { error: { message: "This model's maximum context length is 8192 tokens" } } }, 'HELPER_CONTEXT', /too long/],
        [{ status: 400, json: [{ error: { message: `Bad header Bearer ${KEY}` } }] }, 'HELPER_SERVICE', /refused the request \(400\)/]
    ]) {
        reply = given;
        await assert.rejects(asked(connection), e => { assert.equal(e.code, code); assert.match(e.message, message); assert.ok(!`${e.message}${e.detail}`.includes(KEY)); assert.ok(!e.detail.includes('<html>')); return true; }, JSON.stringify(given));
    }
    connection.key = 'sk-wrong-key';
    await assert.rejects(asked(connection), e => /does not accept the API key/.test(e.message) && e.detail === '');
    connection.key = null;
    await assert.rejects(asked(connection), /does not accept the request without an API key/);
    const nobody = await connected(t, { url: 'http://127.0.0.1:9/v1' });
    await assert.rejects(asked(nobody), e => e.code === 'HELPER_SERVICE' && /127\.0\.0\.1:9 cannot be reached/.test(e.message));
});

test('tokens are counted by day, also where the service does not tell them or the answer is stopped', async t => {
    let reply, time = new Date(2026, 11, 25, 12).getTime(), limit = 0;
    const service = await serviceServer(t, { answer: (_, message) => reply ?? { json: message('7') } }), connection = await connected(t, service, { now: () => time, limit: () => limit }), { usage } = connection;
    const used = async body => { const before = (await usage.read()).total; await (await asked(connection, body)).text(); await usage.saving; return (await usage.read()).total - before; };
    const stream = { stream: true, stream_options: { include_usage: true } };
    assert.equal(await used(), 42);
    reply = { parts: ['In ', 'metres.'], usage: { prompt_tokens: 100, completion_tokens: 5 } };
    assert.equal(await used(stream), 105);
    delete reply.usage;
    const guessed = await used(stream);
    assert.ok(guessed > 100 && guessed < 400, String(guessed));
    // Many tokens in one piece, and numbers that are none.
    for (const wrong of [undefined, { prompt_tokens: 100, completion_tokens: -5000 }, { prompt_tokens: 100, completion_tokens: 'many' }]) {
        reply = { parts: ['word '.repeat(4000)], usage: wrong };
        const large = await used(stream);
        assert.ok(large > 5000 && large < 8000, String(large));
    }
    // Stopped by the user: what was sent has been paid for.
    reply = { parts: ['In '], hang: true };
    const before = (await usage.read()).total, stop = new AbortController(), reader = (await asked(connection, stream, stop.signal)).body.getReader();
    await reader.read();
    stop.abort();
    await usage.saving;
    assert.ok((await usage.read()).total > before + 100);
    // Another process finds the numbers again; the next day begins at zero.
    const { total, requests } = await usage.read(), again = new external.Usage(path.dirname(path.dirname(usage.file)), { now: () => time });
    again.file = usage.file;
    assert.deepEqual((({ total, requests }) => ({ total, requests }))(await again.read()), { total, requests });
    assert.equal(requests, 7);
    reply = null;
    limit = total;
    const count = service.requests.length;
    await assert.rejects(asked(connection), e => e.code === 'HELPER_LIMIT' && e.statusCode === 429 && /tomorrow/.test(e.message));
    assert.equal(service.requests.length, count, 'nothing is sent');
    time += 24 * 60 * 60 * 1000;
    assert.equal(await used(), 42);
    assert.equal((await usage.read()).total, 42);
});

test('an administrator connects a service, whose model then answers', async t => {
    const service = await serviceServer(t, { answer: () => ({ parts: ['<think>The user', ' wants units</think>', 'In metres.'], usage: { prompt_tokens: 500, completion_tokens: 20 } }) }), w = await world(t, { present: false });
    const before = await w.ask('status');
    assert.deepEqual([before.place, before.destination, before.service, before.ready], ['local', 'local', null, false]);
    const after = await w.ask('service', 'PUT', { url: `${service.url}/`, model: 'small-1', key: KEY });
    assert.deepEqual([after.status, after.place, after.destination, after.ready, after.installed], [200, 'service', service.host, true, false]);
    assert.deepEqual(after.service, { url: service.url, model: 'small-1', key: true });
    const events = await w.ask('chat', 'POST', { text: 'Which unit has dr?', destination: after.destination });
    assert.deepEqual(types(events).slice(0, 2), ['conversation', 'starting']);
    assert.equal(said(events).trim(), 'In metres.');
    assert.deepEqual(w.started, [], 'no program is needed on this computer');
    assert.ok(service.requests.every(({ given }) => given === `Bearer ${KEY}`));
    assert.ok(service.chats().every(({ body }) => body.model === 'small-1' && !('chat_template_kwargs' in body)), 'only what every service knows');
    await w.service.usage.saving;
    const status = await w.ask('status');
    assert.deepEqual(status.usage, { today: 562, limit: 500000 });
    assert.ok(!JSON.stringify([after, events, status]).includes(KEY));
    // Without a word about the key it stays; it does not go to another address.
    assert.equal((await w.ask('service', 'PUT', { url: service.url, model: 'large-1' })).service.key, true);
    const other = await serviceServer(t, { key: null });
    assert.equal((await w.ask('service', 'PUT', { url: other.url, model: 'm' })).service.key, false);
    await w.ask('chat', 'POST', { text: 'Which unit has dr?' });
    assert.ok(other.requests.length && other.requests.every(({ given }) => given === undefined));
    assert.equal((await w.ask('service', 'PUT', { url: service.url, model: 'small-1' })).service.key, true);
    assert.equal((await w.ask('service', 'PUT', { url: service.url, model: 'small-1', key: null })).service.key, false);
    // Back to this computer; the service stays in the settings.
    const local = await w.ask('settings', 'PUT', { place: 'local' });
    assert.deepEqual([local.place, local.destination, local.ready, local.service.url], ['local', 'local', false, service.url]);
    await w.ask('service', 'PUT', { url: service.url, model: 'small-1', key: KEY });
    const none = await w.ask('service', 'DELETE', {});
    assert.deepEqual([none.place, none.service], ['local', null]);
    assert.equal(await external.keyFor(w.base, service.url), null);
});

test('the search in the manuals uses its model where it is there, and does without it', async t => {
    const service = await serviceServer(t), w = await world(t);
    await w.ask('service', 'PUT', { url: service.url, model: 'small-1', key: KEY });
    assert.equal(said(await w.ask('chat', 'POST', { text: 'Which unit has dr?' })).trim(), 'In metres.');
    assert.equal(w.started.length, 1);
    assert.equal(w.started[0].embedding, true);
    // One that does not start is no reason to give no answer.
    const start = w.service.start;
    await w.service.release();
    w.service.start = async () => { throw Object.assign(Error('did not start'), { code: 'HELPER_RUNTIME' }); };
    assert.equal(said(await w.ask('chat', 'POST', { text: 'Which unit has dr?' })).trim(), 'In metres.');
    w.service.start = start;
    // Little memory: the search model is left out, the service needs none. What macOS calls free is not looked at.
    await w.service.release();
    w.service.freeMemory = () => 1e8;
    assert.equal(said(await w.ask('chat', 'POST', { text: 'Which unit has dr?' })).trim(), 'In metres.');
    assert.equal(w.started.length, process.platform === 'darwin' ? 2 : 1);
});

test('the download for the search does not bring the large model', async t => {
    const w = await world(t), got = [];
    w.service.get.download = async (_, { name }) => { got.push(name); };
    w.service.get.installRuntime = async () => { got.push('llama.cpp'); };
    assert.equal((await w.ask('install', 'POST', { only: 'search' })).status, 200);
    await w.service.task.work;
    assert.equal(got.length, 2);
    assert.equal(got[0], 'llama.cpp');
    assert.match(got[1], /embedding/i);
    assert.equal((await w.ask('install', 'POST', { only: 'everything' })).status, 400);
});

test('nothing goes where the user does not expect it', async t => {
    const service = await serviceServer(t), w = await world(t);
    const [{ id }] = await w.ask('chat', 'POST', { text: 'Which unit has dr?', destination: 'local' });
    await w.ask('service', 'PUT', { url: service.url, model: 'small-1', key: KEY });
    const late = await w.ask('chat', 'POST', { text: 'And lz?', conversation: id, destination: 'local' });
    assert.deepEqual([late.status, late.code], [409, 'HELPER_DESTINATION']);
    assert.match(late.error, new RegExp(service.host.replace('.', '\\.')));
    assert.equal(service.requests.length, 0);
    const old = await w.ask('chat', 'POST', { text: 'And lz?', conversation: id, destination: service.host });
    assert.equal(old.code, 'HELPER_CONVERSATION', 'what was said to one is not told to the other');
    const [{ id: next }] = await w.ask('chat', 'POST', { text: 'Which unit has dr?', destination: service.host });
    // Another model of the same service goes on with the conversation; this computer does not.
    await w.ask('service', 'PUT', { url: service.url, model: 'large-1' });
    assert.ok(Array.isArray(await w.ask('chat', 'POST', { text: 'And lz?', conversation: next, destination: service.host })));
    // A change on the server's console counts too: it is seen with the next message.
    await settings.save(w.base, { place: 'local' });
    assert.equal((await w.ask('chat', 'POST', { text: 'And lz?', conversation: next, destination: service.host })).code, 'HELPER_DESTINATION');
    assert.equal((await w.ask('chat', 'POST', { text: 'And lz?', conversation: next })).code, 'HELPER_CONVERSATION');
    const count = service.requests.length;
    assert.equal(said(await w.ask('chat', 'POST', { text: 'Which unit has dr?', destination: 'local' })).trim(), 'In metres.');
    assert.equal(service.requests.length, count, 'the connection from before is not used');
    assert.equal((await w.ask('chat', 'POST', { text: 'Hello', destination: 7 })).status, 400);
});

test('a service that numbers the calls of every answer anew gets each of them carried out', async t => {
    const script = [['files_list', {}], ['files_read', { id: 'configs/motor.yaml' }], ['files_rename', { id: 'configs/motor.yaml', targetId: 'configs/pump.yaml' }]];
    const service = await serviceServer(t, { sort: () => 'operation', answer: () => { const next = script.shift(); return next ? { calls: [{ id: 'call_0', name: next[0], input: next[1] }] } : { parts: ['Renamed.'] }; } }), w = await world(t);
    await w.ask('service', 'PUT', { url: service.url, model: 'small-1', key: KEY });
    const events = await w.ask('chat', 'POST', { text: 'Rename motor.yaml to pump.yaml' });
    assert.deepEqual(types(events).slice(-2), ['approval', 'waiting']);
    const { messages } = service.chats().at(-1).body, ids = messages.flatMap(({ tool_calls: calls }) => calls ?? []).map(({ id }) => id);
    assert.equal(new Set(ids).size, 2);
    assert.deepEqual(messages.filter(({ role }) => role === 'tool').map(({ tool_call_id: id }) => id), ids);
    assert.match(messages.at(-1).content, /coordinate_system: cartesian/, 'the file, not the list again');
    const request = events.find(({ type }) => type === 'approval');
    await w.ask('decisions', 'POST', { conversation: events[0].id, decisions: { [request.id]: true } });
    assert.deepEqual(await w.files(), ['pump.yaml']);
});

test('a service is tried before it is saved', async t => {
    const call = { role: 'assistant', content: null, tool_calls: [{ id: 'c', type: 'function', function: { name: 'ready', arguments: '{"number":7}' } }] };
    const service = await serviceServer(t, { answer: ({ model }, message) => ({ json: model === 'large-1' ? { ...message(''), choices: [{ index: 0, message: call, finish_reason: 'tool_calls' }] } : message('ready(7)') }) }), w = await world(t, { present: false });
    const check = more => w.ask('service/check', 'POST', { url: service.url, key: KEY, ...more });
    assert.deepEqual(await check(), { status: 200, success: true, url: service.url, models: ['large-1', 'small-1'] });
    assert.equal((await check({ model: 'large-1' })).tools, true);
    assert.equal((await check({ model: 'small-1' })).tools, false);
    assert.equal((await w.ask('status')).service, null, 'nothing is saved');
    const wrong = await check({ key: 'sk-another' });
    assert.deepEqual([wrong.status, wrong.code], [502, 'HELPER_SERVICE']);
    assert.ok(!JSON.stringify(wrong).includes('sk-another'));
    for (const body of [{ url: 'http://api.example.com/v1' }, { url: 7 }, { url: service.url, model: 'a\nb' }, { url: service.url, key: ['x'] }]) assert.equal((await w.ask('service/check', 'POST', body)).status, 400, JSON.stringify(body));
    const silent = await serviceServer(t, { names: null, answer: () => ({ page: '<html>Welcome</html>' }) });
    assert.equal((await w.ask('service/check', 'POST', { url: silent.url, key: KEY })).code, 'HELPER_SERVICE');
    assert.match((await w.ask('service/check', 'POST', { url: silent.url, key: KEY, model: 'm' })).error, /not as an OpenAI-compatible API/);
    // With the saved key, and beyond the limit of the day: an administrator must be able to try.
    await w.ask('service', 'PUT', { url: service.url, model: 'large-1', key: KEY });
    await settings.save(w.base, { tokensPerDay: 10000 });
    await w.service.usage.add({ input: 10000, output: 0 });
    assert.equal((await w.ask('service/check', 'POST', { url: service.url, model: 'large-1' })).tools, true);
    const last = (await w.ask('chat', 'POST', { text: 'Which unit has dr?' })).at(-1);
    assert.equal(last.code, 'HELPER_LIMIT');
    assert.match(last.message, /10,000 tokens/);
});

test('the other users of a server see the model and the place, not the account', async t => {
    const identity = { role: 'admin', name: 'root', userId: 'user_a' }, w = await world(t, { identity, present: false });
    const service = await serviceServer(t, { answer: () => ({ status: 403, json: { error: { message: 'Project proj_123 of ACME has no access' } } }) }), busy = await serviceServer(t, { answer: () => ({ status: 429, json: { error: { message: 'Limit of organisation org-ACME' } } }) });
    await w.ask('service', 'PUT', { url: service.url, model: 'small-1', key: KEY });
    const failed = (await w.ask('chat', 'POST', { text: 'Which unit has dr?' })).at(-1);
    assert.equal(failed.code, 'HELPER_SERVICE');
    assert.ok(!failed.message.includes('ACME'), 'what comes with a refused key is left out');
    await w.ask('service', 'PUT', { url: busy.url, model: '/srv/models/small-1', key: KEY });
    assert.match((await w.ask('chat', 'POST', { text: 'Which unit has dr?' })).at(-1).message, /try again later: Limit of organisation org-ACME/);
    identity.role = 'user';
    const status = await w.ask('status');
    assert.deepEqual([status.service, status.destination, status.ready, status.editable], [{ model: 'small-1' }, busy.host, true, false]);
    const told = (await w.ask('chat', 'POST', { text: 'Which unit has dr?' })).at(-1);
    assert.match(told.message, /try again later$/);
    for (const [place, method, body] of [['service', 'PUT', { url: service.url, model: 'm' }], ['service', 'DELETE', {}], ['service/check', 'POST', { url: service.url }], ['settings', 'PUT', { place: 'local' }]])
        assert.equal((await w.ask(place, method, body)).status, 403, place);
});

test('a search model that comes during an answer is used from the next question on', async t => {
    const service = await serviceServer(t, { answer: () => ({ parts: ['In '], hang: true }) }), w = await world(t), stop = new AbortController();
    await w.service.useService({ url: service.url, model: 'small-1', key: KEY });
    const answer = w.ask('chat', 'POST', { text: 'Which unit has dr?' }, stop.signal).catch(() => {});
    for (let k = 0; k < 200 && !service.chats().length; k++) await new Promise(resolve => setTimeout(resolve, 10));
    const { current } = w.service;
    assert.ok(current && w.service.turning);
    w.service.install({ only: 'search' });
    await w.service.task.work;
    assert.equal(w.service.current, current, 'the answer goes on');
    stop.abort();
    await answer;
    for (let k = 0; k < 200 && w.service.current; k++) await new Promise(resolve => setTimeout(resolve, 10));
    assert.deepEqual([w.service.current, w.service.renew], [null, false], 'the next question begins with the search model');
});
test('the console sets a service; the key is asked for and never shown', async t => {
    const base = await folder(t), printed = t.mock.method(console, 'log', () => {}), { run } = require('../automation/admin-cli');
    const cli = (args, answer) => run(base, ['helper', ...args], { password: async () => answer ?? assert.fail('no question is expected') });
    await assert.rejects(cli(['set-service-key'], KEY), /First name the service/);
    await assert.rejects(cli(['set-place', 'service']), { code: 'INVALID_INPUT' });
    await assert.rejects(cli(['set-service', 'https://api.example.com/v1']), /set-service <url> <model>/);
    await cli(['set-service', 'https://api.example.com/v1/', 'small-1']);
    assert.deepEqual([settings.of(base).place, settings.of(base).service], ['service', { url: 'https://api.example.com/v1', model: 'small-1' }]);
    await assert.rejects(cli(['set-service-key', KEY]), /does not stay in the history/);
    await cli(['set-service-key'], ` ${KEY} `);
    assert.equal(await external.keyFor(base, 'https://api.example.com/v1'), KEY);
    await cli(['set-daily-tokens', '20000']);
    await cli(['set-place', 'local']);
    await cli(['show']);
    const shown = printed.mock.calls.map(({ arguments: [text] }) => text).join('\n');
    assert.match(shown, /"key": "saved"/);
    assert.match(shown, /"tokensPerDay": 20000/);
    assert.ok(!shown.includes(KEY));
    await cli(['set-service-key'], '');
    assert.equal(await external.keyFor(base, 'https://api.example.com/v1'), null);
    await cli(['remove-service']);
    assert.deepEqual([settings.of(base).place, settings.of(base).service], ['local', null]);
});

test('an answer without a body or with a strange status is an error and does not end the server', async t => {
    for (const status of [204, 304, 700]) {
        const server = http.createServer((_, response) => { response.writeHead(status); response.end(); }).listen(0, '127.0.0.1');
        await once(server, 'listening');
        t.after(() => { server.closeAllConnections(); server.close(); });
        const connection = await connected(t, { url: `http://127.0.0.1:${server.address().port}/v1` });
        await assert.rejects(asked(connection), { code: 'HELPER_SERVICE' }, String(status));
    }
});

test('no credit left is told only when the service says so', async t => {
    for (const [reply, expected] of [
        [{ status: 404, page: '<a href="/billing">Billing</a> Credits' }, /does not know this address/],
        [{ status: 429, json: { error: { message: 'Limit of 3 requests per minute. Check your plan and billing details.' } } }, /no room.*later/],
        [{ status: 400, json: { error: { message: 'Your credit balance is too low' } } }, /no credit left/]
    ]) await assert.rejects(asked(await connected(t, await serviceServer(t, { answer: () => reply }))), { message: expected });
});

test('a fault within an answer shows the words of the service to administrators only, and never the key', async t => {
    for (const role of ['user', 'admin']) {
        const server = http.createServer(async (request, response) => {
            let text = '';
            for await (const chunk of request) text += chunk;
            if (!JSON.parse(text).stream) { response.writeHead(200, { 'content-type': 'application/json' }); return response.end(JSON.stringify({ id: 'a', object: 'chat.completion', created: 1, model: 'm', choices: [{ index: 0, message: { role: 'assistant', content: 'question' }, finish_reason: 'stop' }] })); }
            response.writeHead(200, { 'content-type': 'text/event-stream' });
            response.end(`data: ${JSON.stringify({ error: { message: `org-ACME with ${KEY} is over its limit` } })}\n\n`);
        }).listen(0, '127.0.0.1');
        await once(server, 'listening');
        t.after(() => { server.closeAllConnections(); server.close(); });
        const w = await world(t, { present: false, identity: { role } }), url = `http://127.0.0.1:${server.address().port}/v1`;
        await external.saveKey(w.base, url, KEY);
        await settings.save(w.base, { service: { url, model: 'm' }, place: 'service' });
        const failed = (await w.ask('chat', 'POST', { text: 'Which unit has dr?' })).at(-1);
        assert.deepEqual([failed.type, failed.code], ['error', 'HELPER_SERVICE']);
        assert.match(failed.message, /broke off the answer/);
        assert.equal(failed.message.includes('org-ACME'), role === 'admin');
        assert.ok(!failed.message.includes(KEY));
    }
});

test('a service that cannot be told to use a tool may ask back, and its question stays in the conversation', async t => {
    const service = await serviceServer(t, { refuses: ['tool_choice'], answer: () => ({ parts: ['Which material?'] }) }), w = await world(t, { present: false });
    await w.ask('service', 'PUT', { url: service.url, model: 'small-1', key: KEY });
    await w.service.open();
    w.service.current.helper.sort = async () => 'configuration';
    const events = await w.ask('chat', 'POST', { text: 'Write a configuration.' });
    assert.equal(events.at(-1).type, 'done');
    await w.ask('chat', 'POST', { text: 'Iron.', conversation: events[0].id });
    assert.ok(service.chats().at(-1).body.messages.some(({ role, content }) => role === 'assistant' && content === 'Which material?'));
});

test('another limit does not end the answer that is being written', async t => {
    const service = await serviceServer(t, { answer: () => ({ parts: ['In '], hang: true }) }), w = await world(t, { present: false }), stop = new AbortController();
    await w.ask('service', 'PUT', { url: service.url, model: 'small-1', key: KEY });
    const answer = w.ask('chat', 'POST', { text: 'Which unit has dr?' }, stop.signal).catch(() => {});
    while (!service.chats().length) await new Promise(resolve => setTimeout(resolve, 10));
    assert.equal((await w.ask('settings', 'PUT', { tokensPerDay: 20000 })).busy, true);
    stop.abort();
    await answer;
});
