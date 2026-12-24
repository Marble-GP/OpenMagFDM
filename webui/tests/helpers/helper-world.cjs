'use strict';
// The assistant's routes with a stand-in for the models, in a data folder of their own.
const fs = require('node:fs/promises');
const os = require('node:os');
const path = require('node:path');
const http = require('node:http');
const crypto = require('node:crypto');
const { once, EventEmitter } = require('node:events');
const express = require('express');
const settings = require('../../helper/settings');
const models = require('../../helper/models');
const { HelperService } = require('../../helper/service');
const { installHelperRoutes } = require('../../helper/routes');
const { privateDirectory } = require('../../automation/access');
const page = name => import(`../../public/js/helper/${name}.js`);
// A computer with a graphics card of 12 GB, as devices.js tells it.
const CARD = { state: 'usable', library: null, devices: [{ name: 'Card', total: 12e9, free: 11e9, own: 12e9 }], problems: [] };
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
module.exports = { CARD, modelServer, world, page };
