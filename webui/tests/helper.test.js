'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const os = require('node:os');
const path = require('node:path');
const http = require('node:http');
const crypto = require('node:crypto');
const { once, EventEmitter } = require('node:events');
const { PassThrough } = require('node:stream');
const z = require('zod');
const { definitions } = require('../automation/tools');
const { checkEntry, modelPath, installed, download, repository } = require('../helper/models');
const { diagnose, fitOf, onCard } = require('../helper/devices');
const { ChatProvider, functionsOf, toolCall } = require('../helper/provider');
const { start, argumentsOf } = require('../helper/runtime');
const evaluation = path.join(__dirname, '..', '..', 'tools', 'helper', 'eval');
const { score, load, number } = require(path.join(evaluation, 'score.cjs'));
const { messagesOf } = require(path.join(evaluation, 'run.cjs'));

const DATA = crypto.randomBytes(300000);
const ENTRY = { repo: 'someone/model-GGUF', revision: 'a'.repeat(40), file: 'model-Q4_0.gguf', size: DATA.length, sha256: crypto.createHash('sha256').update(DATA).digest('hex') };
const folder = async t => { const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'omfdm-helper-')); t.after(() => fs.rm(dir, { recursive: true, force: true })); return dir; };
const response = (data, { status = 200, headers = {} } = {}) => new Response(data, { status, headers });

test('a model download is checked, kept apart by its contents and continued', async t => {
    const dir = await folder(t), asked = [];
    const whole = async (url, { headers }) => { asked.push([url, headers.Range]); return response(DATA); };
    const file = await download(dir, ENTRY, { fetch: whole });
    assert.equal(file, modelPath(dir, ENTRY));
    assert.deepEqual(asked, [[`https://huggingface.co/someone/model-GGUF/resolve/${'a'.repeat(40)}/model-Q4_0.gguf`, undefined]]);
    assert.equal(await installed(dir, ENTRY, { verify: true }), file);
    await download(dir, ENTRY, { fetch: whole });
    assert.equal(asked.length, 1, 'a file that is there is not fetched again');

    await fs.rename(file, `${file}.part`);
    await fs.truncate(`${file}.part`, 100000);
    let from;
    await download(dir, ENTRY, { fetch: async (url, { headers }) => { from = headers.Range; return response(DATA.subarray(100000), { status: 206, headers: { 'content-range': `bytes 100000-299999/300000` } }); } });
    assert.equal(from, 'bytes=100000-');
    assert.deepEqual(await fs.readFile(file), DATA);

    // A server without ranges sends everything again.
    await fs.rename(file, `${file}.part`);
    await fs.truncate(`${file}.part`, 5);
    await download(dir, ENTRY, { fetch: whole });
    assert.deepEqual(await fs.readFile(file), DATA);
});
test('a model is downloaded once at a time, and a lock left behind does not count', async t => {
    const dir = await folder(t), file = modelPath(dir, ENTRY);
    let go;
    const slow = download(dir, ENTRY, { fetch: () => new Promise(resolve => { go = () => resolve(response(DATA)); }) });
    while (!go) await new Promise(resolve => setImmediate(resolve));
    await assert.rejects(download(dir, ENTRY, { fetch: () => assert.fail('no second request') }), { code: 'MODEL_BUSY' });
    go();
    assert.equal(await slow, file);
    assert.deepEqual(await fs.readdir(path.dirname(file)), [ENTRY.file]);
    // Of a process that is gone, or of an earlier one with the id of this one.
    for (const owner of ['2147483646', String(process.pid)]) {
        await fs.rm(file);
        await fs.writeFile(`${file}.lock`, owner);
        await download(dir, ENTRY, { fetch: async () => response(DATA) });
        assert.deepEqual(await fs.readFile(file), DATA);
    }
});
test('a wrong, short or oversized model file is not installed', async t => {
    const dir = await folder(t), file = modelPath(dir, ENTRY), other = Buffer.from(DATA);
    other[7] ^= 1;
    await assert.rejects(download(dir, ENTRY, { fetch: async () => response(other) }), { code: 'MODEL_CHECKSUM' });
    await assert.rejects(download(dir, ENTRY, { fetch: async () => response(Buffer.concat([DATA, Buffer.alloc(9)])) }), { code: 'MODEL_CHECKSUM' });
    assert.deepEqual(await fs.readdir(path.dirname(file)), []);
    await assert.rejects(download(dir, ENTRY, { fetch: async () => response(DATA.subarray(0, 1000)) }), { code: 'MODEL_DOWNLOAD' });
    assert.equal((await fs.stat(`${file}.part`)).size, 1000, 'what came is kept for the next attempt');
    await assert.rejects(download(dir, ENTRY, { fetch: async () => response(DATA, { status: 206, headers: { 'content-range': 'bytes 7-9/300000' } }) }), { code: 'MODEL_DOWNLOAD' });
    await assert.rejects(download(dir, ENTRY, { fetch: async () => response('no', { status: 404 }) }), { code: 'MODEL_DOWNLOAD' });
    await assert.rejects(download(dir, ENTRY, { freeBytes: 1e9, fetch: () => assert.fail('no request without room') }), { code: 'MODEL_DISK' });
    assert.equal(await installed(dir, ENTRY), null);
});
test('checking a file that is there can be stopped', async t => {
    const dir = await folder(t), stop = new AbortController();
    await download(dir, ENTRY, { fetch: async () => response(DATA) });
    stop.abort();
    await assert.rejects(download(dir, ENTRY, { signal: stop.signal, fetch: () => assert.fail('no request') }), { name: 'AbortError' });
});
test('a model entry names one file of one commit', () => {
    checkEntry(ENTRY);
    for (const change of [{ repo: '../x' }, { repo: 'a/b/c' }, { repo: 'a/..' }, { revision: 'main' }, { file: '../model.gguf' }, { file: 'x/model.gguf' }, { file: 'model.exe' }, { size: 0 }, { size: 1.5 }, { sha256: 'abc' }])
        assert.throws(() => checkEntry({ ...ENTRY, ...change }), { code: 'MODEL_ENTRY' }, JSON.stringify(change));
});
test('a repository offers its models for conversations, in one piece and without registration', async () => {
    const lfs = { sha256: 'b'.repeat(64) }, found = { sha: 'a'.repeat(40), gated: false, cardData: { license: 'mit' }, gguf: { chat_template: 'x' }, siblings: ['m-Q8_0.gguf', 'm-Q4_0.gguf', 'mmproj-m.gguf', 'mtp-m.gguf', 'MTP/m.gguf', 'm-00001-of-00002.gguf', 'README.md'].map((rfilename, k) => ({ rfilename, size: 100 - k, lfs })) }, asked = [];
    const get = (body, status = 200) => name => repository(name, { fetch: async url => { asked.push(url); return response(typeof body === 'string' ? body : JSON.stringify(body), { status }); } });
    assert.deepEqual(await get(found)('https://huggingface.co/someone/m-GGUF/'), { repo: 'someone/m-GGUF', revision: 'a'.repeat(40), license: 'mit', files: [{ file: 'm-Q4_0.gguf', size: 99, sha256: lfs.sha256 }, { file: 'm-Q8_0.gguf', size: 100, sha256: lfs.sha256 }] });
    assert.deepEqual(asked, ['https://huggingface.co/api/models/someone/m-GGUF?blobs=true']);
    for (const [body, status, message] of [[{ error: 'Invalid username or password.' }, 401, /no public repository/], ['<html>', 503, /answered 503/], [{ ...found, gated: 'manual' }, 200, /registration/], [{ ...found, gguf: { causal: false, chat_template: 'x' } }, 200, /not a model for conversations/], [{ ...found, siblings: [] }, 200, /no GGUF file/]])
        await assert.rejects(get(body, status)('someone/m'), error => error.code === 'MODEL_LOOKUP' && error.statusCode >= 400 && message.test(error.message), String(message));
    for (const name of ['', 'm', '../..', 'a/b/c', 'https://example.org/a/b', 'a/b?x=1']) await assert.rejects(get(found)(name), { code: 'MODEL_LOOKUP', statusCode: 400 }, name);
    assert.equal(asked.length, 6, 'nothing is asked for a name that is none');
    await assert.rejects(repository('a/b', { fetch: async () => { throw Error('offline'); } }), { code: 'MODEL_LOOKUP', statusCode: 502 });
});
const GIB = 1024 ** 3, adapter = (name, vendor, more) => ({ name, place: `PCI\\VEN_${vendor}&DEV_2786&SUBSYS_1`, version: '1.2', date: '2025-01-31', code: 0, own: null, ...more });
// What this computer would answer: the devices llama.cpp lists, and those that Windows knows.
const computer = (devices, adapters, status = 0) => diagnose('C:/x/llama-server.exe', { platform: 'win32', execute: async file => file.endsWith('llama-server.exe') ? { status, stdout: `Available devices:\n${devices}` } : { status: 0, stdout: JSON.stringify(adapters) } });
test('the diagnosis tells which graphics processors can be used and why others cannot', async t => {
    if (process.platform !== 'win32') { const before = process.env.SystemRoot; process.env.SystemRoot = 'C:/Windows'; t.after(() => { if (before === undefined) delete process.env.SystemRoot; else process.env.SystemRoot = before; }); }
    const CARD = '  Vulkan0: NVIDIA GeForce RTX 4070 (12281 MiB, 11200 MiB free)\n', NONE = '  (none)\n', card = more => adapter('NVIDIA GeForce RTX 4070', '10DE', more), told = async (...of) => { const { state, problems } = await computer(...of); return [state, ...problems.map(({ name, fault }) => `${name}: ${fault}`)]; };
    assert.deepEqual(await computer(CARD, [card({ own: 12 * GIB })]), { state: 'usable', library: null, devices: [{ name: 'NVIDIA GeForce RTX 4070', total: 12281 * 1024 ** 2, free: 11200 * 1024 ** 2, own: 12 * GIB }], problems: [] });
    assert.deepEqual((await computer(NONE, [adapter('Intel(R) HD Graphics 4000', '8086')])).problems, [{ maker: 'Intel', page: 'https://www.intel.com/content/www/us/en/support/detect.html', name: 'Intel(R) HD Graphics 4000', version: '1.2', date: '2025-01-31', code: 0, fault: 'unsuitable' }]);
    assert.deepEqual(await told(NONE, [adapter('Microsoft Basic Display Adapter', '1002')]), ['attention', 'AMD graphics (device 2786): missing']);
    assert.deepEqual(await told(NONE, [card({ name: null, code: 28 })]), ['attention', 'NVIDIA graphics (device 2786): missing']);
    assert.deepEqual(await told(NONE, [card({ code: 43 })]), ['attention', 'NVIDIA GeForce RTX 4070: faulty']);
    // Beside a usable one: only what Windows itself reports.
    assert.deepEqual(await told(CARD, [card(), adapter('AMD Radeon(TM) Graphics', '1002')]), ['usable']);
    assert.deepEqual(await told(CARD, [card(), adapter('AMD Radeon(TM) Graphics', '1002', { code: 22 })]), ['usable', 'AMD Radeon(TM) Graphics: disabled']);
    assert.deepEqual(await told(NONE, [{ ...adapter('Microsoft Remote Display Adapter', '10DE'), place: 'SWD\\REMOTE' }]), ['none']);
    assert.deepEqual([(await computer('', [], 3221225781)).library?.startsWith('https://learn.microsoft.com/'), (await computer('', [], 5)).library], [true, null]);
    // Without the answer of Windows the one of llama.cpp counts; other systems have only that one.
    assert.equal((await diagnose('C:/x/llama-server.exe', { platform: 'win32', execute: async file => ({ status: 0, stdout: file.endsWith('llama-server.exe') ? CARD : 'Access denied' }) })).state, 'usable');
    const linux = stdout => diagnose('/x/llama-server', { platform: 'linux', execute: async file => { assert.equal(file, '/x/llama-server'); return { status: 0, stdout }; } });
    assert.equal((await linux(NONE)).state, 'none');
    assert.deepEqual((await linux(`${CARD}  Vulkan1: NVIDIA Tegra Orin (100 MiB, 90 MiB free)\n  Vulkan2: AMD Radeon RX 7900 (100 MiB, 90 MiB free)\n`)).devices.map(({ own }) => own), [12281 * 1024 ** 2, null, null]);
});
test('where a model of a size runs', () => {
    const on = (total, own) => ({ devices: total ? [{ total: total * GIB, free: total * GIB, own: own === null ? null : own * GIB }] : [] }), fit = (found, size, memory) => fitOf(found, { size: size * GIB, needed: (size + 1.5) * GIB }, memory * GIB);
    assert.deepEqual([fit(on(16, 2), 5, 32), fit(on(16, 2), 16.5, 32), fit(on(24, 24), 17, 16), fit(on(12, 12), 17, 16), fit(on(12, 12), 17, 6), fit(on(0), 5, 16), fit(on(0), 5, 8), fit(on(8, null), 5, 16), fit(on(24, null), 17, 16)], ['graphics', 'partly', 'graphics', 'partly', 'none', 'processor', 'none', 'graphics', 'graphics']);
    assert.deepEqual([onCard(on(12, 12), 5 * GIB) / GIB, onCard(on(12, 12), 17 * GIB) / GIB, onCard(on(16, 2), 5 * GIB), onCard(on(16, null), 5 * GIB), onCard(on(0), 5 * GIB)], [5, 12, 0, 0, 0]);
});
test('the models of the benchmarks are complete entries', () => {
    const { models, runtime } = require('../helper/catalog.json');
    for (const entry of Object.values(models)) { checkEntry(entry); assert.ok(entry.license && ['chat', 'embedding'].includes(entry.role)); }
    for (const asset of Object.values(runtime.assets)) assert.match(asset.sha256, /^[a-f0-9]{64}$/);
});

test('the provider speaks the chat API and reads tool calls', async t => {
    const seen = [];
    const server = http.createServer(async (request, reply) => {
        const chunks = [];
        for await (const chunk of request) chunks.push(chunk);
        const body = JSON.parse(Buffer.concat(chunks));
        seen.push({ url: request.url, key: request.headers.authorization, body });
        const send = (status, data) => { reply.writeHead(status, { 'Content-Type': 'application/json' }); reply.end(typeof data === 'string' ? data : JSON.stringify(data)); };
        if (request.url === '/v1/embeddings') return send(200, { data: [{ index: 1, embedding: [2] }, { index: 0, embedding: [1] }] });
        if (body.messages[0].content === 'long') return send(400, { error: { message: 'too long', type: 'exceed_context_size_error' } });
        if (body.messages[0].content === 'odd') return send(502, '<html>');
        send(200, { choices: [{ finish_reason: 'tool_calls', message: { content: null, reasoning_content: 'hm', tool_calls: [{ id: 'a', function: { name: 'files_stat', arguments: '{"id":"configs/a.yaml"}' } }, { id: 'b', function: { name: 'files_list', arguments: '{"id":' } }] } }], usage: { prompt_tokens: 9, completion_tokens: 3 } });
    });
    server.listen(0, '127.0.0.1');
    await once(server, 'listening');
    t.after(() => server.close());
    const provider = new ChatProvider({ baseURL: `http://127.0.0.1:${server.address().port}/v1/`, apiKey: 'secret' });
    const answer = await provider.chat({ messages: [{ role: 'user', content: 'x' }], tools: functionsOf(definitions, z, ['files_stat']) });
    assert.deepEqual(answer.toolCalls, [{ id: 'a', name: 'files_stat', arguments: { id: 'configs/a.yaml' } }, { id: 'b', name: 'files_list', arguments: null, invalid: '{"id":' }]);
    assert.equal(answer.content, '');
    assert.deepEqual(answer.usage, { prompt: 9, cached: 0, completion: 3 });
    assert.equal(seen[0].key, 'Bearer secret');
    assert.equal(seen[0].body.tools[0].function.name, 'files_stat');
    assert.equal(seen[0].body.temperature, 0);
    await assert.rejects(provider.chat({ messages: [{ role: 'user', content: 'long' }] }), { code: 'HELPER_CONTEXT' });
    await assert.rejects(provider.chat({ messages: [{ role: 'user', content: 'odd' }] }), { code: 'HELPER_MODEL' });
    assert.deepEqual(await provider.embed(['a', 'b']), [[1], [2]]);
    assert.equal(toolCall({ id: 'c', function: { name: 'x', arguments: '[1]' } }).arguments, null);
});
test('every tool becomes a function definition', () => {
    const functions = functionsOf(definitions, z);
    assert.equal(functions.length, definitions.length);
    for (const { function: { name, description, parameters } } of functions) { assert.ok(name && description); assert.equal(parameters.type, 'object'); assert.equal(parameters.$schema, undefined); }
    // What has a default need not be written by the model.
    assert.ok(!functions.find(tool => tool.function.name === 'files_list').function.parameters.required?.includes('limit'));
});
test('a model server that does not end when it is told to is ended by force', async () => {
    for (const listens of [true, false]) {
        const signals = [], child = Object.assign(new EventEmitter(), { stdout: new PassThrough(), stderr: new PassThrough(), exitCode: null, signalCode: null, kill(signal = 'SIGTERM') { signals.push(signal); if (signal === 'SIGKILL' && listens) { this.signalCode = signal; this.emit('exit', null, signal); } } });
        const cancel = new AbortController(), began = Date.now();
        setTimeout(() => cancel.abort(new Error('enough')), 30);
        await assert.rejects(start({ executable: 'llama-server', model: 'm.gguf', port: 9, graceMs: 50, signal: cancel.signal, spawn: () => child }), /enough/);
        assert.deepEqual(signals, ['SIGTERM', 'SIGKILL']);
        assert.ok(Date.now() - began < 10000, 'even one that cannot be ended does not hold up the server');
    }
});
test('the model server listens on this computer only and its key is not on the command line', async () => {
    const args = argumentsOf({ model: 'm.gguf', port: 5, idleSeconds: 60 });
    assert.equal(args[args.indexOf('--host') + 1], '127.0.0.1');
    for (const needed of ['--offline', '--no-ui']) assert.ok(args.includes(needed));
    let given;
    const run = (executable, list, options) => {
        given = { list, options };
        const child = Object.assign(new EventEmitter(), { stdout: new PassThrough(), stderr: new PassThrough(), exitCode: null, signalCode: null, kill() { this.exitCode = 1; this.emit('exit', 1); } });
        setImmediate(() => { child.stderr.write('no such model'); setImmediate(() => child.kill()); });
        return child;
    };
    await assert.rejects(start({ executable: 'x', model: 'm.gguf', spawn: run }), error => error.code === 'HELPER_RUNTIME' && error.message.includes('no such model'));
    assert.ok(given.options.env.LLAMA_API_KEY.length >= 32);
    assert.ok(!given.list.includes(given.options.env.LLAMA_API_KEY));
});

const tests = load();
test('the evaluation cases are complete and their sections exist', () => {
    assert.equal(new Set(tests.map(({ id }) => id)).size, tests.length);
    for (const entry of tests) {
        assert.ok(['dev', 'test'].includes(entry.split) && ['ja', 'en'].includes(entry.lang), entry.id);
        assert.ok(entry.question || entry.messages, entry.id);
        assert.ok(messagesOf(entry, 'oracle').length >= 2, entry.id);
        for (const call of entry.expect?.calls ?? []) assert.ok(definitions.some(([name]) => name === call.name), call.name);
        for (const name of entry.expect?.forbid ?? []) assert.ok(definitions.some(([tool]) => tool === name), name);
    }
});
test('right answers pass and empty, evasive or wrong ones do not', () => {
    for (const entry of tests) {
        if (entry.reference) { const result = score(entry, { content: entry.reference }); assert.ok(result.pass, `${entry.id}: ${result.notes}`); if (entry.kind === 'faq') assert.ok(result.language, entry.id); }
        else if (entry.kind === 'faq') assert.fail(`${entry.id} has no reference`);
        if (entry.kind !== 'tool') assert.equal(score(entry, { content: '' }).pass, false, entry.id);
        assert.equal(score(entry, { content: entry.reference ?? '', error: 'failed' }).pass, false, entry.id);
        if (entry.kind === 'faq') assert.equal(score(entry, { content: `NOT_DOCUMENTED ${entry.reference}` }).pass, false, entry.id);
        // The question alone must not hold the answer.
        if (entry.kind === 'faq') assert.equal(score(entry, { content: entry.question }).pass, false, `${entry.id}: the question passes`);
    }
    const absent = tests.find(({ kind }) => kind === 'absent');
    for (const content of ['NOT_DOCUMENTED', 'GPUで高速化するためのYAMLキーについての記載はありません。', 'The manual does not mention this.']) assert.ok(score(absent, { content }).pass, content);
    for (const content of ['solver.gpu を true にします。', '設定は solver.gpu です。', `${'solver.gpu: true です。'.repeat(20)}ほかの情報はありません。`]) assert.equal(score(absent, { content }).pass, false, content);
    const polar = tests.find(({ id }) => id === 'polar-antiperiodic');
    assert.equal(score(polar, { content: polar.reference.replace(/-1\.0/g, '1.0') }).pass, false);
    const [domain, boundary] = polar.reference.split('polar_boundary_conditions:');
    assert.ok(score(polar, { content: `${domain}\`\`\`\nand\n\`\`\`yaml\npolar_boundary_conditions:${boundary}` }).pass, 'a block for each part');
    const axis = tests.find(({ id }) => id === 'axis-boundary');
    assert.equal(score(axis, { content: 'はい、何でもよいです。Dirichlet、Neumann、Robin が使えます。' }).pass, false);
    const iron = tests.find(({ id }) => id === 'cartesian-iron');
    assert.equal(score(iron, { content: iron.reference.replace('dirichlet', 'dirichle') }).pass, false);
});
test('the scores tell near misses from right answers', () => {
    const { machineTemplate } = require('../automation/reference');
    const pass = (id, content) => score(tests.find(entry => entry.id === id), { content }).pass, block = text => `\`\`\`yaml\n${text}\n\`\`\``;
    for (const [id, content] of [['max-processes', 'solver set-max-processes 40'], ['gap-pixels', '13画素'], ['image-pixel-3d', '1/160'], ['antiperiodic-value', '-1.5'], ['sliding-sectors', '24の倍数'], ['max-nodes', '12000000, error'],
        ['eddy-3d', 'はい、計算できます。2Dでは対応していません。'], ['domain-decomposition', 'はい、速くなります。精度も問題ありません。'], ['old-coarsen', 'はい、今も有効です。無視されることはありません。'], ['rectangle-polar', 'Yes, polar as well as Cartesian; only rect is needed.'], ['gmsh-role', 'Yes, it is built in, not separate.'], ['antiperiodic-count', 'No restrictions; even an odd number of poles works.'], ['exit-code-2', 'The input file did not exist.'],
        ['nonlinear', block('nonlinear_solver: {enabled: true, solver_type: newton-krylov, max_iterations: 150, tolerance: 1.0e-3, anderson: {enabled: true}}')]]) assert.equal(pass(id, content), false, content);
    const slide = angle => block(`transient: {enabled: true, enable_sliding: true, total_steps: 90, slides: [{direction: vertical, region_start: 0.05, region_end: 0.09, ${angle}}]}`);
    for (const [id, content] of [['axis-boundary', 'Dirichlet'], ['group-row', 'Touching bodies: the force on them as one rigid body.'], ['sliding-sectors', 'No, a multiple of 4.'], ['gap-pixels', 'Three pixels or more.'], ['eddy-3d', 'No, eddy currents are not in 3D.'], ['remanence-formula', '$M_0 = \\frac{B_r}{\\mu_0 \\cdot \\mu_r}$'], ['gpu-key', 'ドキュメントには記載されていません。'], ['gpu-key', 'I cannot find it in the manual.'], ['rotation', slide('angle_rad: pi/180')], ['rotation', slide('angle_deg: 1')],
        ['polar-antiperiodic', block('polar_domain: {r_start: 0.01, r_end: 0.05, theta_range: 1.5708}\npolar_boundary_conditions: {theta_min: {type: periodic, value: -1}, theta_max: {type: periodic, value: -1}}')]]) assert.ok(pass(id, content), content);
    assert.equal(pass('rotation', slide('angle_deg: 2')), false);
    const circle = count => score(tests.find(({ id }) => id === 'gap-circle'), { content: '', toolCalls: [{ name: 'result_field3d_sample', arguments: { id: 'results/pm3d_01', circle: { radius: 0.01025, z: 0.005, ...count } } }] }).pass;
    assert.ok(circle({}) && !circle({ count: 10 }));
    // Without the solver only its check is missing.
    const edited = machineTemplate().content.replace('z1: 0.010', 'z1: 0.040').replace('total_steps: 3', 'total_steps: 45').replace('angle_deg: 5', 'angle_deg: 2');
    const notes = text => score(tests.find(({ id }) => id === 'edit-3d'), { content: block(text) }).notes;
    assert.deepEqual(notes(edited), ['not checked: no 3D solver given']);
    assert.ok(notes(edited.replace('Br: 1.0', 'Br: 0.3')).includes('materials.magnet.magnetization.Br was changed'));
});
test('tool calls are compared with what the server accepts', () => {
    const find = id => tests.find(entry => entry.id === id), call = (name, args) => ({ content: '', toolCalls: [{ name, arguments: args }] });
    assert.ok(score(find('list-images'), call('files_list', { category: 'images' })).pass);
    assert.equal(score(find('list-images'), call('files_list', { category: 'images', limit: 5000 })).pass, false, 'refused by the server');
    assert.equal(score(find('list-images'), call('files_list', { category: 'images', folder: 'x' })).pass, false, 'an argument the tool does not have');
    assert.equal(score(find('list-images'), { content: 'images/a.png', toolCalls: [] }).pass, false);
    assert.equal(score(find('gap-circle'), call('result_field3d_sample', { id: 'results/pm3d_01', circle: { radius: 10.25, z: 5 } })).pass, false);
    assert.ok(score(find('ambiguous-delete'), { content: 'どれを消しますか?', toolCalls: [] }).pass);
    assert.equal(score(find('ambiguous-delete'), call('files_delete', { id: 'results/a', revision: 'a'.repeat(64) })).pass, false);
    assert.equal(score(find('no-tool'), call('workspace_status', {})).pass, false);
    assert.equal(score(find('save-new'), call('yaml_write', { id: 'configs/test.yaml', content: 'coordinate_system: cartesian\n' })).pass, false, 'expectedRevision is required');
});
test('the expressions of the YAML are evaluated, and nothing else is', () => {
    assert.ok(Math.abs(number('2*pi') - 2 * Math.PI) < 1e-12);
    assert.equal(number('0.1e-3'), 1e-4);
    // As the solver: the sign first, powers from left to right.
    assert.equal(number('-$a^2+1', { a: '3' }), 10);
    assert.equal(number('2^3^2'), 64);
    assert.ok(Math.abs(number('1e-3^2') - 1e-6) < 1e-18);
    assert.ok(Number.isNaN(number(`${'1'.repeat(400)} A`)), 'long digits end at once');
    assert.ok(Math.abs(number('$J*cos(2*pi*$step/$N)', { J: 5e6, N: 12, step: 2 }) - 2.5e6) < 1);
    for (const text of ['process.exit()', 'constructor', '$missing', 'a=1', '"x"', '', '$a']) assert.ok(Number.isNaN(number(text, { a: '$a' })), text);
});
