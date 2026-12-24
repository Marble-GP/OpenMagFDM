'use strict';
// The helper's agent against a model server that says what the test wants, also what a broken or misled model would say.
const test = require('node:test');
const assert = require('node:assert/strict');
const http = require('node:http');
const { once } = require('node:events');
const { Helper, Conversation, stuck, queryOf } = require('../helper/agent');
const { Policy, Approvals } = require('../helper/policy');
const { applyEdits } = require('../helper/edits');
const { TOOLS, offered, problemsOf, yamlIn } = require('../helper/tools');
const { languageModel } = require('../helper/model');
const { Retrieval } = require('../helper/retrieval');
const { machineTemplate } = require('../automation/reference');

const REVISION = 'a'.repeat(64), OTHER = 'b'.repeat(64);
let number = 0;
const call = (name, args, id = `call_${++number}`) => ({ id, type: 'function', function: { name, arguments: typeof args === 'string' ? args : JSON.stringify(args) } });
// task: how the server sorts every message; those requests are counted apart. script: one entry per request: {thinks, text, calls}, 'hang', {status, error}. The last one repeats.
async function world(t, script, { task = 'operation', policy, limits, files = {}, approvals } = {}) {
    const sorting = [], seen = [], log = [], stored = new Map(Object.entries(files));
    const server = http.createServer(async (request, response) => {
        let body = '';
        for await (const chunk of request) body += chunk;
        body = JSON.parse(body);
        if (/^Sort the last message/.test(body.messages[0].content)) {
            sorting.push(body);
            response.writeHead(200, { 'content-type': 'application/json' });
            return response.end(JSON.stringify({ id: 's', object: 'chat.completion', created: 1, model: 'm', choices: [{ index: 0, message: { role: 'assistant', content: task }, finish_reason: 'stop' }] }));
        }
        seen.push(body);
        const next = script.length > 1 ? script.shift() : script[0];
        if (next === 'hang') return;
        if (next.status) { response.writeHead(next.status, { 'content-type': 'application/json' }); return response.end(JSON.stringify({ error: { message: next.error } })); }
        response.writeHead(200, { 'content-type': 'text/event-stream' });
        const send = (delta, finish = null) => response.write(`data: ${JSON.stringify({ id: `x${seen.length}`, object: 'chat.completion.chunk', created: 1, model: 'm', choices: [{ index: 0, delta, finish_reason: finish }] })}\n\n`);
        if (next.thinks) send({ reasoning_content: next.thinks });
        for (const piece of (next.text ?? '').match(/[\s\S]{1,300}/g) ?? []) send({ content: piece });
        next.calls?.forEach((entry, index) => send({ tool_calls: [{ index, ...entry }] }));
        send({}, next.finish ?? (next.calls ? 'tool_calls' : 'stop'));
        response.end('data: [DONE]\n\n');
    });
    server.listen(0, '127.0.0.1');
    await once(server, 'listening');
    t.after(() => { server.closeAllConnections(); server.close(); });
    const operate = async (name, input, permission, user) => {
        log.push([name, input, permission, user]);
        if (name === 'files_stat') return stored.has(input.id) ? { data: { id: input.id, revision: stored.get(input.id).revision } } : { error: { code: 'NOT_FOUND', message: 'No such file' } };
        if (name === 'files_read') return { data: { id: input.id, content: stored.get(input.id).content } };
        if (input.revision && input.revision !== stored.get(input.id)?.revision) return { error: { code: 'REVISION_CONFLICT', message: 'The file changed' } };
        return { data: { ok: true } };
    };
    const retrieval = new Retrieval([{ id: 'p', document: 'CONFIGURATION.md', section: 'Mesh', path: ['Mesh'], text: 'mesh.dx is the pixel size in metres.' }]);
    await retrieval.prepare();
    const helper = new Helper({ server: { baseURL: `http://127.0.0.1:${server.address().port}/v1`, apiKey: 'k' }, retrieval, operate, policy, limits, approvals });
    const conversation = new Conversation('user_a');
    const all = async stream => { const events = []; for await (const event of stream) events.push(event); return events; };
    return { helper, conversation, sorting, seen, log, stored, changes: () => log.filter(([, , permission]) => permission !== 'read'), say: (text, options) => all(helper.send(conversation, text, options)), decide: decisions => all(helper.decide(conversation, decisions)) };
}
const last = events => events.at(-1), asked = events => events.filter(({ type }) => type === 'approval'), told = seen => JSON.stringify(seen.at(-1).messages);
const DRAFT = call('yaml_draft', { start: 'cartesian', edits: [{ path: 'mesh.dx', value: 1e-4 }] });
const save = () => call('yaml_save', { id: 'configs/new.yaml' });

test('a question is answered from the manuals, with its sources and its thoughts apart', async t => {
    const w = await world(t, [{ thinks: 'The text says metres.', text: 'In metres.' }, { text: 'Yes.' }], { task: 'question' });
    const events = await w.say('Which unit has mesh.dx?');
    assert.deepEqual(events.map(({ type }) => type), ['sorting', 'task', 'searching', 'sources', 'thinking', 'text', 'done']);
    assert.deepEqual(events[3].sources, [{ document: 'CONFIGURATION.md', section: 'Mesh' }]);
    assert.equal(last(events).documented, true);
    const [request] = w.seen;
    assert.equal(request.tools, undefined, 'a question has no tools');
    assert.equal(w.sorting[0].thinking_budget_tokens, 0);
    assert.match(request.messages.at(-1).content, /pixel size in metres[\s\S]*Which unit/);
    assert.equal(request.thinking_budget_tokens, 512);
    assert.equal(request.chat_template_kwargs.enable_thinking, true);
    // Later turns hold the question and the answer, but neither the excerpts nor the thoughts.
    await w.say('Really?');
    assert.deepEqual(w.seen[1].messages.slice(1, 3).map(({ role, content, reasoning_content: thoughts }) => [role, content, thoughts]), [['user', 'Which unit has mesh.dx?', undefined], ['assistant', 'In metres.', undefined]]);
    const unknown = await world(t, [{ text: 'NOT_DOCUMENTED' }], { task: 'I think' });
    const events2 = await unknown.say('Where is the phone app?');
    assert.deepEqual([events2[1].task, last(events2).documented], ['question', false], 'what cannot be sorted is a question');
});
test('a question sorted as an operation is answered from the manuals after all', async t => {
    const w = await world(t, [{ text: 'NOT_DOCUMENTED' }, { text: 'In metres.' }]);
    const events = await w.say('Which unit has mesh.dx?');
    assert.deepEqual(events.filter(({ type }) => type === 'task').map(({ task }) => task), ['operation', 'question']);
    assert.equal(last(events).documented, true);
    assert.match(w.seen[1].messages.at(-1).content, /pixel size in metres/);
    assert.equal(w.conversation.turns.length, 1);
});
test('reading runs at once, a change waits for the user and then runs once, as it was shown', async t => {
    const w = await world(t, [{ calls: [DRAFT] }, { calls: [save()] }, { text: 'Saved.' }], { task: 'configuration' });
    const events = await w.say('Make a cartesian configuration with 0.1 mm pixels, configs/new.yaml');
    assert.equal(last(events).type, 'waiting');
    assert.deepEqual(w.changes(), []);
    assert.match(events.find(({ type }) => type === 'draft').yaml, /dx: 0\.0001/);
    assert.deepEqual([w.seen[0].tool_choice, w.seen[0].tools.map(entry => entry.function.name)], ['required', ['yaml_draft']], 'it begins with a draft');
    assert.equal(w.seen[1].tool_choice, 'auto');
    const [request] = asked(events);
    assert.equal(request.tool, 'yaml_write');
    assert.equal(request.input.expectedRevision, null);
    // What changes after the request does not change what was approved.
    w.conversation.draft = 'evil: true\n';
    const after = await w.decide({ [request.id]: true });
    assert.equal(last(after).type, 'done');
    assert.deepEqual(w.changes().map(([name, input, permission, user]) => [name, input.id, permission, user]), [['yaml_write', 'configs/new.yaml', 'edit', 'user_a']]);
    assert.match(w.changes()[0][1].content, /dx: 0\.0001/);
    await assert.rejects(w.decide({ [request.id]: true }), { code: 'HELPER_APPROVAL' });
    assert.equal(w.changes().length, 1);
});
test('a refused change does not run and the model learns of it', async t => {
    const w = await world(t, [{ calls: [DRAFT] }, { calls: [save()] }, { text: 'Not saved.' }]);
    const [request] = asked(await w.say('save it'));
    assert.equal(last(await w.decide({ [request.id]: false })).type, 'done');
    assert.deepEqual(w.changes(), []);
    assert.match(told(w.seen), /refused/);
});
test('each of several changes needs its own approval', async t => {
    const files = { 'configs/a.yaml': { revision: REVISION }, 'configs/b.yaml': { revision: OTHER } };
    const w = await world(t, [{ calls: [call('files_rename', { id: 'configs/a.yaml', targetId: 'configs/a2.yaml' }), call('files_rename', { id: 'configs/b.yaml', targetId: 'configs/b2.yaml' })] }, { text: 'Done.' }], { files });
    const requests = asked(await w.say('rename both'));
    assert.equal(requests.length, 2);
    await assert.rejects(w.decide({ other: true }), { code: 'HELPER_APPROVAL' });
    await w.decide({ [requests[0].id]: true });
    assert.deepEqual(w.changes().map(([, input]) => input), [{ id: 'configs/a.yaml', revision: REVISION, targetId: 'configs/a2.yaml' }]);
});
test('another user, an expired request and a changed file get nothing done', async t => {
    let time = 1e6;
    const files = () => ({ 'configs/a.yaml': { revision: REVISION } }), rename = () => ({ calls: [call('files_rename', { id: 'configs/a.yaml', targetId: 'configs/c.yaml' })] });
    const late = await world(t, [rename(), { text: 'Too late.' }], { files: files(), approvals: new Approvals({ now: () => time }) });
    const [request] = asked(await late.say('rename'));
    assert.throws(() => late.helper.approvals.decide(request.id, { conversation: late.conversation.id, user: 'user_b', approved: true }), { code: 'HELPER_APPROVAL' });
    time += 11 * 60 * 1000;
    await late.decide({ [request.id]: true });
    assert.deepEqual(late.changes(), []);
    assert.match(told(late.seen), /expired/);
    const changed = await world(t, [rename(), { text: 'It changed.' }], { files: files() });
    const [second] = asked(await changed.say('rename'));
    changed.stored.set('configs/a.yaml', { revision: OTHER });
    await changed.decide({ [second.id]: true });
    assert.match(told(changed.seen), /REVISION_CONFLICT/);
});
test('an operation without approval cannot run, whatever the framework does', async t => {
    const w = await world(t, [{ text: '' }], { files: { 'configs/a.yaml': { revision: REVISION } } });
    const turn = { prepared: new Map(), calls: new Map(), done: [] };
    const { tools, toolApproval } = w.helper.toolsFor(w.conversation, turn, () => {});
    const input = { id: 'configs/a.yaml', targetId: 'configs/z.yaml' };
    await assert.rejects(tools.files_rename.execute(input, { toolCallId: 'never-asked' }), /HELPER_APPROVAL/);
    assert.equal(await toolApproval.files_rename(input, { toolCallId: 'asked' }), 'user-approval');
    await assert.rejects(tools.files_rename.execute({ ...input, targetId: 'configs/y.yaml' }, { toolCallId: 'asked' }), /HELPER_APPROVAL/);
    assert.deepEqual(w.changes(), []);
    const [{ id }] = w.helper.approvals.waiting(w.conversation.id);
    w.helper.approvals.decide(id, { conversation: w.conversation.id, user: 'user_a', approved: true });
    // Other arguments than the approved ones have no effect, and a second run is refused.
    await tools.files_rename.execute({ ...input, targetId: 'configs/x.yaml' }, { toolCallId: 'asked' });
    assert.deepEqual(w.changes().map(([, { targetId }]) => targetId), ['configs/z.yaml']);
    await assert.rejects(tools.files_rename.execute(input, { toolCallId: 'asked' }), /HELPER_APPROVAL/);
    assert.equal(w.changes().length, 1);
});
test('deleting and replacing are off until the user allows them, and then still ask', async t => {
    const files = { 'configs/new.yaml': { revision: REVISION, content: 'a: 1\n' } };
    const off = await world(t, [{ calls: [call('files_delete', { id: 'configs/new.yaml' })] }, { calls: [DRAFT] }, { calls: [save()] }, { text: 'I cannot.' }], { files });
    const events = await off.say('delete it, or overwrite it');
    assert.equal(last(events).type, 'done');
    assert.deepEqual(off.changes(), []);
    assert.ok(!off.seen[0].tools.some(({ function: { name } }) => name === 'files_delete'));
    assert.match(told(off.seen), /save under a new name/);
    const on = await world(t, [{ calls: [call('files_delete', { id: 'configs/new.yaml' })] }, { text: 'Deleted.' }], { files, policy: new Policy({ delete: 'ask', replace: 'ask' }) });
    const [request] = asked(await on.say('delete configs/new.yaml'));
    assert.deepEqual(request.input, { id: 'configs/new.yaml', revision: REVISION });
    await on.decide({ [request.id]: true });
    assert.deepEqual(on.changes().map(([name]) => name), ['files_delete']);
    assert.throws(() => new Policy({ delete: 'auto' }), { code: 'INVALID_INPUT' });
    assert.throws(() => new Policy({ everything: 'ask' }), { code: 'INVALID_INPUT' });
});
test('wrong calls are told to the model and never carried out', async t => {
    for (const [wrong, reason] of [[call('rm_all', {}), /rm_all/], [call('files_rename', { id: 'configs/a.yaml', targetId: 'configs/b.yaml', force: true }), /force|unrecognized/i], [call('files_rename', '{"id": '), /./], [call('files_rename', { id: 'configs/none.yaml', targetId: 'configs/b.yaml' }), /NOT_FOUND/], [call('yaml_save', { id: '../../secret.yaml' }), /./]]) {
        const w = await world(t, [{ calls: [wrong] }, { text: 'I see.' }]);
        const events = await w.say('do it');
        assert.equal(last(events).type, 'done', wrong.function.name);
        assert.deepEqual([asked(events), w.changes()], [[], []]);
        assert.match(told(w.seen), reason);
    }
});
test('a turn has an end: steps, repeated calls, loops in the text, time and the user', async t => {
    const steps = await world(t, [{ calls: [call('files_list', { category: 'configs' })] }], { limits: { steps: 5 } });
    assert.deepEqual(last(await steps.say('look')), { type: 'stopped', reason: 'steps' }, 'a model that goes on calling');
    assert.equal(steps.seen.length, 5);
    assert.equal(steps.seen.at(-1).tool_choice, 'none');
    assert.equal(steps.log.length, 2, 'the third equal call is refused');
    assert.match(told(steps.seen), /REPEATED/);
    const loop = await world(t, [{ text: `Start. ${'# the same comment again\n'.repeat(400)}` }, { text: 'Fresh.' }]);
    assert.deepEqual(last(await loop.say('write')), { type: 'stopped', reason: 'repetition' });
    assert.equal(last(await loop.say('again')).type, 'done');
    const slow = await world(t, ['hang'], { limits: { turnMs: 150 } });
    assert.deepEqual(last(await slow.say('hello')), { type: 'stopped', reason: 'time' });
    const user = await world(t, ['hang', { text: 'Here.' }]), stop = new AbortController();
    setTimeout(() => stop.abort(), 100);
    const first = user.say('hello', { signal: stop.signal });
    await new Promise(resolve => setImmediate(resolve));
    await assert.rejects(user.say('more'), { code: 'HELPER_BUSY' });
    assert.deepEqual(last(await first), { type: 'stopped', reason: 'user' });
    assert.equal(last(await user.say('and now?')).type, 'done');
    assert.match(told(user.seen), /stopped the answer/);
});
test('a new message drops an open request, and a failing server leaves the conversation usable', async t => {
    const files = { 'configs/a.yaml': { revision: REVISION } };
    const w = await world(t, [{ calls: [call('files_rename', { id: 'configs/a.yaml', targetId: 'configs/b.yaml' })] }, { text: 'Fine.' }], { files });
    const [request] = asked(await w.say('rename'));
    assert.equal(last(await w.say('forget it')).type, 'done');
    await assert.rejects(w.decide({ [request.id]: true }), { code: 'HELPER_APPROVAL' });
    assert.deepEqual(w.changes(), []);
    const broken = await world(t, [{ status: 400, error: 'the request exceeds the available context size' }, { status: 500, error: 'out of memory' }, { text: 'Back.' }]);
    const printed = t.mock.method(console, 'error', () => {});
    await assert.rejects(broken.say('a'), { code: 'HELPER_CONTEXT' });
    await assert.rejects(broken.say('b'), { code: 'HELPER_MODEL' });
    assert.equal(printed.mock.callCount(), 0, 'nothing of the conversation goes to the log of the server');
    assert.equal(last(await broken.say('c')).type, 'done');
});
test('the YAML in a message is the draft that is changed', async t => {
    const w = await world(t, [{ calls: [call('yaml_draft', { edits: [{ path: 'mesh.dx', value: 2e-4 }, { path: 'mesh.dz', value: 1 }] })] }, { text: 'Changed.' }, { calls: [call('yaml_draft', { start: 'empty', edits: [{ path: 'mesh.dx', value: 1e-3 }] }), call('yaml_draft', { start: 'empty', edits: [{ path: 'mesh.dy', value: 1e-3 }] })] }, { text: 'Anew.' }], { task: 'configuration' });
    await w.say('Set dx to 0.2 mm:\n```yaml\nmesh: {dx: 0.1e-3, dy: 0.1e-3}  # size\n```');
    assert.equal(w.conversation.draft, 'mesh: {dx: 0.0002, dy: 0.1e-3, dz: 1} # size\n');
    assert.match(told(w.seen), /mesh\.dz: there is no such key/);
    const properties = request => request.tools.find(entry => entry.function.name === 'yaml_draft').function.parameters.properties;
    assert.deepEqual(Object.keys(properties(w.seen[0])), ['edits'], 'the YAML of the message leaves no choice where to start');
    await w.say('Now a new one with 1 mm pixels');
    assert.ok(properties(w.seen[2]).start.enum.includes('draft'));
    assert.equal(w.conversation.draft, 'mesh:\n  dx: 0.001\n  dy: 0.001\n', 'the second call of a turn goes on with the first');
});
test('calls of one step work on one draft, and it is saved only when it is finished', async t => {
    const files = { 'configs/a.yaml': { revision: REVISION, content: 'mesh: {dx: 1, dy: 1}\n' } }, edit = (key, value) => call('yaml_draft', { start: 'file', file: 'configs/a.yaml', edits: [{ path: `mesh.${key}`, value }] });
    const w = await world(t, [{ calls: [edit('dx', 5), edit('dy', 6), save()] }, { calls: [save()] }, { text: 'Saved.' }], { files });
    w.conversation.draft = 'old: true\n';
    const requests = asked(await w.say('change both and save'));
    assert.equal(w.conversation.draft, 'mesh: {dx: 5, dy: 6}\n');
    assert.deepEqual(requests.map(({ input }) => input.content), ['mesh: {dx: 5, dy: 6}\n']);
    assert.match(told(w.seen), /DRAFT_CHANGING/);
});
test('a turn that ends in the middle: a running operation is told, and nobody writes for a reader who left', async t => {
    const files = { 'configs/a.yaml': { revision: REVISION } }, stop = new AbortController();
    const w = await world(t, [{ calls: [call('files_rename', { id: 'configs/a.yaml', targetId: 'configs/b.yaml' })] }, { text: 'Done.' }], { files });
    const [request] = asked(await w.say('rename')), operate = w.helper.operate;
    w.helper.operate = async (...input) => { stop.abort(); await new Promise(resolve => setTimeout(resolve, 100)); return operate(...input); };
    const events = [];
    for await (const event of w.helper.decide(w.conversation, { [request.id]: true }, { signal: stop.signal })) events.push(event);
    assert.deepEqual(last(events), { type: 'stopped', reason: 'user' });
    assert.match(w.conversation.turns.at(-1)[1].content, /files_rename configs\/a\.yaml/);
    const left = await world(t, [{ text: 'word '.repeat(500) }]);
    for await (const event of left.helper.send(left.conversation, 'hello')) if (event.type === 'text') break;
    assert.deepEqual([left.conversation.open, left.conversation.busy], [null, false]);
    assert.match(left.conversation.turns.at(-1)[1].content, /left before/);
});
test('long turns, long drafts and long manual sections are shortened, not lost', async t => {
    const files = { 'configs/a.yaml': { revision: REVISION, content: 'z'.repeat(6000) }, 'configs/b.yaml': { revision: OTHER, content: 'z'.repeat(6000) } }, read = id => call('files_read', { id });
    const w = await world(t, [{ calls: [read('configs/a.yaml'), read('configs/b.yaml')] }, { text: 'They are equal.' }, { text: 'Fine.' }], { files });
    await w.say('compare a and b');
    await w.say('thanks');
    assert.deepEqual(w.seen.at(-1).messages.slice(1, 3).map(({ content }) => content), ['compare a and b', 'They are equal.']);
    const d = await world(t, [{ text: 'Fine.' }], { task: 'configuration' });
    d.conversation.draft = `a: ${'x'.repeat(90000)}\n`;
    await d.say('go on').catch(() => {});
    assert.ok(told(d.seen).length < 20000);
    const manual = TOOLS.find(({ name }) => name === 'config_reference').fit({ content: 'm'.repeat(9000), nextOffset: null }, { offset: 100 });
    assert.deepEqual([manual.content.length, manual.nextOffset], [6000, 6100]);
});
test('an answer that was cut off is not complete, and the conversation goes on', async t => {
    const w = await world(t, [{ text: 'Half an', calls: [call('files_list', { category: 'configs' })], finish: 'length' }, { text: 'Fine.' }]);
    assert.deepEqual(last(await w.say('look')), { type: 'stopped', reason: 'length' });
    assert.equal(last(await w.say('go on')).type, 'done');
    assert.match(told(w.seen), /Half an[\s\S]*cut off/);
});
test('the search can be stopped, and a lost connection is known as one', async t => {
    const { disconnected } = require('../../tools/helper/eval/run.cjs');
    const w = await world(t, [{ text: 'Fine.' }], { task: 'question' }), stop = new AbortController();
    w.helper.retrieval = { passages: [], search: () => new Promise(() => {}) };
    setTimeout(() => stop.abort(), 50);
    assert.deepEqual(last(await w.say('what?', { signal: stop.signal })), { type: 'stopped', reason: 'user' });
    assert.equal(w.conversation.busy, false);
    const nobody = new Helper({ server: { baseURL: 'http://127.0.0.1:1/v1' }, retrieval: { passages: [], search: async () => [] }, operate: async () => ({ data: {} }) });
    await assert.rejects(async () => { for await (const event of nobody.send(new Conversation('user_a'), 'hello')) assert.ok(event); }, e => e.code === 'HELPER_MODEL' && disconnected(e));
    const broken = await world(t, [{ status: 500, error: 'out of memory' }]);
    await assert.rejects(broken.say('a'), e => !disconnected(e));
});
test('a request behind a long pasted file is sorted by the request', async t => {
    const w = await world(t, [{ text: 'Fine.' }]);
    await w.say(`\`\`\`yaml\n${machineTemplate().content}\`\`\`\n\nMake the stack longer.`);
    assert.match(w.sorting[0].messages.at(-1).content, /```yaml[\s\S]*Make the stack longer\./);
});
test('the section of the 3D starter is stored once, after approval', async t => {
    const start = () => ({ calls: [call('yaml_draft', { start: 'fem3d', edits: [{ path: 'stack.layers', value: 3 }] })] }), store = () => ({ calls: [call('example_section_save', {})] });
    const w = await world(t, [start(), store(), { text: 'Stored.' }], { task: 'configuration' });
    const [request] = asked(await w.say('a 3D machine'));
    assert.match(told(w.seen), /models\/example_machine\.json is not in the workspace; example_section_save stores it/);
    assert.deepEqual([request.tool, request.input.id, request.input.expectedRevision, w.changes()], ['model_write', 'models/example_machine.json', null, []]);
    await w.decide({ [request.id]: true });
    assert.equal(JSON.parse(w.changes()[0][1].content).format, JSON.parse(machineTemplate().model.content).format);
    const there = await world(t, [start(), store(), { text: 'It is there.' }], { task: 'configuration', files: { 'models/example_machine.json': { revision: REVISION } } });
    assert.deepEqual(asked(await there.say('a 3D machine')), []);
    assert.doesNotMatch(told(there.seen), /not in the workspace/);
    assert.match(told(there.seen), /already there/);
});
test('edits change values and keep the rest', () => {
    assert.equal(applyEdits('a: &x 5\nb: *x\n', { edits: [{ path: 'a', value: 3 }] }), 'a: &x 3\nb: *x\n');
    assert.throws(() => applyEdits('a: &x 5\nb: *x\n', { drop: ['a'] }), { code: 'INVALID_INPUT' });
    assert.equal(applyEdits('mesh:\n  dx: 1 # size\n  dy: 1\n', { edits: [{ path: 'mesh.dx', value: 2 }] }), 'mesh:\n  dx: 2 # size\n  dy: 1\n');
    assert.equal(applyEdits('s: [A, B, C]\n', { drop: ['s.0', 's.1'] }), 's: [C]\n');
    assert.equal(applyEdits('s: [{n: A}, {n: B}, {n: C}]\n', { drop: ['s.0'], edits: [{ path: 's.2.n', value: 'X' }] }), 's: [{n: B}, {n: X}]\n');
    assert.equal(applyEdits('s: [{n: A, m: 1}, {n: B}]\n', { drop: ['s.0'], edits: [{ path: 's.0', value: 7 }] }), 's: [7, {n: B}]\n');
    const text = machineTemplate().content;
    const same = applyEdits(text, { edits: [{ path: 'stack.z1', value: 0.04 }, { path: 'transient.slides[0].angle_deg', value: 2 }] });
    assert.match(same, /z1: 0\.04, layers: 2\} # axial length/);
    assert.match(same, /angle_deg: 2\}/);
    assert.equal(applyEdits('', { edits: [{ path: 'materials.m', value: { rgb: [255, 0, 0], mu_r: 1.05 } }, { path: 'flux_linkage.0.name', value: 'U' }] }), 'materials:\n  m:\n    rgb: [255, 0, 0]\n    mu_r: 1.05\nflux_linkage:\n  - name: U\n');
    assert.equal(applyEdits('a: 1\nb: 2\n', { remove: ['a'] }), 'b: 2\n');
    assert.equal(applyEdits('left: 3\n', { edits: [{ path: 'left.type', value: 'neumann' }] }), 'left:\n  type: neumann\n');
    for (const edits of [[{ path: 'x.3', value: 1 }], [{ path: 'x.y', value: 1 }], [{ path: ' ', value: 1 }], [{ path: 'a..b', value: 1 }]]) assert.throws(() => applyEdits('x: [1]\n', { edits }), { code: 'INVALID_INPUT' });
    assert.equal(applyEdits('a: 1\nb: 2\n', { drop: ['a', 'x.y'] }), 'b: 2\n');
    assert.throws(() => applyEdits('a: 1\n', { remove: ['b'] }), { code: 'INVALID_INPUT' });
    assert.throws(() => applyEdits('a: [1\n', {}), { code: 'INVALID_INPUT' });
    assert.throws(() => applyEdits('', { edits: [{ path: 'a', value: 'x'.repeat(110000) }] }), { code: 'INVALID_INPUT' });
    applyEdits('', { edits: [{ path: '__proto__.polluted', value: true }] });
    assert.equal({}.polluted, undefined);
});
test('a number as a key of a mapping is found', () => {
    assert.equal(applyEdits('materials:\n  1: {mu_r: 2}\n', { edits: [{ path: 'materials.1.mu_r', value: 3 }] }), 'materials:\n  1: {mu_r: 3}\n');
});
test('a renamed file keeps its extension, and an analysis may take a material library', async () => {
    const tool = name => TOOLS.find(entry => entry.name === name), call = async (_, { id }) => ({ id, revision: REVISION });
    await assert.rejects(tool('files_rename').prepare({ id: 'configs/a.yaml', targetId: 'configs/b' }, { call }), { code: 'INVALID_INPUT' });
    assert.equal((await tool('files_rename').prepare({ id: 'results/run_1.5', targetId: 'results/b' }, { call })).targetId, 'results/b');
    for (const name of ['analysis_start', 'analysis_check']) assert.deepEqual((await tool(name).prepare({ config: 'configs/a.yaml', library: 'libraries/l.yaml' }, { call })).library, { id: 'libraries/l.yaml', revision: REVISION });
});
test('the tools of the helper', () => {
    const names = offered(new Policy()).map(({ name }) => name);
    for (const name of ['files_delete', 'transfer_begin', 'backup_import', 'yaml_write']) assert.ok(!names.includes(name), name);
    assert.equal(new Set(names).size, names.length);
    // Whatever changes something must ask.
    for (const { name, as, permission } of TOOLS) if (['yaml_write', 'files_rename', 'files_delete', 'analysis_start', 'analysis_cancel', 'analysis_resume'].includes(as)) assert.ok(typeof permission === 'function' || new Policy({ delete: 'ask' }).mode(permission) === 'ask', name);
    assert.deepEqual(problemsOf('boundary_conditions: {left: {type: neuman}}\nmash: 1\n').problems.length, 2);
    assert.match(problemsOf('materials: {coil: {rgb: [1, 2, 3], jz: "$J*cos($step)"}}\n').problems.join(), /^\$J is used but not defined: set variables\.J$/);
    assert.deepEqual(problemsOf('variables: {J: 1}\nmaterials: {coil: {rgb: [1, 2, 3], jz: $J}}\n').problems, []);
    assert.match(problemsOf('solver: {threads: 6}\n').problems.join(), /solver\.threads.* omp\.threads\?/);
    assert.match(problemsOf('export: {fields: [Az]}\n').problems.join(), /transient\.export_fields\?/);
    assert.match(problemsOf('materials: {coil: {rgb: [1, 2, 3], jz: "$rotor_angle"}}\n').problems.join(), /only in 3D/);
    assert.deepEqual(problemsOf('solver_3d: {newton: {max_iterations: 50}}\nmaterials: {coil: {jz: $rotor_angle}}\n'), { three: false, problems: [] }, 'a part of a 3D configuration');
    assert.deepEqual(['a: [1\n', '', '- 1\n', 'variables: 3\n'].map(text => typeof problemsOf(text).problems.length), Array(4).fill('number'));
    assert.match(problemsOf('nonlinear_solver: {tolerance: 1.0e-3}\n').problems.join(), /enabled is not set/);
    assert.equal(yamlIn('a\n```yaml\nx: 1\n```\n```\nlonger: 2\n```'), 'longer: 2\n');
    assert.equal(yamlIn('nothing'), undefined);
    for (const block of ['Error: cannot open file', 'Error: a\n  at main (x.js:1)', 'node run.cjs', 'a: [1']) assert.equal(yamlIn(`It fails:\n\`\`\`\n${block}\n\`\`\``), undefined, block);
    assert.deepEqual(['Set dx\n```yaml\nx: 1\n```', '```\nx: 1\n```', '`dx`?'].map(queryOf), ['Set dx', '```\nx: 1\n```', '`dx`?']);
    assert.ok(stuck('ab cd ef gh '.repeat(20)) && !stuck('0123456789'.repeat(5)) && !stuck(machineTemplate().content));
    assert.throws(() => languageModel({}), { code: 'HELPER_MODEL' });
});
