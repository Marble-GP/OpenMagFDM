'use strict';
// Runs a case through the helper's agent (webui/helper/agent.js) in a workspace that exists only here: nothing is read from
// or written to a real one, and what would wait for the user is recorded, not carried out.
const fs = require('node:fs');
const path = require('node:path');
const { check3d } = require('./score.cjs');
const webui = path.join(__dirname, '..', '..', '..', 'webui');
const { Helper, Conversation, queryOf } = require(path.join(webui, 'helper', 'agent.js'));
const { yamlIn } = require(path.join(webui, 'helper', 'tools.js'));
const { Policy } = require(path.join(webui, 'helper', 'policy.js'));
const { machineTemplate } = require(path.join(webui, 'automation', 'reference.js'));

const FILES = ['configs/motor.yaml', 'configs/old.yaml', 'configs/pm3d.yaml', 'images/motor.png', 'results/run_0012', 'results/run_0011', 'results/pm3d_01'];
const JOB = '7d0f7a3e-52c1-4b8e-9a53-1f0c2b7d9e11';
// What the operations answer: enough for the model to go on.
function workspace(test) {
    const told = (test.messages ?? []).filter(message => message.role === 'tool').map(message => message.result).filter(result => result?.id);
    const files = new Map(FILES.map((id, k) => [id, { id, name: id.split('/').pop(), kind: /\.\w+$/.test(id) ? 'file' : 'directory', size: 1000 + k, modified: '2026-12-20T05:00:00.000Z', revision: String(k + 1).repeat(64) }]));
    for (const result of told) files.set(result.id, { ...files.get(result.id), ...result });
    const log = [];
    const operate = async (name, input) => {
        log.push({ name, arguments: input });
        const file = files.get(input.id);
        switch (name) {
            case 'files_stat': return file ? { data: file } : { error: { code: 'NOT_FOUND', message: 'No such file' } };
            case 'files_list': { const items = [...files.values()].filter(({ id }) => id.startsWith(input.prefix ?? input.category ?? '')); return { data: { items, total: items.length, nextOffset: null } }; }
            case 'files_read': return file?.content ? { data: file } : { error: { code: 'NOT_FOUND', message: 'No such file' } };
            case 'workspace_status': return { data: { workspace: 'user_example', permissions: ['read', 'edit', 'run'], jobs: [], solver2d: { available: true }, solver3d: { available: true, version: '1.8.0' } } };
            case 'analysis_list': return { data: { jobs: [{ jobId: JOB, status: 'running', progress: 0.4 }] } };
            case 'analysis_get': return { data: { jobId: JOB, status: 'running', progress: 0.4, completed: false, logTail: ['step 40 of 100'] } };
            case 'result_summary': return { data: { id: input.id, status: 'completed', converged: true, totalSteps: 10, warnings: [] } };
            case 'image_info': return { data: { width: 800, height: 800, uniqueColors: 3, colors: [{ rgb: [255, 255, 255], count: 500000 }, { rgb: [128, 128, 128], count: 100000 }, { rgb: [255, 0, 0], count: 40000 }] } };
            default: return { data: { ok: true } };
        }
    };
    return { log, operate };
}
// The first message of a case, and what the agent searches for.
const messageOf = test => [test.template && `\`\`\`yaml\n${machineTemplate().content}\`\`\``, test.question ?? test.messages.find(({ role }) => role === 'user').content].filter(Boolean).join('\n\n');
// As on the page, where a configuration is always open: the one that the case is about, or else one that has nothing to do
// with it. What the editor shows is no longer in the message, unless the message tells what to do with that text.
const SAMPLE = path.join(webui, '..', 'sample_config.yaml');
function openIn(test) {
    const text = messageOf(test), yaml = test.kind === 'tool' ? undefined : yamlIn(text);
    return { text: yaml === undefined ? text : text.replace(/```(ya?ml)?[ \t]*\r?\n[\s\S]*?```/gi, '').trim(), editor: { name: 'current.yaml', yaml: yaml ?? fs.readFileSync(SAMPLE, 'utf8').replace(/\r\n/g, '\n'), saved: true } };
}
const begun = (test, editor) => editor ? openIn(test) : { text: messageOf(test) };
const searchOf = (test, editor) => queryOf(begun(test, editor).text);
// The searches of all cases done beforehand, with and without the 3D manual: what the agent then gets as its retrieval.
async function searched(retrieval, tests, editor) {
    const found = new Map(), key = (text, without = '') => `${without}\n${text}`;
    for (const test of tests) for (const without of [undefined, 'CONFIGURATION_3D.md']) { const text = searchOf(test, editor); found.set(key(text, without), await retrieval.search(text, { limit: 8, without })); }
    return { passages: retrieval.passages, search: async (text, { without } = {}) => found.get(key(text, without)) };
}
// {content, toolCalls, draft, events}: toolCalls are the operations that ran or were presented to the user.
async function ask(test, { server, retrieval, thinking = false, solver3d, editor = false }) {
    const { log, operate } = workspace(test), open = begun(test, editor);
    const helper = new Helper({ server, retrieval, operate, limits: { thinking, ...(thinking === true ? { answer: 6000 } : {}) }, policy: new Policy({ delete: 'ask' }), check3d: solver3d && (content => check3d(content, solver3d)) });
    const conversation = new Conversation('user_example');
    let content = '', reasoning = '', sources = [], steps = 0, task, end;
    const tools = [], started = performance.now(), at = {};
    for await (const event of helper.send(conversation, open.text, { editor: open.editor })) {
        at[event.type] ??= (performance.now() - started) / 1000;
        if (event.type === 'text') content += event.text;
        else if (event.type === 'thinking') reasoning += event.text;
        else if (event.type === 'sources') sources = event.sources;
        // A second task begins the answer anew: what was sorted as an operation was a question.
        else if (event.type === 'task') { task = event.task; content = ''; }
        else if (event.type === 'tool') { tools.push({ name: event.name, input: event.input }); content = ''; steps++; }
        else if (event.type === 'result' && !event.ok) tools.push({ failed: event.name, message: event.message });
        else if (event.type === 'approval') log.push({ name: event.tool, arguments: event.input, waits: true });
        end = event;
    }
    return { task, content, reasoning, sources, toolCalls: log, tools, steps, draft: conversation.draft, own: conversation.origin !== null, end: end.type, reason: end.reason, usage: end.usage, first: at };
}
module.exports = { ask, searched };
