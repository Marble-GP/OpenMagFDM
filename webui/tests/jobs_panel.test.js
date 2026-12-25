'use strict';
const test = require('node:test'), assert = require('node:assert/strict'), vm = require('node:vm');
const { evaluate } = require('./helpers/ui-source.cjs');

class Element {
    constructor(tag = 'div') { Object.assign(this, { tag, children: [], style: {}, dataset: {}, value: '', hidden: false, own: '', attributes: {} }); }
    get textContent() { return this.own + this.children.map(c => c.textContent).join(''); }
    set textContent(value) { this.own = String(value); this.children = []; }
    append(...nodes) { for (const node of nodes) { node.parent = this; this.children.push(node); } }
    replaceChildren(...nodes) { this.children = []; this.append(...nodes); }
    replaceWith(node) { node.parent = this.parent; this.parent.children[this.parent.children.indexOf(this)] = node; }
    remove() { this.parent.children = this.parent.children.filter(c => c !== this); }
    setAttribute(name, value) { this.attributes[name] = value; }
    removeAttribute(name) { this.attributes[name] = undefined; if (name === 'value') this.value = null; }
    closest() { return this.label ||= new Element('label'); }
    querySelector() { return this.button ||= new Element('button'); }
    scrollIntoView() {} focus() {}
    all() { return [this, ...this.children.flatMap(c => c.all())]; }
    press(label) {
        const button = this.all().find(e => e.tag === 'button' && e.own === label);
        assert.ok(button, `button ${label}`); assert.ok(!button.disabled, `${label} is enabled`);
        return button.onclick();
    }
}
const NOW = Date.parse('2026-12-24T10:00:00Z');
const job = (id, status = 'running', more = {}) => ({
    jobId: id, configName: `${id}.yaml`, imageName: `${id}.png`, source: 'WebUI', dimension: 2, status, progress: status === 'completed' ? 100 : 20, resultId: `results/${id}`,
    created: '2026-12-24T09:50:00Z', started: ['queued', 'held'].includes(status) ? null : '2026-12-24T09:57:00Z', completed: status === 'completed', converged: status === 'completed',
    finished: ['completed', 'failed'].includes(status) ? '2026-12-24T09:59:00Z' : null, ...more
});
const ACTIVE = ['running', 'queued', 'held', 'preparing', 'cancelling'];
function fixture() {
    const ids = {}, el = id => ids[id] ||= new Element();
    const f = { ids, jobs: [], requests: [], calls: [], confirmed: [], resultLists: 0, offline: false, answers: {}, slots: { total: 2, perWorkspace: 2, busy: 1 } };
    const state = f.state = { userId: 'wa', currentTab: 'jobs', results: [] };
    const context = f.context = vm.createContext({
        AppState: state, AbortSignal, URL, console, Date: class extends Date { static now() { return NOW; } constructor(...a) { super(...(a.length ? a : [NOW])); } },
        localStorage: { getItem() {}, setItem() {}, removeItem() {} }, crypto: { randomUUID: () => 'retry-key' }, confirm: text => { f.confirmed.push(text); return true; },
        document: { getElementById: el, createElement: tag => new Element(tag), querySelectorAll: () => [], hidden: false },
        window: { addEventListener() {} }, setTimeout() {}, clearTimeout() {},
        fetch: async (url, options = {}) => {
            const at = new URL(url, 'http://localhost'), body = options.body && JSON.parse(options.body), reply = data => ({ ok: true, json: async () => ({ success: true, ...data }) });
            f.requests.push([options.method || 'GET', at.pathname, body]);
            for (const [path, answer] of Object.entries(f.answers)) if (at.pathname === path) return reply(answer);
            if (options.method && options.method !== 'GET') return reply({});
            if (at.pathname !== '/api/jobs') return reply({ ...f.jobs.find(j => j.jobId === at.pathname.split('/').pop()), logTail: ['line 1', 'line 2'] });
            const view = at.searchParams.get('view'), offset = Number(at.searchParams.get('offset') || 0), history = f.jobs.filter(j => !ACTIVE.includes(j.status));
            const waiting = f.jobs.filter(j => ['queued', 'held'].includes(j.status)).map((j, i) => ({ ...j, position: i + 1 })), active = [...f.jobs.filter(j => ACTIVE.includes(j.status) && !['queued', 'held'].includes(j.status)), ...waiting];
            if (view === 'active') return reply({ jobs: active.slice(offset, offset + 100), total: active.length, nextOffset: offset + 100 < active.length ? offset + 100 : null });
            const jobs = view === 'overview' ? [...active.slice(0, 50), ...history] : history.slice(offset, offset + 20);
            return reply({ jobs, slots: f.slots, now: new Date(NOW).toISOString(), counts: { active: active.length, waiting: waiting.length, history: history.length }, total: history.length, nextOffset: offset + 20 < history.length ? offset + 20 : null });
        },
        refreshResultsList: async () => { f.resultLists++; if (f.offline) throw Error('offline'); },
        showStatus: (id, message, type) => f.calls.push(['status', message, type]), switchTab: async tab => { f.calls.push(['tab', tab]); return true; },
        updateCustomSelectDisplay: value => f.calls.push(['select', value]), importModule: async () => ({ loadSelectedResult: async () => f.calls.push(['loaded']) })
    });
    evaluate(context, 'core/names.js', 'shell/job-format.js', 'shell/job-cards.js', 'shell/jobs-panel.js', 'jobs/queue-view.js');
    f.panel = vm.runInContext('JobsPanel', context); f.enter = vm.runInContext('enter', context);
    vm.runInContext('mount()', context);
    f.panel.mount();
    f.settle = async () => { for (let i = 0; i < 30; ++i) await new Promise(resolve => setImmediate(resolve)); };
    f.poll = async () => { await f.settle(); await f.panel.refresh(); await f.settle(); };
    return f;
}
const solving = { phase: 'Solving', step: 5, steps: 36, stepsDone: 4, parallel: null, iteration: 3, residual: 2.13e-4, torque: null, notConverged: 1, remainingSeconds: 1440 };

test('a running job says what its solver does, on the Jobs page, the run page and in the header', async () => {
    const f = fixture(); f.jobs = [job('motor', 'running', { progress: 11, activity: solving })];
    await f.poll();
    for (const id of ['jobsRunning', 'runJobs']) {
        const text = f.ids[id].textContent;
        for (const part of ['motor.yaml', 'motor.png', 'Running', 'Step 5 of 36', 'iteration 3, residual 2.1e-4', '1 step did not converge', '3 min 0 s elapsed', 'about 24 min 0 s left', '11 %']) assert.ok(text.includes(part), `${id}: ${part} in ${text}`);
    }
    assert.equal(f.ids.workspaceRun.textContent, 'Running motor.yaml, step 5 of 36, 3 min 0 s');
    const card = f.ids.jobsRunning.children[0];
    f.jobs = [job('motor', 'running', { progress: 14, activity: { ...solving, step: 6 } })]; await f.poll();
    assert.equal(f.ids.jobsRunning.children[0], card, 'the card is kept, with the focus on its buttons');
    assert.match(card.textContent, /Step 6 of 36/);
});
test('a solve without steps shows its iterations, not an invented percentage', async () => {
    const f = fixture(); f.jobs = [job('motor', 'running', { progress: 0, activity: { ...solving, step: null, steps: null, stepsDone: 0, notConverged: 0, remainingSeconds: null } })];
    await f.poll();
    const text = f.ids.jobsRunning.textContent;
    assert.match(text, /Solving, iteration 3/); assert.doesNotMatch(text, /%|left|did not/);
    assert.equal(f.ids.jobsRunning.all().find(e => e.tag === 'progress').value, null);
});
test('waiting jobs are listed in their order with the reason, and can be moved, held and cancelled', async () => {
    const f = fixture(); f.slots = { total: 1, perWorkspace: 1, busy: 1 };
    f.jobs = [job('a'), job('b', 'queued'), job('c', 'queued')];
    await f.poll();
    const [first, second] = f.ids.jobsWaiting.children;
    assert.match(first.textContent, /^1b\.yaml.*Starts when a running analysis ends \(1 of 1 running\)/);
    assert.match(second.textContent, /^2c\.yaml/);
    assert.equal(f.ids.jobsResume.hidden, true); assert.equal(f.ids.jobsHold.hidden, false);
    assert.throws(() => first.press('↑'), /enabled/);
    await second.press('↑'); await f.ids.jobsHold.onclick(); await f.settle();
    await first.press('Cancel');
    const sent = f.requests.filter(([method]) => method !== 'GET');
    assert.deepEqual(JSON.parse(JSON.stringify(sent)), [['POST', '/api/jobs/c/move', { userId: 'wa', direction: 'up' }], ['POST', '/api/jobs/hold', { userId: 'wa' }], ['DELETE', '/api/jobs/b', null]]);
    assert.equal(f.confirmed.length, 0, 'a waiting job has nothing to lose');
    await f.ids.jobsRunning.press('Cancel'); assert.match(f.confirmed[0], /a\.yaml/);
    f.jobs = [job('b', 'held', { message: 'Result limit (1 folders) reached.' })]; await f.poll();
    assert.match(f.ids.jobsWaiting.textContent, /Result limit/); assert.equal(f.ids.jobsResume.hidden, false);
});
test('finished jobs show their outcome and refresh the results list once', async () => {
    const f = fixture(); f.jobs = [job('a')]; await f.poll();
    assert.equal(f.resultLists, 0); assert.equal(f.ids.jobsFinishedEmpty.hidden, false);
    f.jobs = [job('a', 'completed'), job('b', 'completed', { converged: false, warning: true, message: 'Did not converge' }), job('c', 'failed', { message: 'Unknown key' }), job('d', 'completed', { dimension: 3 })];
    await f.poll();
    const rows = f.ids.analysisJobs.children.map(row => row.textContent);
    assert.match(rows[0], /a\.yaml.*Completed.*took 2 min 0 s.*Open results/); assert.match(rows[1], /Not converged.*Did not converge/);
    assert.match(rows[2], /Failed.*Unknown key/); assert.doesNotMatch(rows[2], /Open results/);
    assert.equal(f.ids.jobsRunning.children.length, 0); assert.equal(f.ids.workspaceRun.textContent, '', 'nothing is said where nothing runs');
    assert.equal(f.resultLists, 1); await f.poll(); assert.equal(f.resultLists, 1, 'an unchanged history does not fetch the results again');
});
test('a failed refresh of the results list is retried', async () => {
    const f = fixture(); f.jobs = [job('a', 'completed')]; f.offline = true; await f.poll();
    assert.match(f.ids.jobsResultNotice.textContent, /Retrying/);
    const tried = f.resultLists; f.offline = false; await f.poll();
    assert.equal(f.resultLists, tried + 1); assert.equal(f.ids.jobsResultNotice.textContent, '');
});
test('the log follows the running job until the user chooses another', async () => {
    const f = fixture(); f.jobs = [job('a'), job('b', 'failed')]; await f.poll();
    assert.equal(f.ids.jobLogTitle.textContent, 'Log of a.yaml'); assert.equal(f.ids.solverOutput.textContent, 'line 1\nline 2');
    await f.ids.analysisJobs.children[0].press('Show log'); await f.poll();
    assert.equal(f.ids.jobLogTitle.textContent, 'Log of b.yaml');
    f.ids.jobLogClose.onclick(); await f.poll(); assert.equal(f.ids.jobLogPanel.hidden, true, 'a closed log stays closed');
});
test('opening job results updates the picker and reports missing fields without a stale load', async () => {
    const f = fixture(); await f.settle(); f.ids.resultSelect = new Element(); f.ids.resultSelect.options = [{ value: 'outputs/wa/a' }];
    await f.panel.openResult(job('a', 'completed'));
    assert.equal(f.ids.resultSelect.value, 'outputs/wa/a'); assert.deepEqual(f.calls, [['select', 'outputs/wa/a'], ['tab', 'dashboard'], ['loaded']]);
    f.ids.resultSelect.options = []; await assert.rejects(f.panel.openResult(job('a')), /No field output/); assert.equal(f.calls.length, 3);
});
test('clearing the history sends the selected period', async () => {
    const f = fixture(); await f.poll(); Object.assign(f.ids.jobsHistoryPeriod ||= new Element(), { value: 'week', selectedOptions: [{ textContent: 'Last 7 days' }] });
    f.answers['/api/jobs/history/delete'] = { deleted: 3 };
    f.ids.jobsClearHistory.onclick(); await f.settle();
    assert.deepEqual({ ...f.requests.find(([, path]) => path.endsWith('delete'))[2] }, { userId: 'wa', period: 'week' });
    assert.match(f.ids.jobsMessage.textContent, /^3 records/);
});
test('the limit of simultaneous analyses is shown, saved, and explained', async () => {
    const f = fixture(); await f.settle();
    const settings = { total: 4, perWorkspace: 4, threads: null, saved: { maxProcesses: 4, maxPerWorkspace: null, threads: null }, fixed: { maxProcesses: null, maxPerWorkspace: null, threads: null }, editable: true, shared: false, machine: { cpus: 16, memoryGb: 64 } };
    f.answers['/api/jobs/settings'] = settings;
    await f.enter(); await f.settle();
    assert.equal(f.ids.jobsSettingsSummary.textContent, '4'); assert.equal(f.ids.jobsMaxProcesses.value, 4);
    assert.match(f.ids.jobsSettingsHint.textContent, /16 threads and 64 GB.*4 per solver/);
    f.ids.jobsMaxProcesses.value = '6'; f.ids.jobsThreads.value = '';
    await f.ids.jobsSettingsForm.onsubmit({ preventDefault() {} }); await f.settle();
    assert.deepEqual({ ...f.requests.find(([method]) => method === 'PUT')[2] }, { userId: 'wa', maxProcesses: 6, maxPerWorkspace: null, threads: null });
    f.answers['/api/jobs/settings'] = { ...settings, fixed: { ...settings.fixed, maxProcesses: 'MAX_SOLVER_PROCESSES' } };
    await f.enter(); assert.equal(f.ids.jobsMaxProcesses.disabled, true); assert.match(f.ids.jobsSettingsHint.textContent, /MAX_SOLVER_PROCESSES/);
});
test('a submitted job whose solver did not start is reported as an error', async () => {
    const f = fixture(); await f.settle();
    f.answers['/api/jobs'] = job('a', 'failed', { message: 'Solver not found', counts: { active: 0, history: 0 }, jobs: [] });
    await f.panel.submit({ configFile: 'a.yaml' });
    assert.deepEqual([...f.calls.find(([kind]) => kind === 'status')], ['status', 'a.yaml: Failed. Solver not found', 'error']);
});
test('a workspace change during the load of the finished jobs reads those of the new workspace', async () => {
    const f = fixture(); f.jobs = [job('old', 'completed')]; await f.poll();
    let release; const fetch = f.context.fetch, gate = new Promise(resolve => { release = resolve; });
    f.context.fetch = async (url, options) => { const answer = await fetch(url, options); if (url.includes('view=history') && url.includes('userId=wa')) await gate; return answer; };
    f.jobs = [job('old', 'completed'), job('old2', 'completed')]; await f.poll();
    f.state.userId = 'wb'; f.jobs = [job('new', 'completed')]; await f.poll();
    release(); await f.settle();
    assert.match(f.ids.analysisJobs.textContent, /new\.yaml/); assert.doesNotMatch(f.ids.analysisJobs.textContent, /old/);
});
test('a queue longer than the overview is shown whole', async () => {
    const f = fixture(); f.jobs = [job('a'), ...Array.from({ length: 130 }, (_, i) => job(`q${i}`, 'queued'))];
    await f.poll();
    assert.equal(f.ids.jobsWaiting.children.length, 130); assert.equal(f.ids.jobsWaitingCount.textContent, '(130)');
    assert.match(f.ids.workspaceRun.textContent, /130 waiting/);
});
test('a refused submission gets a new key, one without an answer keeps its key', async () => {
    const f = fixture(); await f.settle();
    const stored = new Map(), keys = []; let status = 404, count = 0;
    f.context.localStorage = { getItem: k => stored.get(k) ?? null, setItem: (k, v) => stored.set(k, v), removeItem: k => stored.delete(k) };
    f.context.crypto = { randomUUID: () => `key-${++count}` };
    const fetch = f.context.fetch;
    f.context.fetch = async (url, options = {}) => {
        if (options.method !== 'POST') return fetch(url, options);
        keys.push(JSON.parse(options.body).idempotencyKey);
        if (!status) throw Error('offline');
        return { ok: false, status, json: async () => ({ success: false, error: 'section.polygons: not in this workspace' }) };
    };
    for (status of [404, 503, 0, 500, 404]) await assert.rejects(f.panel.submit({ configFile: 'a.yaml' }));
    assert.deepEqual(keys, ['key-1', 'key-2', 'key-3', 'key-3', 'key-3']);
});
