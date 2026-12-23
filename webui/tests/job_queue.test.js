'use strict';
// The order of the queue, the number of analyses at the same time, and the state read from the solvers' output.
const test = require('node:test'), assert = require('node:assert/strict'), fs = require('node:fs/promises'), os = require('node:os'), path = require('node:path');
const { AnalysisJobs } = require('../automation/jobs');
const { Progress } = require('../automation/progress');
const concurrency = require('../automation/concurrency');
const storage = require('../automation/storage');
const { Workspace, noLinks } = require('../automation/workspace');
const { privateDirectory } = require('../automation/access');

async function temporary(t) {
    const dir = await fs.mkdtemp(path.join(await fs.realpath(os.tmpdir()), 'omfdm-queue-'));
    t.after(async () => { await noLinks(dir); await fs.rm(dir, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 }); });
    return dir;
}
async function queue(t, limits) {
    const base = await temporary(t), directory = path.join(base, 'private'), launched = [], ends = new Map(), jobs = new Map();
    await fs.mkdir(directory);
    const service = new AnalysisJobs(base, { directory }, {
        jobs, concurrency: () => limits, isChildRunning: () => false,
        async submitAnalysisJob(input, options) {
            jobs.set(options.jobId, { jobId: options.jobId, userId: input.userId, status: 'running', created: '2026-12-24T00:00:00Z', process: {}, log: [], activity: () => ({ phase: 'Solving' }) });
            launched.push(options.jobId); ends.set(options.jobId, options.onFinalized);
        }
    });
    await service.init(); t.after(() => service.stop());
    let key = 0;
    const start = async user => {
        const ws = new Workspace(base, user); await ws.init();
        for (const [id, text] of [['configs/model.yaml', 'coordinate_system: cartesian\n'], ['images/model.png', 'image']]) await fs.writeFile(await ws.resolve(id, { create: true }), text);
        const input = async id => ({ id, revision: (await ws.describe(id)).revision });
        return (await service.start({ id: user, name: 'test', user, guard() {} }, { config: await input('configs/model.yaml'), image: await input('images/model.png'), idempotencyKey: String(++key) })).jobId;
    };
    const end = async id => { const job = jobs.get(id); job.status = 'completed'; job.finished = '2026-12-24T00:01:00Z'; await ends.get(id)(job); await service.pump(); };
    const waiting = user => service.page(user, { view: 'active' }).jobs.filter(j => j.position).map(j => j.jobId);
    return { service, launched, start, end, waiting };
}

test('waiting jobs start in the order the user gives them', async t => {
    const q = await queue(t, { total: 1, perWorkspace: 1 });
    const [a, b, c, d] = [await q.start('wa'), await q.start('wa'), await q.start('wa'), await q.start('wa')];
    assert.deepEqual(q.waiting('wa'), [b, c, d]);
    await q.service.move('wa', d, 'first'); assert.deepEqual(q.waiting('wa'), [d, b, c]);
    await q.service.move('wa', b, 'down'); assert.deepEqual(q.waiting('wa'), [d, c, b]);
    await q.service.move('wa', d, 'up'); await q.service.move('wa', b, 'down'); assert.deepEqual(q.waiting('wa'), [d, c, b], 'the ends stay');
    await assert.rejects(q.service.move('wa', a, 'up'), { code: 'CONFLICT' });
    await assert.rejects(q.service.move('wb', b, 'up'), { code: 'NOT_FOUND' });
    await assert.rejects(q.service.move('wa', b, 'sideways'), { code: 'INVALID_INPUT' });
    await q.end(a); assert.equal(q.launched.at(-1), d);
    const page = q.service.page('wa', { view: 'overview' });
    assert.equal(page.jobs[0].jobId, d, 'running jobs come first'); assert.deepEqual(page.jobs[0].activity, { phase: 'Solving' });
    assert.equal(page.jobs.at(-1).started, '2026-12-24T00:00:00Z'); assert.deepEqual(page.counts, { active: 3, waiting: 2, history: 1 });
});
test('a held queue starts nothing until it is resumed, and its jobs can be cancelled together', async t => {
    const q = await queue(t, { total: 1, perWorkspace: 1 }), a = await q.start('wa'), b = await q.start('wa');
    await q.service.hold('wa'); await q.end(a); assert.equal(q.launched.length, 1);
    await q.service.resume('wa'); assert.equal(q.launched.at(-1), b);
    await q.start('wa'); await q.start('wa');
    assert.deepEqual(await q.service.cancelWaiting('wa'), { cancelled: 2 });
    assert.equal(q.service.get('wa', b).status, 'running'); assert.deepEqual(q.waiting('wa'), []);
});
test('a raised limit starts waiting jobs of the same workspace; a lowered one stops none', async t => {
    const limits = { total: 1, perWorkspace: 1 }, q = await queue(t, limits);
    for (let i = 0; i < 4; ++i) await q.start('wa');
    assert.equal(q.launched.length, 1);
    Object.assign(limits, { total: 3, perWorkspace: 2 }); await q.service.pump(); assert.equal(q.launched.length, 2, 'two per workspace');
    await q.start('wb'); assert.equal(q.launched.length, 3);
    limits.perWorkspace = 3; await q.service.pump(); assert.equal(q.launched.length, 3, 'three in all');
    Object.assign(limits, { total: 1, perWorkspace: 1 }); await q.end(q.launched[0]); assert.equal(q.launched.length, 3);
});

test('the limits come from the settings, the environment takes precedence', () => {
    const { effective, values } = concurrency, pick = ({ total, processes, perWorkspace, threads }) => [total, processes, perWorkspace, threads];
    assert.deepEqual(pick(effective({}, {})), [2, 2, 1, null]);
    assert.deepEqual(pick(effective({ solver: { maxProcesses: 4, threads: 3 } }, {})), [4, 4, 4, 3], 'on one computer a workspace may use them all');
    assert.deepEqual(pick(effective({ mode: 'shared', solver: { maxProcesses: 4 } }, {})), [4, 4, 1, null]);
    assert.deepEqual(pick(effective({ mode: 'shared', solver: { maxProcesses: 2, maxPerWorkspace: 5 } }, {})), [2, 2, 2, null]);
    assert.deepEqual(pick(effective({}, { MAX_CONCURRENT_JOBS: '4' })), [2, 2, 1, null], 'as before: the process limit is 2');
    const fixed = effective({ solver: { maxProcesses: 9 } }, { MAX_SOLVER_PROCESSES: '3', MAX_CONCURRENT_JOBS_PER_USER: '2', OMP_NUM_THREADS: '8' });
    assert.deepEqual(pick(fixed), [3, 3, 2, 8]); assert.equal(fixed.fixed.maxProcesses, 'MAX_SOLVER_PROCESSES');
    assert.deepEqual(pick(effective({ solver: { maxProcesses: 'many', threads: -1 } }, {})), [2, 2, 1, null]);
    assert.deepEqual(values({ maxProcesses: '4', threads: 'default', userId: 'wa' }), { maxProcesses: 4, threads: null });
    const size = ({ memoryGb, elements, fixed: { maxMemoryGb, maxElements } }) => [memoryGb, elements, maxMemoryGb, maxElements];
    assert.deepEqual(size(effective({}, {})), [null, null, null, null]);
    assert.deepEqual(size(effective({ solver: { maxMemoryGb: 16, maxElements: 5000000 } }, { OMFDM_MAX_MEMORY_GB: '0.5' })), [.5, 5000000, 'OMFDM_MAX_MEMORY_GB', null]);
    assert.deepEqual(concurrency.environment({ threads: null, memoryGb: 16, elements: 5000 }, { PATH: 'x', OMP_NUM_THREADS: '3' }), { PATH: 'x', OMP_NUM_THREADS: '3', OMFDM_MAX_MEMORY_GB: '16', OMFDM_MAX_ELEMENTS: '5000' });
    assert.deepEqual(concurrency.environment({ threads: null, memoryGb: null, elements: null }, { OMFDM_MAX_MEMORY_GB: '0', OMFDM_MAX_ELEMENTS: 'many' }), { OMFDM_MAX_ELEMENTS: 'many' }, '0 is no limit; the solver names what is no number');
    for (const input of [{}, { maxProcesses: 0 }, { maxProcesses: 65 }, { maxProcesses: 1.5 }, { threads: 'x' }]) assert.throws(() => values(input), { code: 'INVALID_INPUT' });
});
test('the server CLI and the WebUI save the limits next to the other settings', async t => {
    const base = await temporary(t), directory = privateDirectory(base), { run } = require('../automation/admin-cli'), log = console.log, lines = [];
    t.after(async () => { console.log = log; await noLinks(directory, { missing: true }); await fs.rm(directory, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 }); });
    console.log = line => lines.push(line);
    await run(base, ['limits', 'set-default', 'configs', '7']);
    await run(base, ['solver', 'set-max-processes', '5']);
    await assert.rejects(run(base, ['solver', 'set-max-processes', '0']), /1 to 64/);
    await assert.rejects(run(base, ['solver', 'faster', '2']), /Use solver/);
    await concurrency.save(base, { threads: 2 });
    assert.deepEqual(storage.readSettings(base).solver, { maxProcesses: 5, threads: 2 });
    assert.equal(storage.readSettings(base).fileLimits.defaults.configs, 7);
    assert.equal(concurrency.effective(storage.settings(base), {}).total, 5, 'in force without a restart');
    await run(base, ['solver', 'set-max-processes', 'default']);
    assert.deepEqual(storage.readSettings(base).solver, { threads: 2 });
    await run(base, ['solver', 'set-max-memory-gb', '32']); await run(base, ['solver', 'set-max-elements', '4000000']);
    assert.deepEqual(storage.readSettings(base).solver, { threads: 2, maxMemoryGb: 32, maxElements: 4000000 });
    lines.length = 0; await run(base, ['solver', 'show']);
    assert.deepEqual((({ maxMemoryGb, maxElements }) => [maxMemoryGb, maxElements])(JSON.parse(lines[0])), [32, 4000000]);
});

function read(dimension, lines) {
    const clock = { at: 0 }, progress = new Progress(dimension, () => clock.at);
    for (const line of lines) { if (typeof line === 'number') clock.at += line * 1000; else progress.line(line); }
    return progress;
}
test('the state of a 2D analysis from its output', () => {
    const serial = read(2, ['Total steps: 4', '--- Step 1 / 4 ---', 'NK iter   1: ||R|| = 1.0000e+00, ||δA||/||A|| = 1', 10, 'Step 1 complete: 10.0 s, 7 iterations, residual 1.2e-3, NOT CONVERGED (target 1e-6)',
        '--- Step 2 / 4 ---', 'NK iter  12: ||R|| = 3.5000e-05, α = 1', 4]);
    assert.equal(serial.percent(), 25);
    assert.deepEqual(serial.summary(), { phase: 'Solving', step: 2, steps: 4, stepsDone: 1, parallel: null, iteration: 12, residual: 3.5e-5, torque: null, notConverged: 1, remainingSeconds: 26 });
    const chunks = read(2, ['Total steps: 8  (this chunk: steps 1..4)', 'Total steps: 8  (this chunk: steps 5..8)', '--- Step 1 / 8 ---', '--- Step 5 / 8 ---', '--- Step 2 / 8 ---', '--- Step 6 / 8 ---', '--- Step 3 / 8 ---']);
    assert.equal(chunks.percent(), 37, 'started steps, less the two in work'); assert.equal(chunks.summary().parallel, 2); assert.equal(chunks.summary().step, null);
    const fem = read(2, ['--- Step 1 / 2 ---', 'FEM iter 3: residual = 1.500e-04', 'FEM step 1/2: nodes=100 NOT converged', '--- Step 2 / 2 ---']);
    assert.equal(fem.percent(), 50); assert.equal(fem.summary().notConverged, 1);
    assert.equal(read(2, ['FEM iter 3: residual = 1.500e-04']).summary().residual, 1.5e-4, 'without steps');
    assert.equal(read(2, ['Analysis completed successfully']).percent(), 100);
});
test('the state of a 3D analysis from its output', () => {
    const phases = [], progress = new Progress(3);
    for (const line of ['section (polygons): 20 parts, 30 faces (0.1 s)', 'section mesh: 100 nodes', 'estimate: 1000 unknowns', '  newton 2: residual 0.01']) { progress.line(line); phases.push(progress.summary().phase); }
    assert.deepEqual(phases, ['Meshing the section', 'Building the 3D mesh', 'Solving', 'Solving']);
    assert.equal(progress.summary().step, 1); assert.equal(progress.summary().iteration, 2);
    progress.line('step 1/3: rotor 0 deg, torque -1.25e-05 N*m (0.1 N*m/m) NOT converged, Newton 9, CG 100, 3 s');
    const state = progress.summary();
    assert.deepEqual([state.step, state.steps, state.stepsDone, state.torque, state.notConverged, state.iteration, progress.percent()], [2, 3, 1, -1.25e-5, 1, null, 33]);
});
test('a job cancelled or held while the queue prepares its start does not start', async t => {
    const limits = { total: 0, perWorkspace: 1 }, q = await queue(t, limits), a = await q.start('wa'), b = await q.start('wb');
    let asked = 0;
    q.service.backend.workspaceEnabled = async user => {
        if (++asked === 2) { await q.service.cancelWaiting('wa'); await q.service.hold('wb'); }
        return true;
    };
    limits.total = 2; await q.service.pump();
    assert.deepEqual(q.launched, []);
    assert.equal(q.service.get('wa', a).status, 'cancelled'); assert.equal(q.service.get('wb', b).status, 'held');
});
test('an environment limit applies as documented and locks the setting only when it decides', () => {
    const { effective } = concurrency;
    assert.equal(effective({}, { MAX_SOLVER_PROCESSES: '8' }).total, 8);
    assert.equal(effective({}, { MAX_CONCURRENT_JOBS: '4' }).fixed.maxProcesses, null, 'the process limit of 2 decides');
    assert.equal(effective({ solver: { maxProcesses: 4 } }, { MAX_CONCURRENT_JOBS: '4' }).total, 4);
    assert.equal(effective({}, { MAX_CONCURRENT_JOBS: '1' }).fixed.maxProcesses, 'MAX_CONCURRENT_JOBS');
});
