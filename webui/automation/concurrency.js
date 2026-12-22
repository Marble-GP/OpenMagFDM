'use strict';
// How many solver processes run at the same time: `solver` in server-settings.json, overridden by the environment.
const os = require('node:os');
const path = require('node:path');
const { fail, locked } = require('./workspace');
const MAX_PROCESSES = 64, MAX_THREADS = 1024;
const KEYS = Object.freeze({ maxProcesses: MAX_PROCESSES, maxPerWorkspace: MAX_PROCESSES, threads: MAX_THREADS });
const positive = value => { const n = Number.parseInt(value, 10); return Number.isFinite(n) && n > 0 ? n : null; };
const saved = (settings, key) => {
    const value = settings?.solver?.[key];
    return Number.isInteger(value) && value >= 1 && value <= KEYS[key] ? value : null;
};
// {total, processes, perWorkspace, threads, saved, fixed}: threads null leaves the number to the solver. fixed names the
// environment variable that decides a value. One workspace takes one analysis at a time until a limit is set; then, in
// local mode, all of them.
function effective(settings = {}, env = process.env) {
    const processes = positive(env.MAX_SOLVER_PROCESSES), jobs = positive(env.MAX_CONCURRENT_JOBS), each = positive(env.MAX_CONCURRENT_JOBS_PER_USER);
    const total = saved(settings, 'maxProcesses'), perWorkspace = saved(settings, 'maxPerWorkspace'), threads = saved(settings, 'threads');
    const running = Math.min(processes ?? total ?? 2, jobs ?? processes ?? total ?? 2);
    return {
        total: running, processes: processes ?? total ?? 2,
        perWorkspace: Math.min(running, each ?? perWorkspace ?? (total !== null && settings.mode !== 'shared' ? running : 1)),
        threads: positive(env.OMP_NUM_THREADS) ?? threads,
        saved: { maxProcesses: total, maxPerWorkspace: perWorkspace, threads },
        fixed: {
            // a job limit alone decides only when it is the lower one
            maxProcesses: processes ? 'MAX_SOLVER_PROCESSES' : jobs && jobs < (total ?? 2) ? 'MAX_CONCURRENT_JOBS' : null,
            maxPerWorkspace: each ? 'MAX_CONCURRENT_JOBS_PER_USER' : null,
            threads: positive(env.OMP_NUM_THREADS) ? 'OMP_NUM_THREADS' : null
        }
    };
}
// The values of a request, checked: null (or 'default') takes a value back to its default.
function values(input) {
    const out = {};
    for (const [key, limit] of Object.entries(KEYS)) {
        if (input?.[key] === undefined) continue;
        const value = input[key] === null || input[key] === 'default' ? null : Number(input[key]);
        if (value !== null && !(Number.isInteger(value) && value >= 1 && value <= limit)) fail('INVALID_INPUT', `${key}: a whole number from 1 to ${limit}, or default`);
        out[key] = value;
    }
    if (!Object.keys(out).length) fail('INVALID_INPUT', `Expected ${Object.keys(KEYS).join(', ')}`);
    return out;
}
async function save(base, input) {
    const { privateDirectory, atomicJSON } = require('./access'), storage = require('./storage');
    const changes = values(input), filename = path.join(privateDirectory(base), 'server-settings.json');
    return locked(filename, async () => {
        const settings = storage.readSettings(base), solver = { ...settings.solver };
        for (const [key, value] of Object.entries(changes)) if (value === null) delete solver[key]; else solver[key] = value;
        settings.solver = solver;
        await atomicJSON(filename, settings);
        // only this part takes effect now: a storage or network change made meanwhile waits for the restart
        const active = { ...storage.settings(base), solver };
        storage.configure(base, active);
        return effective(active);
    });
}
const machine = () => ({ cpus: os.availableParallelism?.() ?? os.cpus().length, memoryGb: Math.round(os.totalmem() / 2 ** 30) });
module.exports = { effective, values, save, machine };
