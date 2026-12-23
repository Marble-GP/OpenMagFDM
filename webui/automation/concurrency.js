'use strict';
// How many solver processes run at the same time, and how large a 3D analysis may be: `solver` in server-settings.json, overridden by the environment.
const os = require('node:os');
const { fail } = require('./workspace');
const MAX_PROCESSES = 64, MAX_THREADS = 1024, MAX_MEMORY_GB = 65536, MAX_ELEMENTS = 2000000000;
const KEYS = Object.freeze({ maxProcesses: MAX_PROCESSES, maxPerWorkspace: MAX_PROCESSES, threads: MAX_THREADS, maxMemoryGb: MAX_MEMORY_GB, maxElements: MAX_ELEMENTS });
const positive = value => { const n = Number.parseInt(value, 10); return Number.isFinite(n) && n > 0 ? n : null; };
// a number above 0, as the 3D solver reads it
const amount = value => { const n = Number(value); return value && Number.isFinite(n) && n > 0 ? n : null; };
const saved = (settings, key) => {
    const value = settings?.solver?.[key];
    return Number.isInteger(value) && value >= 1 && value <= KEYS[key] ? value : null;
};
// {total, processes, perWorkspace, threads, memoryGb, elements, saved, fixed}: threads null leaves the number to the
// solver, memoryGb and elements null set no limit of the server for a 3D analysis. fixed names the
// environment variable that decides a value. One workspace takes one analysis at a time until a limit is set; then, in
// local mode, all of them.
function effective(settings = {}, env = process.env) {
    const processes = positive(env.MAX_SOLVER_PROCESSES), jobs = positive(env.MAX_CONCURRENT_JOBS), each = positive(env.MAX_CONCURRENT_JOBS_PER_USER);
    const total = saved(settings, 'maxProcesses'), perWorkspace = saved(settings, 'maxPerWorkspace'), threads = saved(settings, 'threads');
    const maxMemoryGb = saved(settings, 'maxMemoryGb'), maxElements = saved(settings, 'maxElements');
    const running = Math.min(processes ?? total ?? 2, jobs ?? processes ?? total ?? 2);
    return {
        total: running, processes: processes ?? total ?? 2,
        perWorkspace: Math.min(running, each ?? perWorkspace ?? (total !== null && settings.mode !== 'shared' ? running : 1)),
        threads: positive(env.OMP_NUM_THREADS) ?? threads,
        memoryGb: amount(env.OMFDM_MAX_MEMORY_GB) ?? maxMemoryGb, elements: amount(env.OMFDM_MAX_ELEMENTS) ?? maxElements,
        saved: { maxProcesses: total, maxPerWorkspace: perWorkspace, threads, maxMemoryGb, maxElements },
        fixed: {
            // a job limit alone decides only when it is the lower one
            maxProcesses: processes ? 'MAX_SOLVER_PROCESSES' : jobs && jobs < (total ?? 2) ? 'MAX_CONCURRENT_JOBS' : null,
            maxPerWorkspace: each ? 'MAX_CONCURRENT_JOBS_PER_USER' : null,
            threads: positive(env.OMP_NUM_THREADS) ? 'OMP_NUM_THREADS' : null,
            maxMemoryGb: amount(env.OMFDM_MAX_MEMORY_GB) ? 'OMFDM_MAX_MEMORY_GB' : null,
            maxElements: amount(env.OMFDM_MAX_ELEMENTS) ? 'OMFDM_MAX_ELEMENTS' : null
        }
    };
}
// The environment of a solver process. A limit of 0 (or blank) is none: the 3D solver would refuse it and stop every run.
function environment({ threads, memoryGb, elements }, env = process.env) {
    const own = Object.entries({ OMP_NUM_THREADS: threads, OMFDM_MAX_MEMORY_GB: memoryGb, OMFDM_MAX_ELEMENTS: elements }).filter(([, value]) => value !== null);
    const inherited = { ...env };
    for (const name of ['OMFDM_MAX_MEMORY_GB', 'OMFDM_MAX_ELEMENTS']) if (Number(inherited[name]) === 0) delete inherited[name];
    return { ...inherited, ...Object.fromEntries(own.map(([name, value]) => [name, String(value)])) };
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
    return effective(await require('./storage').saveSection(base, 'solver', values(input)));
}
const machine = () => ({ cpus: os.availableParallelism?.() ?? os.cpus().length, memoryGb: Math.round(os.totalmem() / 2 ** 30) });
module.exports = { effective, environment, values, save, machine };
