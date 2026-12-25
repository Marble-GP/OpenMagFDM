'use strict';
// Runs llama-server for one model file: on this computer only, with a key of its own, without network access and
// without its web page.
const net = require('node:net');
const crypto = require('node:crypto');
const { spawn } = require('node:child_process');
const { once } = require('node:events');
const error = (code, message) => Object.assign(Error(message), { code });

async function freePort() {
    const server = net.createServer();
    server.listen(0, '127.0.0.1');
    await once(server, 'listening');
    const { port } = server.address();
    await new Promise(resolve => server.close(resolve));
    return port;
}
function argumentsOf({ model, port, context = 16384, gpuLayers = 'auto', threads, embedding = false, idleSeconds, adapter, cacheMib = 512 }) {
    // cacheMib: earlier prompts kept in memory. llama-server would take up to 8 GiB for them, more than the model itself.
    return ['--model', model, '--host', '127.0.0.1', '--port', String(port), '--ctx-size', String(context), '--parallel', '1', '--cache-ram', String(cacheMib), '--gpu-layers', String(gpuLayers),
        '--offline', '--no-ui', ...(threads ? ['--threads', String(threads)] : []), ...(idleSeconds ? ['--sleep-idle-seconds', String(idleSeconds)] : []),
        ...(adapter ? ['--lora', adapter] : []), // An embedding needs its whole text in one physical batch (512 tokens unless set).
        ...(embedding ? ['--embeddings', '--batch-size', String(context), '--ubatch-size', String(context)] : ['--jinja'])];
}
// graceMs: how long it may take to leave before it is ended by force.
async function start({ executable, startTimeoutMs = 180000, graceMs = 5000, signal, onSpawn, spawn: run = spawn, ...options }) {
    const port = options.port ?? await freePort(), apiKey = crypto.randomBytes(24).toString('base64url');
    // The key goes through the environment: a command line can be read by other programs.
    const child = run(executable, argumentsOf({ ...options, port }), { env: { ...process.env, LLAMA_API_KEY: apiKey }, windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'] });
    onSpawn?.(child);
    let log = '', failure = null;
    for (const stream of [child.stdout, child.stderr]) stream.on('data', data => { log = (log + data).slice(-65536); });
    child.on('error', e => { failure = e; });
    const ended = new Promise(resolve => { child.once('exit', resolve); child.once('error', resolve); });
    const stop = async () => {
        if (child.exitCode === null && child.signalCode === null && !failure) child.kill();
        let timer;
        const forced = new Promise(resolve => { timer = setTimeout(() => { child.kill('SIGKILL'); timer = setTimeout(resolve, graceMs); }, graceMs); });
        await Promise.race([ended, forced]);
        clearTimeout(timer);
    };
    const origin = `http://127.0.0.1:${port}`, deadline = Date.now() + startTimeoutMs;
    try {
        for (;;) {
            signal?.throwIfAborted();
            if (failure || child.exitCode !== null || child.signalCode !== null) throw error('HELPER_RUNTIME', `The model server did not start: ${failure?.message ?? log.slice(-1500)}`);
            if (await fetch(`${origin}/health`, { signal: AbortSignal.timeout(2000) }).then(r => r.ok, () => false)) break;
            if (Date.now() > deadline) throw error('HELPER_RUNTIME', 'The model server did not become ready in time');
            await new Promise(resolve => setTimeout(resolve, 200));
        }
    } catch (e) { await stop(); throw e; }
    return { baseURL: `${origin}/v1`, origin, apiKey, pid: child.pid, stop, ended, log: () => log };
}
module.exports = { start, argumentsOf, freePort };
