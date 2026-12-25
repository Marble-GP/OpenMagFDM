'use strict';
// Explicit integration test: a 3D analysis through MCP, with the real server (a copy in a temporary folder) and the real
// MagFEM3D. Not part of npm test. Runs the whole-model (CAD) part when Gmsh is found, or fails without it when
// OMFDM_REQUIRE_GMSH is set.
// node tests/mcp_3d_smoke.cjs --solver3d ABS_PATH [--solver ABS_PATH]
// node tests/mcp_3d_smoke.cjs --package DIRECTORY   the unpacked solver and WebUI packages, as a user starts them
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const net = require('node:net');
const os = require('node:os');
const path = require('node:path');
const { spawn, spawnSync, execFileSync } = require('node:child_process');
const { once } = require('node:events');
const yaml = require('js-yaml');
const { Client, StreamableHTTPClientTransport } = require('@modelcontextprotocol/client');
const { noLinks } = require('../automation/workspace');
const argument = name => { const i = process.argv.indexOf(name); return i < 0 ? null : process.argv[i + 1]; };
const delay = ms => new Promise(resolve => setTimeout(resolve, ms));
async function freePort() { const server = net.createServer(); server.listen(0, '127.0.0.1'); await once(server, 'listening'); const { port } = server.address(); await new Promise(resolve => server.close(resolve)); return port; }

async function main() {
    const packed = argument('--package'), suffix = process.platform === 'win32' ? '.exe' : '';
    if (!packed && !argument('--solver3d')) throw Error('--solver3d or --package is required');
    const repo = path.join(__dirname, '..', '..'), temp = await fs.mkdtemp(path.join(await fs.realpath(os.tmpdir()), 'omfdm-mcp3d-')), base = path.join(temp, 'app');
    const solver3d = path.resolve(packed ? path.join(base, `MagFEM3D${suffix}`) : argument('--solver3d'));
    if (packed) await fs.cp(path.resolve(packed), base, { recursive: true });
    else {
        await fs.mkdir(path.join(base, 'webui'), { recursive: true });
        for (const name of ['server.js', 'launcher.js', 'package.json']) await fs.copyFile(path.join(repo, 'webui', name), path.join(base, 'webui', name));
        for (const name of ['automation', 'helper', 'public']) await fs.cp(path.join(repo, 'webui', name), path.join(base, 'webui', name), { recursive: true });
        await fs.cp(path.join(repo, 'docs'), path.join(base, 'docs'), { recursive: true, filter: source => !/[\\/]docs[\\/](development|archive)/.test(source) });
        for (const name of ['sample_config.yaml', 'general_materials.yaml']) await fs.copyFile(path.join(repo, name), path.join(base, name));
    }
    const port = await freePort(), mcpPort = await freePort(), home = path.join(temp, 'home');
    const env = { ...process.env, PORT: String(port), HOME: home, LOCALAPPDATA: home, OPENMAGFDM_NO_LISTEN: '0', OPENMAGFDM_SKIP_INIT: '0', OMP_NUM_THREADS: '4' };
    if (packed) for (const name of ['SOLVER_PATH', 'SOLVER3D_PATH', 'NODE_PATH', 'LD_LIBRARY_PATH', 'DYLD_LIBRARY_PATH']) delete env[name];
    else Object.assign(env, { NODE_PATH: path.join(repo, 'webui', 'node_modules'), SOLVER3D_PATH: solver3d, SOLVER_PATH: path.resolve(argument('--solver') || solver3d) });
    let output = '';
    const server = spawn(packed ? path.join(base, `webui-server${suffix}`) : process.execPath, [...(packed ? [] : [path.join(base, 'webui', 'launcher.js')]), '--no-console'], { cwd: base, env, windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'] });
    for (const stream of [server.stdout, server.stderr]) stream.on('data', data => { output = (output + data).slice(-65536); });
    const url = `http://127.0.0.1:${port}`;
    let cookie = '', csrf = '', client;
    const admin = async (endpoint, method = 'GET', body) => {
        const response = await fetch(url + endpoint, { method, headers: { 'Content-Type': 'application/json', Cookie: cookie, 'X-Omfdm-Csrf': csrf }, ...(body === undefined ? {} : { body: JSON.stringify(body) }) });
        if (response.headers.get('set-cookie')) cookie = response.headers.get('set-cookie').split(';')[0];
        assert.equal(response.ok, true, `${endpoint}: ${response.status}`);
        return response.json();
    };
    // No answer may tell a path of this computer.
    const clean = text => { for (const secret of [temp, os.homedir()]) for (const form of [secret, secret.replaceAll('\\', '/'), JSON.stringify(secret).slice(1, -1)]) assert.ok(!text.toLowerCase().includes(form.toLowerCase()), `An answer names ${form}: ${text.slice(0, 600)}`); };
    const call = async (name, input = {}) => {
        const result = await client.callTool({ name, arguments: input }, { timeout: 120000 });
        clean(result.content[0].text);
        if (result.isError) throw Object.assign(Error(`${name}: ${result.content[0].text}`), result.structuredContent.error);
        return Object.assign(result.structuredContent, { picture: undefined }, result.content[1] ? { picture: result.content[1] } : {});
    };
    const finished = async (jobId, until = job => !['queued', 'preparing', 'running', 'cancelling'].includes(job.status)) => {
        const deadline = Date.now() + 300000;
        for (;;) { const job = await call('analysis_get', { jobId }); if (until(job)) return job; assert.ok(Date.now() < deadline, 'analysis timeout'); await delay(100); }
    };
    const save = async (id, content, tool = id.startsWith('models/') ? 'model_write' : 'yaml_write', expectedRevision = null) => { const { revision } = await call(tool, { id, content, expectedRevision }); return { id, revision }; };
    try {
        // long: Rosetta 2 translates an x64 package at its first launch
        const deadline = Date.now() + 180000;
        let code;
        while (!(code = /MCP management pairing code: ([A-Za-z0-9_-]+)/.exec(output)?.[1])) { if (server.exitCode !== null || Date.now() > deadline) throw Error(`The server did not start: ${output.slice(-2000)}`); await delay(100); }
        csrf = (await admin('/api/mcp/pair', 'POST', { code })).csrf;
        const connection = await admin('/api/mcp/connections', 'POST', { name: '3D smoke', user: 'smoke_user', permissions: ['read', 'edit', 'images', 'run', 'cancel', 'replace', 'delete'] });
        await admin('/api/mcp/settings', 'PUT', { enabled: true, port: mcpPort });
        client = new Client({ name: 'mcp-3d-smoke', version: '1.0.0' });
        await client.connect(new StreamableHTTPClientTransport(new URL(`http://127.0.0.1:${mcpPort}/mcp`), { requestInit: { headers: { Authorization: `Bearer ${connection.token}` } } }));

        const status = await call('workspace_status');
        assert.equal(status.solver3d.available, true, JSON.stringify(status.solver3d));
        assert.ok((await call('config_reference', { document: '3d' })).sections.some(entry => entry.section === 'Polygon section'));
        assert.match((await call('config_reference', { document: '3d', section: 'polygon section' })).content, /bulge/);

        // ---- the starter machine: section, check, mesh, solve, pictures, values
        const starter = await call('yaml_template', { kind: 'fem3d' });
        const model = await save(starter.model.id, starter.model.content);
        const inspected = await call('model_inspect', { id: model.id });
        assert.equal(inspected.parts.length, 10);
        assert.ok(inspected.free_annuli_m.some(([r0, r1]) => Math.abs(r0 - .010) < 1e-6 && Math.abs(r1 - .0105) < 1e-6), JSON.stringify(inspected.free_annuli_m));
        const named = await save('models/\u00fc \u6a21\u578b \u30e2\u30fc\u30bf.json', starter.model.content);
        assert.equal((await call('model_inspect', { id: named.id })).parts.length, 10, 'a name outside the ANSI code page');
        assert.deepEqual((await call('yaml_inspect', { content: starter.content })).diagnostics, []);
        const config = await save('configs/machine.yaml', starter.content);
        const check = await call('analysis_check', { config });
        assert.equal(check.ok, true, JSON.stringify(check));
        assert.ok(check.materials.filter(material => material.kind !== 'air').every(material => material.parts > 0));
        assert.equal(check.files[0].file, model.id);
        const wrong = await save('configs/wrong.yaml', starter.content.replace('gap_band:', 'gap_bnad:'));
        const refused = await call('analysis_check', { config: wrong });
        assert.equal(refused.ok, false);
        const rejected = await finished((await call('analysis_start', { config: wrong, idempotencyKey: 'wrong' })).jobId);
        assert.equal(rejected.status, 'failed');
        const { files } = await admin('/api/user-files?userId=smoke_user');
        assert.ok(files.some(file => file.kind === 'result3d' && rejected.resultId === `results/${file.name}`), 'a run that failed at its configuration is listed');
        assert.match(refused.error, /gap_bnad/);
        await assert.rejects(call('analysis_start', { config, image: { id: 'images/none.png', revision: config.revision }, idempotencyKey: 'image' }));

        const mesh = await finished((await call('analysis_start', { config, meshOnly: true, idempotencyKey: 'mesh' })).jobId);
        assert.equal(mesh.status, 'completed', JSON.stringify(mesh));
        assert.equal(mesh.converged, false);
        const meshed = await call('result_summary', { id: mesh.resultId });
        assert.equal(meshed.converged, null);
        assert.equal(meshed.fem.report.status, 'mesh_only');
        assert.ok(meshed.fem.report.estimate.memory_gb > 0);
        const parts = await call('result_field3d_slice', { id: mesh.resultId, field: 'material' });
        assert.equal(parts.picture.mimeType, 'image/png');
        assert.equal(Buffer.from(parts.picture.data, 'base64').subarray(1, 4).toString(), 'PNG');
        assert.deepEqual(parts.materials.find(entry => entry.material === 'magnet').rgb, [200, 0, 200]);
        assert.ok(Math.abs(parts.materials.find(entry => entry.material === 'magnet').area_m2 / (Math.PI * (.010 ** 2 - .008 ** 2) * 2 / 3) - 1) < .02);

        const run = await finished((await call('analysis_start', { config, idempotencyKey: 'solve' })).jobId);
        assert.equal(run.converged, true, JSON.stringify(run));
        assert.equal(run.dimension, 3);
        const summary = await call('result_summary', { id: run.resultId });
        assert.equal(summary.converged, true);
        assert.deepEqual(summary.steps, [0, 1, 2]);
        assert.equal(summary.torque.steps, 3);
        assert.equal(summary.torque.last_angle_deg, 10);
        const slice = await call('result_field3d_slice', { id: run.resultId, component: 'r', step: 0 });
        assert.ok(slice.max > .5 && slice.min < -.5, JSON.stringify(slice).slice(0, 500));
        const circle = await call('result_field3d_sample', { id: run.resultId, step: 0, circle: { radius: .01025, z: .005, count: 180 } });
        const radial = circle.columns.indexOf('Br'), fundamental = circle.rows.reduce((sum, row) => sum + row[radial] * Math.cos(row[0] * Math.PI / 180), 0) / 90;
        assert.equal(circle.outside, 0);
        assert.ok(fundamental > .4 && fundamental < 1, `fundamental ${fundamental}`);
        assert.equal((await call('results_table', { id: `${run.resultId}/Torque/torque.csv` })).rows.length, 4);

        // ---- stop a running analysis
        const long = await save('configs/long.yaml', starter.content.replace('total_steps: 3', 'total_steps: 3000'));
        const { jobId } = await call('analysis_start', { config: long, idempotencyKey: 'long' });
        await finished(jobId, job => job.logTail.some(line => line.startsWith('step 1/')) || job.status === 'failed');
        await call('analysis_cancel', { jobId });
        assert.equal((await finished(jobId)).status, 'cancelled');

        // ---- a whole 3D model from a CAD file
        const { gmsh } = JSON.parse(execFileSync(solver3d, ['--capabilities'], { encoding: 'utf8', windowsHide: true }));
        assert.equal(status.solver3d.gmsh, Boolean(gmsh));
        if (process.env.OMFDM_REQUIRE_GMSH) assert.ok(gmsh, 'Gmsh was not found');
        if (gmsh) {
            const script = path.join(temp, 'machine.geo');
            await fs.writeFile(script, 'SetFactory("OpenCASCADE");\nCylinder(1) = {0, 0, 0, 0, 0, 10, 8};\nCylinder(2) = {0, 0, 0, 0, 0, 10, 14};\nCylinder(3) = {0, 0, 0, 0, 0, 10, 10};\nBooleanDifference(4) = { Volume{2}; Delete; }{ Volume{3}; Delete; };\nSave "machine.step";\n');
            const made = spawnSync(gmsh, ['-0', script], { cwd: temp, windowsHide: true, encoding: 'utf8' });
            const step = await fs.readFile(path.join(temp, 'machine.step')).catch(() => { throw Error(`Gmsh wrote no STEP file: ${made.stdout} ${made.stderr}`); });
            const transfer = await call('transfer_begin', { kind: 'model', size: step.length });
            for (let offset = 0; offset < step.length; offset += transfer.chunkBytes) await call('transfer_append', { transferId: transfer.transferId, offset, base64: step.subarray(offset, offset + transfer.chunkBytes).toString('base64') });
            await call('model_import', { transferId: transfer.transferId, id: 'models/machine.step', expectedRevision: null });
            const { solids } = await call('model_inspect', { id: 'models/machine.step' });
            assert.equal(solids.length, 2);
            const inner = solids.find(solid => solid.max[0] < .009).solid;
            const cad = await save('configs/cad.yaml', yaml.dump({ dimension: 3, mesh_3d: { cad: 'models/machine.step', parts: { magnet: inner, iron: 3 - inner }, rotor: ['magnet'], sliding_surface: { radius: .009, sectors: 72 }, air: { padding: .004 } },
                materials: { air: { mu_r: 1 }, iron: { mu_r: 1000 }, magnet: { mu_r: 1.05, magnetization: { Br: 1, pattern: 'parallel', angle: 0 } } } }));
            const tet = await finished((await call('analysis_start', { config: cad, idempotencyKey: 'cad' })).jobId);
            assert.equal(tet.converged, true, JSON.stringify(tet));
            assert.equal(tet.modelName, 'machine.step');
            const along = await call('result_field3d_slice', { id: tet.resultId, axis: 'y', position: 0, component: 'x' });
            assert.ok(along.materials.find(entry => entry.material === 'magnet').mean > .5, JSON.stringify(along.materials));
        } else console.log('no Gmsh: the CAD part was not run');
        console.log('3D MCP smoke test passed');
    } catch (error) {
        console.error(output.replace(/pairing code: \S+/g, 'pairing code: [hidden]').slice(-4000));
        throw error;
    } finally {
        await client?.close().catch(() => {});
        if (server.exitCode === null) { const closed = once(server, 'close'); server.kill(); await closed; }
        await noLinks(temp);
        assert.ok(path.basename(temp).startsWith('omfdm-mcp3d-'));
        await fs.rm(temp, { recursive: true, force: true, maxRetries: 10, retryDelay: 200 });
    }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
