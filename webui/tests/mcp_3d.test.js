'use strict';
// 3D analyses through the automation tools, without the 3D solver (mcp_3d_smoke.cjs runs the real one).
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const os = require('node:os');
const path = require('node:path');
const { EventEmitter } = require('node:events');
const yaml = require('js-yaml');
const { Jimp } = require('jimp');
const { Workspace, noLinks } = require('../automation/workspace');
const { AutomationRuntime } = require('../automation/runtime');
const { execute, outputs, definitions } = require('../automation/tools');
const { fileReferences, scrubber, Solver3d } = require('../automation/fem3d');
const { sliceField, sampleFields } = require('../automation/fields3d');

const SOLVER = { available: true, version: '9.9.9', imageSections: true, cadSections: true, gmsh: true };
async function fixture(t) {
    const temp = await fs.mkdtemp(path.join(await fs.realpath(os.tmpdir()), 'omfdm-mcp3d-unit-')), base = path.join(temp, 'workspace');
    await fs.mkdir(base);
    const submitted = [];
    const backend = {
        jobs: new Map(), concurrency: () => ({ total: 2, perWorkspace: 1 }), isChildRunning: p => p.running, terminateChildProcess: async p => { p.running = false; }, mergeLibraryIntoConfig: config => config,
        async submitAnalysisJob(input, options) {
            submitted.push(options.prepared);
            const process = new EventEmitter(); process.running = true;
            backend.jobs.set(options.jobId, { jobId: options.jobId, userId: input.userId, status: 'running', process, progress: 0, log: [] });
        }
    };
    const runtime = new AutomationRuntime(base, backend, { directory: path.join(temp, 'private') });
    await runtime.init();
    await runtime.access.change(state => { state.enabled = true; });
    const checked = [];
    Object.assign(runtime.solver3d, { gmsh: path.join(temp, 'gmsh.exe'), require: () => 'solver', capabilities: async () => SOLVER, query: async args => { checked.push([args[0], await fs.readFile(args[1], 'utf8').catch(() => null), args[1]]); return runtime.solver3d.answer ?? { ok: true }; } });
    const connection = await runtime.access.create({ name: 'Agent', user: 'user_a', permissions: ['read', 'edit', 'images', 'replace', 'delete', 'run', 'cancel'] });
    const actor = runtime.access.actor(connection.id), ws = new Workspace(base, 'user_a');
    await ws.init();
    t.after(async () => { await runtime.close(); await noLinks(temp); assert.ok(path.basename(temp).startsWith('omfdm-mcp3d-unit-')); await fs.rm(temp, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 }); });
    // As the server does: the input and the output pass their schemas.
    const call = async (name, input = {}) => {
        const [, , , shape] = definitions.find(entry => entry[0] === name);
        const { picture, ...data } = await execute(name, require('zod').object(shape).strict().parse(input), actor, runtime);
        outputs[name].parse(data);
        return picture ? { ...data, picture } : data;
    };
    const put = async (id, content) => { const { revision } = await ws.write(id, Buffer.from(content), null, { authorize() {} }); return { id, revision }; };
    return { temp, base, runtime, actor, ws, call, put, submitted, checked };
}

test('the files of a 3D configuration are workspace files of their kind', () => {
    const config = { dimension: 3, section: { cad: { file: 'models/a.STEP', part_data: 'models/parts.json' } } };
    const references = fileReferences(config);
    assert.deepEqual(references.map(({ key, id, name }) => [key, id, name]), [['section.cad.file', 'models/a.STEP', 'section.step'], ['section.cad.part_data', 'models/parts.json', 'part_data.json']]);
    references[0].set('section.step');
    assert.equal(config.section.cad.file, 'section.step');
    assert.equal(fileReferences({ mesh_3d: { msh: 'models/m.msh' } })[0].name, 'mesh.msh');
    assert.equal(fileReferences({ section: { image: { file: 'images/s.png' } } })[0].name, 'section.png');
    for (const bad of [{ mesh_3d: { cad: 'models/a.geo' } }, { mesh_3d: { cad: 'C:/a.step' } }, { mesh_3d: { cad: ['models/a.step'] } }, { section: { polygons: 'images/a.png' } }, { section: { image: { file: 'models/a.png' } } },
        { mesh_3d: { cad: 'models/a.step', gmsh: 'calc.exe' } }, { mesh_3d: { msh: 'models/a.msh', gmsh: null } }, {}])
        assert.throws(() => fileReferences(bad), { code: 'INVALID_CONFIG' }, JSON.stringify(bad));
});

test('texts for clients leave the paths of this computer out', () => {
    const base = path.resolve('some', 'base'), scrub = scrubber([[path.join(base, 'outputs', 'user'), 'results'], [base, '[workspace]'], [null, 'x']]);
    assert.equal(scrub(`cannot open ${path.join(base, 'outputs', 'user')}/run: no`), 'cannot open results/run: no');
    assert.equal(scrub(`${base.replaceAll(path.sep, '/')}/models/$&.step`), '[workspace]/models/$&.step');
    assert.equal(scrub(`${path.join(base, 'outputs', 'user2')}`), `[workspace]${path.sep}outputs${path.sep}user2`);
    assert.equal(scrub(`${base}-other`), `${base}-other`);
});

test('a 3D analysis runs from a snapshot with its model files and without an image', async t => {
    const f = await fixture(t);
    const starter = await f.call('yaml_template', { kind: 'fem3d' });
    await f.call('model_write', { id: starter.model.id, content: starter.model.content, expectedRevision: null });
    const { revision } = await f.call('yaml_write', { id: 'configs/m.yaml', content: starter.content, expectedRevision: null }), config = { id: 'configs/m.yaml', revision };
    const image = await f.put('images/a.png', 'png');

    // the check: the solver reads a temporary copy that names the real files; its answer names workspace files
    f.runtime.solver3d.answer = { ok: false, problems: [`section.polygons: no such file: ${await f.ws.resolve(starter.model.id)}`] };
    assert.deepEqual(await f.call('analysis_check', { config }), { ok: false, problems: [`section.polygons: no such file: ${starter.model.id}`] });
    assert.equal(yaml.load(f.checked[0][1]).section.polygons, await f.ws.resolve(starter.model.id));
    await assert.rejects(fs.stat(f.checked[0][2]), { code: 'ENOENT' });

    await assert.rejects(f.call('analysis_start', { config, image, idempotencyKey: 'image' }), { code: 'INVALID_INPUT', message: /takes no image/ });
    const job = await f.call('analysis_start', { config, meshOnly: true, idempotencyKey: 'mesh' });
    assert.deepEqual([job.dimension, job.meshOnly, job.imageName, job.modelName], [3, true, null, 'example_machine.json']);
    assert.deepEqual([f.submitted[0].dimension, f.submitted[0].meshOnly, f.submitted[0].imagePath], [3, true, null]);
    const folder = await f.ws.resolve(`${job.resultId}/.inputs`), snapshot = yaml.load(await fs.readFile(path.join(folder, 'config.yaml'), 'utf8'));
    assert.equal(snapshot.section.polygons, 'section.json');
    assert.equal(await fs.readFile(path.join(folder, 'section.json'), 'utf8'), starter.model.content);
    assert.deepEqual((await fs.readdir(path.dirname(folder))).sort(), ['.inputs', 'run-inputs.json'], 'the solver accepts only these in a prepared folder');
    const manifest = JSON.parse(await fs.readFile(path.join(path.dirname(folder), 'run-inputs.json'), 'utf8'));
    assert.equal(manifest.solverVersion, '9.9.9');
    assert.deepEqual(manifest.files.map(file => file.id), ['configs/m.yaml', starter.model.id]);
    assert.equal((await f.call('analysis_start', { config, meshOnly: true, idempotencyKey: 'mesh' })).jobId, job.jobId);
    await assert.rejects(f.call('analysis_start', { config, idempotencyKey: 'mesh' }), { code: 'IDEMPOTENCY_CONFLICT' });

    // messages of the solver
    const live = f.runtime.jobs.backend.jobs.get(job.jobId), out = await f.ws.resolve(job.resultId);
    live.log = [`error: cannot read ${path.join(out, '.inputs', 'section.json')}`, `gmsh ${f.runtime.solver3d.gmsh}: 3 solids`]; live.message = `cannot read ${out}`;
    const got = await f.call('analysis_get', { jobId: job.jobId });
    assert.ok(!JSON.stringify(got).includes(JSON.stringify(f.temp).slice(1, -1)), JSON.stringify(got));
    assert.equal(got.logTail[1], 'gmsh gmsh: 3 solids');

    // refusals
    const flat = await f.put('configs/flat.yaml', 'materials: {}\n'), lost = await f.put('configs/lost.yaml', 'dimension: 3\nmesh_3d: {cad: models/none.step}\n'), broken = await f.put('configs/broken.yaml', 'dimension: 3\nsection: {\n');
    await assert.rejects(f.call('analysis_start', { config: flat, idempotencyKey: 'flat' }), { code: 'INVALID_INPUT', message: /needs an image/ });
    await assert.rejects(f.call('analysis_start', { config: flat, image, meshOnly: true, idempotencyKey: 'flat2' }), { code: 'INVALID_INPUT', message: /meshOnly is for 3D/ });
    await assert.rejects(f.call('analysis_check', { config: flat }), { code: 'INVALID_INPUT' });
    for (const call of [() => f.call('analysis_start', { config: lost, idempotencyKey: 'lost' }), () => f.call('analysis_check', { config: lost })]) await assert.rejects(call, { code: 'NOT_FOUND', message: 'mesh_3d.cad: models/none.step is not in this workspace' });
    const failed = f.runtime.jobs.list('user_a').find(job => job.configName === 'lost.yaml');
    assert.deepEqual([failed.status, failed.dimension], ['failed', 3], 'a 3D analysis that could not be prepared stays one');
    await assert.rejects(f.call('analysis_check', { config: broken }), { code: 'INVALID_CONFIG', message: /not valid YAML.*line/ });
    f.runtime.solver3d.require = () => new Solver3d(() => ({ available: false })).require();
    await assert.rejects(f.call('analysis_start', { config, idempotencyKey: 'none' }), { code: 'SOLVER_UNAVAILABLE' });
});

test('the WebUI\'s 3D routes: capabilities, starters, check and contents', async t => {
    const f = await fixture(t), express = require('express'), app = express();
    app.use(express.json());
    require('../automation/gui-fem3d').installFem3dRoutes(app, f.base, async () => f.runtime);
    const server = app.listen(0, '127.0.0.1'); await new Promise(resolve => server.once('listening', resolve)); t.after(() => server.close());
    const ask = async (route, body) => { const response = await fetch(`http://127.0.0.1:${server.address().port}${route}`, body ? { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ userId: 'user_a', ...body }) } : {}); return { status: response.status, ...await response.json() }; };
    assert.deepEqual(await ask('/api/fem3d?userId=user_a'), { status: 200, success: true, ...SOLVER });
    assert.equal((await ask('/api/fem3d?userId=../x')).status, 400);
    const starter = await ask('/api/fem3d/template?userId=user_a&kind=machine');
    assert.equal(yaml.load(starter.content).section.polygons, starter.model.id);
    assert.equal(yaml.load((await ask('/api/fem3d/template?userId=user_a&kind=cad')).content).mesh_3d.cad, 'models/motor.step');
    assert.equal((await ask('/api/fem3d/template?userId=user_a&kind=toString')).status, 400);

    await f.put('configs/m.yaml', starter.content);
    assert.deepEqual((({ status, code }) => [status, code])(await ask('/api/fem3d/check', { configFile: 'm.yaml' })), [404, 'NOT_FOUND']);
    await f.put(starter.model.id, starter.model.content);
    f.runtime.solver3d.answer = { ok: false, problems: [`no part in ${await f.ws.resolve(starter.model.id)}`] };
    assert.deepEqual((await ask('/api/fem3d/check', { configFile: 'm.yaml' })).check, { ok: false, problems: [`no part in ${starter.model.id}`] });
    assert.equal((await ask('/api/fem3d/check', { configFile: 'none.yaml' })).status, 404);

    f.runtime.solver3d.answer = { ok: true, kind: 'polygons', parts: [] };
    assert.deepEqual((await ask('/api/models/example_machine.json/contents?userId=user_a')).contents, { kind: 'polygons', parts: [] });
    f.runtime.solver3d.answer = { ok: false, error: 'not a section' };
    assert.deepEqual((({ status, error }) => [status, error])(await ask('/api/models/example_machine.json/contents?userId=user_a')), [400, 'not a section']);
    assert.equal((await ask('/api/models/a.geo/contents?userId=user_a')).status, 400);
});

test('model files: writing, uploads by content, backups and the file manager routes', async t => {
    const f = await fixture(t);
    await assert.rejects(f.call('model_write', { id: 'models/a.json', content: '{"parts": []}', expectedRevision: null }), { code: 'INVALID_MODEL' });
    await assert.rejects(f.call('model_write', { id: 'models/a.step', content: '{}', expectedRevision: null }), { code: 'INVALID_INPUT' });
    await assert.rejects(f.call('model_write', { id: 'configs/a.json', content: '{}', expectedRevision: null }), { code: 'INVALID_INPUT' });
    const upload = async (id, content) => {
        const { transferId } = await f.call('transfer_begin', { kind: 'model', size: content.length });
        await f.call('transfer_append', { transferId, offset: 0, base64: Buffer.from(content).toString('base64') });
        try { return await f.call('model_import', { transferId, id, expectedRevision: null }); } finally { await f.call('transfer_release', { transferId }); }
    };
    const step = 'ISO-10303-21;\nHEADER;\n';
    await assert.rejects(upload('models/a.step', 'solid cube'), { code: 'INVALID_MODEL' });
    await assert.rejects(upload('models/a.geo', step), { code: 'INVALID_INPUT' });
    const file = await upload('models/a.step', step);
    assert.deepEqual((await f.call('files_list', { category: 'models' })).items.map(item => item.id), ['models/a.step']);
    f.runtime.solver3d.answer = { ok: true, kind: 'cad', solids: [] };
    assert.deepEqual(await f.call('model_inspect', { id: 'models/a.step' }), { id: 'models/a.step', kind: 'cad', solids: [] });
    f.runtime.solver3d.answer = { ok: false, error: `cannot read ${await f.ws.resolve('models/a.step')}` };
    await assert.rejects(f.call('model_inspect', { id: 'models/a.step' }), { code: 'INVALID_MODEL', message: 'cannot read models/a.step' });

    // a backup round trip
    const archive = await f.call('backup_export', { files: [{ id: file.id, revision: file.revision }] });
    const zip = Buffer.from((await f.call('transfer_read', { transferId: archive.transferId })).base64, 'base64');
    await f.call('files_delete', { id: file.id, revision: file.revision });
    const { transferId } = await f.call('transfer_begin', { kind: 'backup', size: zip.length });
    await f.call('transfer_append', { transferId, offset: 0, base64: zip.toString('base64') });
    const { files } = await f.call('backup_preview', { transferId });
    assert.deepEqual((await f.call('backup_import', { transferId, files: files.map(({ id, expectedRevision }) => ({ id, revision: expectedRevision })) })).applied, ['models/a.step']);
    assert.equal((await f.call('files_read', { id: 'models/a.step', text: true })).content, step);

    // the WebUI's routes
    const express = require('express'), multer = require('multer'), app = express();
    app.use(express.json());
    require('../automation/gui-models').installModelRoutes(app, f.base, () => false, multer({ dest: path.join(f.temp, 'uploads') }));
    require('../automation/gui-files').installFileRoutes(app, f.base, () => false);
    const server = app.listen(0, '127.0.0.1'); await new Promise(resolve => server.once('listening', resolve)); t.after(() => server.close());
    const url = `http://127.0.0.1:${server.address().port}`;
    const send = async (name, content, expectedRevision) => { const body = new FormData(); body.append('userId', 'user_a'); body.append('name', name); if (expectedRevision) body.append('expectedRevision', expectedRevision); body.append('model', new Blob([content]), name); const response = await fetch(`${url}/api/models`, { method: 'POST', body }); return { status: response.status, ...await response.json() }; };
    assert.equal((await send('b.step', 'no')).code, 'INVALID_MODEL');
    const sent = await send('b.step', step);
    assert.equal(sent.status, 200, JSON.stringify(sent));
    assert.equal((await send('b.step', step)).status, 409);
    assert.equal((await send('b.step', step + 'x', sent.file.revision)).status, 200);
    assert.equal((await send('../b.step', step)).success, false);
    const refused = new FormData(); refused.append('userId', '../other'); refused.append('model', new Blob([step]), 'b.step');
    assert.equal((await fetch(`${url}/api/models`, { method: 'POST', body: refused })).status, 400);
    assert.deepEqual(await fs.readdir(path.join(f.temp, 'uploads')), [], 'no temporary upload stays');
    assert.equal(await (await fetch(`${url}/api/models/b.step?userId=user_a`)).text(), step + 'x');
    const { revision } = await f.call('files_stat', { id: 'models/b.step' });
    const rename = newName => fetch(`${url}/api/user-files/rename`, { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ userId: 'user_a', category: 'models', name: 'b.step', newName, revision }) });
    assert.equal((await rename('c.msh')).status, 400);
    assert.equal((await rename('c.step')).status, 200);
});

// ---- field files ----
// The solver's format: raw appended arrays, each after its length in bytes.
function vtu(points, corners, arrays) {
    const cells = corners.length, blocks = [], tags = [];
    let offset = 0;
    const add = (type, name, components, values) => {
        const data = Buffer.from({ Float64: Float64Array, Int64: BigInt64Array, UInt8: Uint8Array, Int32: Int32Array }[type].from(type === 'Int64' ? values.map(BigInt) : values).buffer), length = Buffer.alloc(8);
        length.writeBigUInt64LE(BigInt(data.length));
        tags.push([name, `<DataArray type="${type}" Name="${name}" NumberOfComponents="${components}" format="appended" offset="${offset}"/>`]);
        blocks.push(length, data); offset += 8 + data.length;
    };
    add('Float64', 'Points', 3, points.flat()); add('Int64', 'connectivity', 1, corners.flat());
    add('Int64', 'offsets', 1, corners.map((c, k) => (k + 1) * c.length)); add('UInt8', 'types', 1, corners.map(c => ({ 3: 5, 4: 10, 6: 13 })[c.length]));
    for (const [name, type, components, values] of arrays) add(type, name, components, values);
    const tag = names => tags.filter(([name]) => names(name)).map(([, text]) => text).join('\n'), mesh = ['connectivity', 'offsets', 'types'];
    return Buffer.concat([Buffer.from(`<?xml version="1.0"?>\n<VTKFile type="UnstructuredGrid" version="1.0" byte_order="LittleEndian" header_type="UInt64">\n<UnstructuredGrid>\n<Piece NumberOfPoints="${points.length}" NumberOfCells="${cells}">\n<Points>\n${tag(name => name === 'Points')}\n</Points>\n<Cells>\n${tag(name => mesh.includes(name))}\n</Cells>\n<CellData>\n${tag(name => name !== 'Points' && !mesh.includes(name))}\n</CellData>\n</Piece>\n</UnstructuredGrid>\n<AppendedData encoding="raw">\n_`), ...blocks, Buffer.from('\n</AppendedData>\n</VTKFile>\n')]);
}
// A box 0..2 x 0..1 x 0..1 of two halves along x: iron with B = (1, 0, 0), then a magnet with B = (0, 3, 4).
const BOX = [0, 1].flatMap(z => [[0, 0, z], [1, 0, z], [2, 0, z], [0, 1, z], [1, 1, z], [2, 1, z]]);
const HALVES = [[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4]];
const WEDGES = HALVES.map(triangle => [...triangle, ...triangle.map(node => node + 6)]);
const TETRAHEDRA = WEDGES.flatMap(w => [[0, 1, 2, 5], [0, 1, 5, 4], [0, 4, 5, 3]].map(t => t.map(k => w[k])));
const fieldsOf = cells => { const half = k => k >= cells / 2; return [['B', 'Float64', 3, Array.from({ length: cells }, (_, k) => half(k) ? [0, 3, 4] : [1, 0, 0]).flat()], ['mu_r', 'Float64', 1, Array.from({ length: cells }, (_, k) => half(k) ? 1 : 1000)], ['material', 'Float64', 1, Array.from({ length: cells }, (_, k) => half(k) ? 2 : 1)]]; };

test('planes through prisms and tetrahedra: areas, values and the picture', async t => {
    const temp = await fs.mkdtemp(path.join(os.tmpdir(), 'omfdm-vtu-')); t.after(() => fs.rm(temp, { recursive: true, force: true }));
    const materials = ['air', 'iron', 'magnet'];
    for (const [name, cells] of [['wedges', WEDGES], ['tetrahedra', TETRAHEDRA]]) {
        const file = path.join(temp, `${name}.vtu`);
        await fs.writeFile(file, vtu(BOX, cells, fieldsOf(cells.length)));
        const options = { field: 'B', component: 'magnitude', axis: 'z', position: null, bounds: [0, 2, 0, 1], width: 400, range: null, materials };
        const { info, png } = await sliceField(file, options);
        assert.equal(info.plane.position_m, .5, name);
        assert.deepEqual(info.materials, [{ material: 'iron', area_m2: 1, min: 1, mean: 1, max: 1 }, { material: 'magnet', area_m2: 1, min: 5, mean: 5, max: 5 }], name);
        assert.deepEqual([info.peak.value, info.peak.material], [5, 'magnet']);
        const picture = await Jimp.read(png), at = (x, y) => picture.bitmap.data.subarray(4 * (y * picture.bitmap.width + x), 4 * (y * picture.bitmap.width + x) + 3).join();
        assert.equal(at(10 + 300, 32 + 100), '14,61,126', 'the darkest colour at the largest value');
        assert.notEqual(at(10 + 100, 32 + 100), at(10 + 300, 32 + 100));
        assert.equal(at(10 + 199, 32 + 100), '51,51,51', 'a line between the materials');
        // a plane across x: one material; the component of its normal
        const across = (await sliceField(file, { ...options, axis: 'x', position: 1.5, bounds: null, component: 'z' })).info;
        assert.deepEqual([across.axes, across.materials], [['y', 'z'], [{ material: 'magnet', area_m2: across.materials[0].area_m2, min: 4, mean: 4, max: 4 }]]);
        assert.ok(Math.abs(across.materials[0].area_m2 - 1) < .02);
        // a component that is zero everywhere: the grey in the middle of the signed colours
        const zero = await Jimp.read((await sliceField(file, { ...options, component: 'y', bounds: [.1, .9, .1, .9] })).png);
        const [r, g, b] = zero.bitmap.data.subarray(4 * (150 * zero.bitmap.width + 100));
        assert.ok(Math.max(r, g, b) - Math.min(r, g, b) < 12 && r > 200, `grey, not ${r},${g},${b}`);
        const solid = await sliceField(file, { ...options, field: 'material', colours: { iron: [1, 2, 3] } });
        assert.deepEqual(solid.info.materials[0], { material: 'iron', area_m2: 1, rgb: [1, 2, 3] });
        await assert.rejects(sliceField(file, { ...options, position: 7 }), { code: 'INVALID_INPUT', message: /misses the mesh \(z from 0 to 1 m\)/ });
        await assert.rejects(sliceField(file, { ...options, field: 'H' }), { code: 'NOT_FOUND', message: /has no H; it holds B, mu_r, material/ });

        const { columns, rows, outside } = await sampleFields(file, { fields: ['B', 'mu_r'], points: [[.5, .25, .5], [1.5, .8, .1], [5, 0, 0]], materials });
        assert.deepEqual(columns, ['x', 'y', 'z', 'material', 'Bx', 'By', 'Bz', 'Br', 'Bt', 'mu_r']);
        assert.deepEqual(rows[0].slice(3, 7).concat(rows[0][9]), ['iron', 1, 0, 0, 1000]);
        assert.ok(Math.abs(rows[1][7] - 3 * .8 / 1.7) < 1e-5 && Math.abs(rows[1][8] - 3 * 1.5 / 1.7) < 1e-5, 'radial and tangential parts');
        assert.deepEqual(rows[2], [5, 0, 0, null, null, null, null, null, null, null]);
        assert.equal(outside, 1);
    }
    const cut = path.join(temp, 'cut.vtu'), whole = vtu(BOX, WEDGES, fieldsOf(4));
    await fs.writeFile(cut, whole.subarray(0, whole.length - 200));
    await assert.rejects(sliceField(cut, { field: 'material', axis: 'z', position: .5, width: 200, materials }), { code: 'NOT_READY' });
    await fs.writeFile(cut, 'x');
    await assert.rejects(sliceField(cut, { field: 'B', component: 'x', axis: 'z', position: 0, width: 200 }), { code: 'INVALID_FIELD' });
});

test('a 3D result: summary, pictures, values and a mesh-only run', async t => {
    const f = await fixture(t), id = 'results/run';
    const write = async (name, content) => { const target = path.join(f.base, 'outputs', 'user_a', 'run', ...name.split('/')); await fs.mkdir(path.dirname(target), { recursive: true }); await fs.writeFile(target, content); };
    const report = { engine: 'fem3d', dimension: 3, status: 'not_converged', materials: ['air', 'iron', 'magnet'], warnings: [`coarse mesh in ${path.join(f.base, 'outputs', 'user_a', 'run')}`] };
    await write('fem_report.json', JSON.stringify(report));
    await write('Torque/torque.csv', 'step,rotor_angle_deg,torque_Nm,converged\n0,0,1.5,1\n1,5,-0.5,0\n');
    await write('Forces/forces.csv', 'step,rotor_angle_deg,body,force_x_N,force_y_N,force_z_N,torque_x_Nm,torque_y_Nm,torque_z_Nm\n0,0,magnet,1,0,0,0,0,2\n0,0,_other,-1,0,0,0,0,-2\n1,5,magnet,3,0,0,0,0,-1\n1,5,_other,-3,0,0,0,0,1\n');
    await write('Fields/step_0000.vtu', vtu(BOX, WEDGES, fieldsOf(4))); await write('Fields/step_0001.vtu', vtu(BOX, TETRAHEDRA, fieldsOf(12)));
    await write('.inputs/config.yaml', 'dimension: 3\nmaterials: {iron: {rgb: [9, 8, 7]}, magnet: {rgb: [300, 0, 0]}}\n');
    const summary = await f.call('result_summary', { id });
    assert.equal(summary.converged, false);
    assert.deepEqual([summary.steps, summary.totalSteps], [[0, 1], 2]);
    assert.deepEqual([summary.torque.mean_Nm, summary.torque.peak_to_peak_Nm, summary.torque.not_converged_steps], [.5, 2, [1]]);
    assert.deepEqual(summary.forces.bodies.map(b => [b.body, b.steps, b.mean_force_N[0], b.peak_to_peak_force_N[0], b.mean_torque_Nm[2], b.peak_to_peak_torque_Nm[2]]), [['magnet', 2, 2, 2, .5, 3], ['_other', 2, -2, 2, -.5, 3]]);
    assert.equal(summary.motion, null);
    assert.equal(summary.iron_loss, null);
    assert.deepEqual(summary.warnings, ['3D: some steps did not converge; their results are diagnostic.', `3D: coarse mesh in results${path.sep}run`]);
    const slice = await f.call('result_field3d_slice', { id, field: 'material' });
    assert.deepEqual([slice.step, slice.file, slice.materials[0].rgb], [1, `${id}/Fields/step_0001.vtu`, [9, 8, 7]]);
    assert.equal(slice.picture.subarray(1, 4).toString(), 'PNG');
    await assert.rejects(f.call('result_field3d_slice', { id, step: 5 }), { code: 'NOT_FOUND', message: /there are 2 steps with fields, 0 to 1/ });
    await assert.rejects(f.call('result_field3d_slice', { id, bounds: [1, 0, 0, 1] }), { code: 'INVALID_INPUT' });
    const circle = await f.call('result_field3d_sample', { id, step: 0, circle: { radius: .5, z: .5, count: 3, start_deg: 15, span_deg: 90 } });
    assert.deepEqual([circle.columns[0], circle.rows.map(row => row[0]), circle.outside], ['theta_deg', [15, 45, 75], 0]);
    for (const wrong of [{}, { points: [[0, 0, 0]], circle: { radius: 1, z: 0 } }]) await assert.rejects(f.call('result_field3d_sample', { id, ...wrong }), { code: 'INVALID_INPUT' });

    // the iron loss belongs to the run: its own file on the mesh of the first step
    await assert.rejects(f.call('result_field3d_slice', { id, field: 'loss_density' }), { code: 'NOT_FOUND', message: /no iron loss/ });
    const row = { hysteresis: 1, eddy: 2, total: 3 };
    await write('IronLoss/iron_loss.json', JSON.stringify({ period_s: .02, steps: 2, unit: 'W', materials: [{ material: 'iron', ...row }], total: row, warnings: ['kept in the report'] }));
    await write('IronLoss/density.vtu', vtu(BOX, WEDGES, [['loss_density', 'Float64', 1, [7, 7, 0, 0]], ['material', 'Int32', 1, [1, 1, 2, 2]]]));
    const lossy = await f.call('result_summary', { id });
    assert.deepEqual([lossy.iron_loss.file, lossy.iron_loss.total, lossy.iron_loss.materials[0].material], [`${id}/IronLoss/iron_loss.json`, row, 'iron']);
    assert.deepEqual(lossy.warnings, summary.warnings, 'its warnings are those of the report');
    const loss = await f.call('result_field3d_slice', { id, field: 'loss_density', step: 1 });
    assert.deepEqual([loss.step, loss.file, loss.materials.map(m => m.max)], [null, `${id}/IronLoss/density.vtu`, [7, 0]]);
    assert.deepEqual((await f.call('result_field3d_sample', { id, fields: ['loss_density'], points: [[.5, .25, .5]] })).rows[0].slice(3), ['iron', 7]);
    await assert.rejects(f.call('result_field3d_sample', { id, fields: ['B', 'loss_density'], points: [[0, 0, 0]] }), { code: 'INVALID_INPUT', message: /ask for it alone/ });

    // a model without a rotor: its steps in place of the torque
    await fs.rename(path.join(f.base, 'outputs', 'user_a', 'run', 'Torque'), path.join(f.temp, 'Torque'));
    await write('Steps/steps.csv', 'step,coenergy_J,energy_J,converged,seconds,step_splits,a,b_x_m,a,b_y_m,a,b_z_m,pin_x_m,pin_y_m,pin_z_m\n0,2,1,1,3,0,0,0,0,0,0,1\n1,3,1,0,3,0,0,0,-0.001,0,0,2\n2,4,1,1,3,0,0\n');
    const still = await f.call('result_summary', { id });
    assert.equal(still.torque, null);
    assert.deepEqual(still.motion, { file: `${id}/Steps/steps.csv`, steps: 2, first_coenergy_J: 2, last_coenergy_J: 3, slides: [{ name: 'a,b', first_m: [0, 0, 0], last_m: [0, 0, -.001] }, { name: 'pin', first_m: [0, 0, 1], last_m: [0, 0, 2] }], not_converged_steps: [1] });

    // a mesh-only run of a section model: the section's triangles, their regions named by the mesh check
    await fs.rename(path.join(f.base, 'outputs', 'user_a', 'run', 'Fields'), path.join(f.temp, 'Fields'));
    for (const name of ['Steps', 'Forces']) await fs.rename(path.join(f.base, 'outputs', 'user_a', 'run', name), path.join(f.temp, name));
    await write('fem_report.json', JSON.stringify({ ...report, status: 'mesh_only', warnings: [] }));
    await write('Mesh/section.vtu', vtu(BOX.slice(0, 6), HALVES, [['region', 'Int32', 1, [4, 4, 5, 5]]]));
    await write('Mesh/mesh_check.json', JSON.stringify({ faces: [{ face: 4, material: 'magnet' }, { face: 5, material: null }] }));
    const meshed = await f.call('result_summary', { id });
    assert.deepEqual([meshed.converged, meshed.steps, meshed.torque, meshed.motion, meshed.forces], [null, [], null, null, null]);
    const section = await f.call('result_field3d_slice', { id, field: 'material', bounds: [0, 2, 0, 1] });
    assert.deepEqual(section.materials.map(entry => [entry.material, entry.area_m2]), [['air', 1], ['magnet', 1]]);
    assert.equal(section.plane.section, true);
    await assert.rejects(f.call('result_field3d_slice', { id, field: 'material', axis: 'x' }), { code: 'INVALID_INPUT' });
    await assert.rejects(f.call('result_field3d_slice', { id }), { code: 'NOT_FOUND', message: /no field files/ });
    await assert.rejects(f.call('result_field3d_sample', { id, points: [[0, 0, 0]] }), { code: 'NOT_FOUND' });
});

test('the manuals and the starter files', async t => {
    const f = await fixture(t);
    const { sections } = await f.call('config_reference', { document: '3d' });
    assert.ok(sections.some(entry => entry.section === 'Whole 3D models (mesh_3d)' && entry.level === 2));
    assert.ok(!sections.some(entry => entry.section.startsWith('mesh_3d')), 'comments in code blocks are no headings');
    const section = await f.call('config_reference', { document: '3d', section: 'whole 3d' });
    assert.match(section.content, /^## Whole 3D models/);
    assert.ok(!section.content.includes('\n## '));
    const all = await f.call('config_reference', { document: '3d', section: sections[0].section });
    const next = await f.call('config_reference', { document: '3d', section: sections[0].section, offset: all.nextOffset });
    assert.ok(next.content.length > 0 && !all.content.includes(next.content.slice(0, 200)));
    await assert.rejects(f.call('config_reference', { document: '2d', section: 'nothing like it' }), { code: 'NOT_FOUND', message: /Coordinates and boundaries/ });

    const status = await f.call('workspace_status');
    assert.deepEqual([status.solver2d.available, status.solver3d], [false, SOLVER]);
    for (const kind of ['fem3d', 'fem3d_cad']) {
        const { content, model } = await f.call('yaml_template', { kind }), config = yaml.load(content);
        assert.equal(config.dimension, 3);
        assert.equal(fileReferences(config).length, 1);
        const used = config.section ? config.section.parts.map(rule => rule.material) : Object.keys(config.mesh_3d.parts);
        assert.deepEqual([...new Set(used)].sort(), Object.keys(config.materials).filter(name => name !== 'air').sort());
        const inspected = await f.call('yaml_inspect', { content });
        assert.deepEqual([inspected.valid, inspected.diagnostics, inspected.summary.engine], [true, [], 'fem3d']);
        if (!model) continue;
        const parts = JSON.parse(model.content).parts;
        assert.ok(parts.every(part => config.section.parts.some(({ match }) => Object.entries(match).every(([key, value]) => part[key] === value))), 'every part has a rule');
    }
});

test('an executable that is not the 3D solver is reported, not trusted', async () => {
    const solver = new Solver3d(() => ({ path: process.execPath, available: true }));
    const own = path.join(os.tmpdir(), 'omfdm-view-own');
    assert.equal(await solver.run(['-p', 'JSON.stringify(process.env.TMPDIR)'], { temporary: own }), own);
    const { available, error } = await solver.capabilities();
    assert.equal(available, false);
    assert.match(error, /gave no answer/);
    assert.deepEqual(await new Solver3d(() => ({ path: 'none', available: false })).capabilities(), { available: false });
    const running = solver.query(['-e', 'setInterval(() => {}, 1000)']), waiting = solver.query(['--inspect', 'none']);
    const ended = Promise.all([assert.rejects(running), assert.rejects(waiting, { code: 'NOT_READY' }, 'a query still waiting at the shutdown starts nothing')]);
    await solver.close();
    await ended;
});

test('queries: two at the same time, one of each workspace, and none for a client that left', async () => {
    const solver = new Solver3d(() => ({ path: 'solver', available: true })), started = [], ends = new Map();
    solver.run = ([name]) => new Promise(resolve => { started.push(name); ends.set(name, resolve); });
    const settle = () => new Promise(resolve => setImmediate(resolve)), stop = new AbortController();
    const ask = (name, owner, cancelled) => solver.query([name], { owner, cancelled });
    const a1 = ask('a1', 'a'), a2 = ask('a2', 'a'), b1 = ask('b1', 'b'), left = assert.rejects(ask('c1', 'c', stop.signal), { code: 'CANCELLED' }), d1 = ask('d1', 'd');
    await settle(); assert.deepEqual(started, ['a1', 'b1'], 'the second query of a workspace lets another workspace pass');
    stop.abort(); await left;
    ends.get('b1')(); await b1; await settle(); assert.deepEqual(started, ['a1', 'b1', 'd1']);
    ends.get('a1')(); await a1; await settle(); assert.deepEqual(started, ['a1', 'b1', 'd1', 'a2']);
    ends.get('a2')(); ends.get('d1')(); await Promise.all([a2, d1]);
    assert.deepEqual([solver.turns.busy.size, solver.turns.waiting.length], [0, 0]);
});

test('a query runs with the limits of the server, and its temporary folder goes also when it is killed', async t => {
    const { environment } = require('../automation/concurrency'), f = await fixture(t);
    const solver = new Solver3d(() => ({ path: process.execPath, available: true }), { timeout: 1500, environment: () => environment({ threads: 3, memoryGb: 2, elements: null }) });
    assert.deepEqual(await solver.run(['-p', 'JSON.stringify([process.env.OMP_NUM_THREADS, process.env.OMFDM_MAX_MEMORY_GB])']), ['3', '2']);
    let folder;
    const run = solver.run.bind(solver);
    solver.run = (args, options) => { folder = options.temporary; return run(['-e', 'require("fs").writeFileSync(require("path").join(process.env.TMPDIR, "left"), "x"); setInterval(() => {}, 1000)'], options); };
    await f.put('models/a.step', 'x');
    await assert.rejects(solver.inspect(f.ws, 'models/a.step'), { code: 'TIMEOUT' });
    await assert.rejects(fs.access(folder), { code: 'ENOENT' });
    assert.equal(solver.pending.size, 0);
});
