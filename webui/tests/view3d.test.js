'use strict';
// The 3D view: the geometry of its worker, STL files and the server's meshes and fields.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const os = require('node:os');
const path = require('node:path');
const express = require('express');
const { Workspace, noLinks, fail } = require('../automation/workspace');
const { installView3dRoutes } = require('../automation/gui-view3d');
const { Solver3d } = require('../automation/fem3d');
const { isAir, modelMesh, resultMesh } = require('../automation/view3d');
const { ModelCache } = require('../automation/model-cache');
const view3d = require('../automation/view3d-settings');
const storage = require('../automation/storage');
const { privateDirectory } = require('../automation/access');
const near = (a, b, tolerance = 1e-6) => assert.ok(Math.abs(a - b) <= tolerance * Math.max(1, Math.abs(b)), `${a} instead of ${b}`);
const module3d = name => import(`../public/js/view3d/${name}.js`);

// A box of nx x ny x nz unit cubes, each as two prisms (corners 6) or six tetrahedra (4); group: the layer in z.
function box(corners, nx, ny, nz) {
    const at = (i, j, k) => (k * (ny + 1) + j) * (nx + 1) + i, points = [], connectivity = [], group = [];
    for (let k = 0; k <= nz; ++k) for (let j = 0; j <= ny; ++j) for (let i = 0; i <= nx; ++i) points.push(i, j, k);
    for (let k = 0; k < nz; ++k) for (let j = 0; j < ny; ++j) for (let i = 0; i < nx; ++i) {
        const low = [at(i, j, k), at(i + 1, j, k), at(i, j + 1, k), at(i + 1, j + 1, k)], high = low.map(p => p + (nx + 1) * (ny + 1));
        if (corners === 6) for (const [a, b, c] of [[0, 1, 3], [0, 3, 2]]) { connectivity.push(low[a], low[b], low[c], high[a], high[b], high[c]); group.push(k); }
        // the six paths along the edges from one corner of the cube to the opposite one
        else for (const [a, b] of [[low[1], low[3]], [low[1], high[1]], [low[2], low[3]], [low[2], high[2]], [high[0], high[1]], [high[0], high[2]]]) { connectivity.push(low[0], a, b, high[3]); group.push(k); }
    }
    return { corners, cells: group.length, points: Float32Array.from(points), connectivity: Uint32Array.from(connectivity), group: Int32Array.from(group) };
}
const area = positions => { let sum = 0; for (let t = 0; t < positions.length; t += 9) { const p = positions.subarray(t, t + 9), a = [p[3] - p[0], p[4] - p[1], p[5] - p[2]], b = [p[6] - p[0], p[7] - p[1], p[8] - p[2]]; sum += Math.hypot(a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]) / 2; } return sum; };

test('the outside of the visible elements and cuts through them', async () => {
    const m = await module3d('mesh');
    for (const corners of [4, 6]) {
        const mesh = box(corners, 3, 2, 2), beyond = m.neighbours(mesh), all = new Uint8Array(mesh.cells).fill(1);
        const outside = m.triangles(mesh, m.surface(mesh, beyond, all));
        near(area(outside.positions), 2 * (3 * 2 + 3 * 2 + 2 * 2));
        // one layer alone shows the faces towards the hidden one
        const lower = mesh.group.map(k => k === 0 ? 1 : 0);
        near(area(m.triangles(mesh, m.surface(mesh, beyond, lower)).positions), 2 * (3 * 2 + 3 + 2));
        for (const [normal, offset, expected] of [[[0, 0, 1], .3, 6], [[0, 0, 1], 1, 6], [[1, 0, 0], 1.5, 4], [[-1, 0, 0], -1.5, 4], [[0, 0, 1], 5, 0], [m.unit([1, 1, 0]), 2.5 / Math.SQRT2, 4 * Math.SQRT2]])
            near(area(m.cut(mesh, all, normal, offset).positions), expected);
        near(area(m.cut(mesh, lower, [1, 0, 0], 1.5).positions), 2);
        const half = m.keptSide(mesh, [0, 0, 1], 1);
        assert.deepEqual([...half], [...lower]);
        assert.deepEqual(m.bounds(mesh, lower), { low: [0, 0, 0], high: [3, 2, 1] });
        assert.equal(m.bounds(mesh, new Uint8Array(mesh.cells)), null);
    }
});

test('the inner diagonal of a drawn polygon is no element edge', async () => {
    const m = await module3d('mesh'), mesh = box(6, 1, 1, 1), { sides } = m.triangles(mesh, Uint32Array.of(2)); // a side face: a square
    // of each triangle: which of its sides (opposite corner 0, 1, 2) are edges
    const drawn = [0, 1].map(t => [0, 1, 2].map(side => [0, 1, 2].some(corner => sides[12 * t + 4 * corner + side] === 0)));
    assert.deepEqual(drawn, [[true, false, true], [true, true, false]]);
});

test('a surface shows its outline, not its triangles', async () => {
    const m = await module3d('mesh');
    // two coplanar triangles of a part, one more across a fold, one of another part beside them
    const surface = { corners: 3, cells: 4, group: Int32Array.of(0, 0, 0, 1), points: Float32Array.of(0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, .5, .5, 1, 2, 0, 0), connectivity: Uint32Array.of(0, 1, 2, 2, 3, 0, 3, 2, 4, 1, 5, 2) };
    const sides = m.outlines(surface);
    assert.deepEqual([...sides], [0b101, 0b101, 0b111, 0b111]);
    const drawn = m.triangles(surface, Uint32Array.of(0, 1, 2, 3), sides).sides;
    assert.equal(Math.min(drawn[1], drawn[5], drawn[9]), 255);
    assert.equal(Math.min(drawn[0], drawn[4], drawn[8]), 0);
});

test('element quality: regular, flat and thin elements, volumes, the worst first', async () => {
    const m = await module3d('mesh'), h = Math.sqrt(3) / 2;
    const regular = { corners: 4, cells: 2, group: Int32Array.of(0, 1), connectivity: Uint32Array.of(0, 1, 2, 3, 0, 1, 2, 4), points: Float32Array.of(0, 0, 0, 1, 0, 0, .5, h, 0, .5, h / 3, Math.sqrt(2 / 3), .5, h / 3, .01) };
    const q = m.quality(regular);
    near(q.shape[0], 1); near(q.aspect[0], 1); near(q.size[0], 1); near(q.volume[0], Math.SQRT2 / 12);
    assert.ok(q.shape[1] < .15);
    const s = m.statistics(regular, q, 'shape', Uint8Array.of(1, 1));
    assert.deepEqual([s.count, s.bins.length, s.bins.at(-1), s.worst.map(w => w.cell), s.rows.map(r => r.elements)], [2, 20, 1, [1, 0], [1, 1]]);
    assert.deepEqual(m.statistics(regular, q, 'aspect', Uint8Array.of(1, 1)).worst.map(w => w.cell), [1, 0]);
    assert.equal(m.statistics(regular, q, 'size', Uint8Array.of(0, 0)).count, 0);
    // elements without a size or with an edge of length zero do not spoil the scale of the others
    const odd = { size: Float32Array.of(0, 1, 4, 2), aspect: Float32Array.of(Infinity, Infinity, Infinity, Infinity), shape: new Float32Array(4), volume: new Float32Array(4) };
    const four = { ...regular, cells: 4, group: new Int32Array(4), connectivity: new Uint32Array(16) }, all = new Uint8Array(4).fill(1);
    const sizes = m.statistics(four, odd, 'size', all), aspects = m.statistics(four, odd, 'aspect', all);
    near(sizes.edges[0], 1); near(sizes.edges.at(-1), 4);
    assert.deepEqual([sizes.bins[0], sizes.bins.at(-1), sizes.bins.reduce((a, b) => a + b)], [2, 1, 4]);
    assert.ok(aspects.edges.every(Number.isFinite)); assert.equal(aspects.bins.at(-1), 4);
    // a prism is judged by its triangle, not by its height
    const thin = box(6, 2, 1, 1); for (let k = 2; k < thin.points.length; k += 3) thin.points[k] *= .01;
    const p = m.quality(thin);
    near(p.shape[0], 4 * Math.sqrt(3) * .5 / 4); near(p.volume.reduce((a, b) => a + b), .02); near(p.aspect[0], Math.SQRT2 / .01, 1e-5);
    near(m.quality(box(4, 2, 2, 2)).volume.reduce((a, b) => a + b), 8);
});

test('field components, their usual range and the element under the pointer', async () => {
    const m = await module3d('mesh'), mesh = box(6, 2, 2, 2), n = mesh.cells, vectors = new Float32Array(3 * n);
    for (let c = 0; c < n; ++c) { const [x, y] = m.centre(mesh, c); vectors.set([-y, x, 3], 3 * c); } // a turn about the z axis
    const [x, y] = m.centre(mesh, 5), r = Math.hypot(x, y);
    near(m.scalar(mesh, vectors, 3, 'r')[5], 0); near(m.scalar(mesh, vectors, 3, 't')[5], r); near(m.scalar(mesh, vectors, 3, 'z')[5], 3); near(m.scalar(mesh, vectors, 3)[5], Math.hypot(r, 3));
    const spread = Float32Array.from({ length: 1001 }, (_, k) => k === 1000 ? 1e9 : k), all = new Uint8Array(1001).fill(1);
    assert.deepEqual(m.usualRange(spread, all), [5, 995]);
    assert.deepEqual(m.usualRange(spread, new Uint8Array(1001)), [0, 1]);
    const one = m.usualRange(Float32Array.of(2, 2), Uint8Array.of(1, 1));
    assert.ok(one[0] === 2 && one[1] > 2);

    const chosen = new Uint8Array(n).fill(1), faces = m.surface(mesh, m.neighbours(mesh), chosen), look = [[1.6, .2, 9], [0, 0, -1]];
    const top = m.pick(mesh, faces, null, ...look, null);
    near(top.point[2], 2); assert.equal(mesh.group[top.cell], 1);
    // a cut opens the view onto the lower layer
    const plane = { normal: [0, 0, 1], offset: .5 }, section = m.cut(mesh, chosen, plane.normal, plane.offset), below = m.pick(mesh, faces, section, ...look, plane);
    near(below.point[2], .5); assert.equal(mesh.group[below.cell], 0);
    assert.equal(m.pick(mesh, faces, section, [9, 9, 9], [0, 0, -1], plane), null);
    assert.equal(m.outline(mesh, 0).length, 9 * 6);
});

test('the camera shows the whole box, turns and hits what it draws', async () => {
    const { Camera } = await module3d('camera'), camera = new Camera(), low = [0, 0, 0], high = [.2, .1, .05];
    camera.middle = [.1, .05, .025];
    const project = p => { const a = camera.matrix(1.5); return [0, 1, 2].map(i => a[i] * p[0] + a[4 + i] * p[1] + a[8 + i] * p[2] + a[12 + i]); };
    for (const [azimuth, elevation] of [[-60, 30], [0, 0], [-90, 90], [200, -45]]) {
        camera.look(azimuth, elevation); camera.fit({ low, high }, 1.5);
        for (let k = 0; k < 8; ++k) assert.ok(project([0, 1, 2].map(i => k >> i & 1 ? high[i] : low[i])).every(x => Math.abs(x) <= 1));
    }
    camera.look(-90, 90);
    assert.ok(project(high)[0] > project(low)[0] && project(high)[1] > project(low)[1], 'x to the right, y upwards');
    // the ray through a picture point meets what is drawn there; zooming keeps it there
    const picture = () => { const { origin } = camera.ray(.3, -.2); return project(origin); };
    camera.turn(30, 40); near(picture()[0], .3 * 2 / 1.5); near(picture()[1], .4);
    const { origin } = camera.ray(.3, -.2); camera.zoom(.5, .3, -.2);
    near(project(origin)[0], .3 * 2 / 1.5); near(project(origin)[1], .4);
});

test('STL files: binary and text, shells as parts, broken files', async () => {
    const { readStl } = await module3d('stl');
    const tetrahedron = shift => [[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]].flat().flatMap(k => [[shift, 0, 0], [shift + 1, 0, 0], [shift, 1, 0], [shift, -0, 1]][k]);
    const values = [...tetrahedron(0), ...tetrahedron(5)], binary = new DataView(new ArrayBuffer(84 + 50 * 8));
    binary.setUint32(80, 8, true);
    for (let t = 0; t < 8; ++t) for (let k = 0; k < 9; ++k) binary.setFloat32(84 + 50 * t + 12 + 4 * k, values[9 * t + k], true);
    const text = new TextEncoder().encode('solid a\n' + Array.from({ length: 8 }, (_, t) => `facet normal 0 0 0\nouter loop\n${[0, 1, 2].map(k => `vertex ${values.slice(9 * t + 3 * k, 9 * t + 3 * k + 3).join(' ')}`).join('\n')}\nendloop\nendfacet`).join('\n') + '\nendsolid');
    for (const buffer of [binary.buffer, text.buffer]) {
        const { header, mesh } = readStl(buffer);
        assert.deepEqual([header.points, mesh.cells, header.groups.map(g => g.name), [...mesh.group]], [8, 8, ['Shell 0', 'Shell 1'], [0, 0, 0, 0, 1, 1, 1, 1]]);
        near(Math.max(...mesh.points), .006, 1e-9);
    }
    assert.throws(() => readStl(new TextEncoder().encode('no solid at all').buffer), /not a readable STL/);
    assert.throws(() => readStl(binary.buffer.slice(0, 200)), /not a readable STL/);
    for (const buffer of [binary.buffer, text.buffer]) assert.throws(() => readStl(buffer, 1, 7), /8 triangles; this server shows up to 7/);
});

test('the 3D solver ends when its caller cancels, and does not start for one that is gone', async () => {
    const solver = new Solver3d(() => ({ available: true, path: process.execPath })), stop = new AbortController(), begun = Date.now();
    const endless = solver.query(['-e', 'setInterval(() => {}, 1000)'], { cancelled: stop.signal }), next = solver.query(['-e', 'console.log(1)'], { cancelled: stop.signal });
    const both = Promise.all([assert.rejects(endless, { code: 'CANCELLED' }), assert.rejects(next, { code: 'CANCELLED' })]);
    setTimeout(() => stop.abort(), 200);
    await both;
    assert.ok(Date.now() - begun < 20000 && !solver.children.size);
    assert.equal(await solver.query(['-e', 'console.log(1)']), 1);
});

// A folder of an application, with its private server folder
async function temporary(t) {
    const base = await fs.mkdtemp(path.join(await fs.realpath(os.tmpdir()), 'omfdm-view3d-base-')), directory = privateDirectory(base);
    await fs.mkdir(directory, { recursive: true });
    t.after(async () => { for (const folder of [base, directory]) { await noLinks(folder, { missing: true }); await fs.rm(folder, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 }); } });
    return base;
}
test('a client that left before its model request was handled starts no solver', async t => {
    const base = await temporary(t);
    const ws = new Workspace(base, 'user_a');
    await ws.init(); await fs.writeFile(await ws.resolve('models/a.step', { create: true }), 'step');
    let arrived, handled;
    const came = new Promise(resolve => { arrived = resolve; }), asked = new Promise(resolve => { handled = resolve; });
    const app = express();
    // as the login check does, the handler comes later than the request; here after the client has gone
    app.use((req, res, next) => { res.once('close', () => setImmediate(next)); arrived(); });
    installView3dRoutes(app, base, async () => ({ solver3d: { tools: async () => null, async preview(ws, id, output, cancelled) { handled(cancelled.aborted); fail('CANCELLED', 'cancelled', 499); } } }));
    const server = await new Promise(resolve => { const s = app.listen(0, '127.0.0.1', () => resolve(s)); });
    t.after(() => server.close());
    const leave = new AbortController();
    const left = assert.rejects(fetch(`http://127.0.0.1:${server.address().port}/api/view3d/models/a.step?userId=user_a`, { signal: leave.signal }), { name: 'AbortError' });
    await came; leave.abort(); await left;
    assert.equal(await asked, true);
});

test('the cache keeps what was used last, within its room', async t => {
    const base = await temporary(t), cache = new ModelCache(base);
    const key = k => String(k).repeat(64), store = async k => {
        const { folder, done } = await cache.work();
        await fs.writeFile(path.join(folder, 'model.vtu'), Buffer.alloc(400 * 1024));
        const kept = await cache.keep(key(k), folder, { kind: 'cad', parts: [] });
        await done();
        if (kept) { const at = new Date(Date.now() - (10 - k) * 60000); await fs.utimes(path.join(cache.directory, key(k), 'model.json'), at, at); }
        return kept;
    };
    const held = async () => (await cache.entries()).map(({ folder }) => path.basename(folder)[0]).sort().join('');
    await view3d.save(base, 'cacheMib', 1);
    for (const k of [1, 2]) await (await store(k)).done();
    const used = await cache.take(key(1)); // now the newest, and in use
    await (await store(3)).done();
    assert.equal(await held(), '13', 'the one not used for the longest time went');
    assert.equal(await cache.trim(0), 1); assert.equal(await held(), '1', 'what is being read stays');
    await used.done(); assert.equal(await cache.trim(0), 1); assert.equal(await held(), '');
    await (await store(4)).done(); const old = new Date(Date.now() - 31 * 86400000);
    await fs.utimes(path.join(cache.directory, key(4), 'model.json'), old, old);
    await fs.mkdir(path.join(cache.directory, 'work-left')); // by a server that was killed
    assert.equal(await cache.trim(), 2);
    assert.equal(await cache.take(key(4)), null);
    // an entry that cannot be read back is not lost: the caller still has the file
    const { folder, done } = await cache.work(), file = path.join(folder, 'model.vtu'), log = console.error;
    await fs.writeFile(file, 'surface'); cache.taken = async () => null; console.error = () => {};
    try { assert.equal(await cache.keep(key(5), folder, {}), null); } finally { console.error = log; }
    assert.equal(await fs.readFile(file, 'utf8'), 'surface');
    await done();
});

test('the limits of the 3D view: settings, environment, server CLI', async t => {
    const { effective } = view3d, pick = ({ maxElements, cacheMib }) => [maxElements, cacheMib];
    assert.deepEqual(pick(effective({}, {})), [8388608, 1024]);
    assert.deepEqual(pick(effective({ view3d: { maxElements: 5000, cacheMib: 0 } }, {})), [5000, 0]);
    assert.deepEqual(pick(effective({ view3d: { maxElements: 'all', cacheMib: -1 } }, { OMFDM_MODEL_CACHE_MIB: 'x' })), [8388608, 1024]);
    const fixed = effective({ view3d: { cacheMib: 5 } }, { OMFDM_MODEL_CACHE_MIB: '0', OMFDM_VIEW3D_MAX_ELEMENTS: '2000' });
    assert.deepEqual([pick(fixed), fixed.fixed], [[2000, 0], { maxElements: 'OMFDM_VIEW3D_MAX_ELEMENTS', cacheMib: 'OMFDM_MODEL_CACHE_MIB' }]);
    const base = await temporary(t), { run } = require('../automation/admin-cli'), log = console.log, lines = [];
    t.after(() => { console.log = log; });
    console.log = line => lines.push(line);
    await run(base, ['view3d', 'set-max-elements', '20000000']);
    await run(base, ['view3d', 'set-cache-mib', '64']);
    for (const bad of [['set-max-elements', '10'], ['set-cache-mib', '-1'], ['set-cache-mib', '1.5'], ['set-cache-mib', '']]) await assert.rejects(run(base, ['view3d', ...bad]), /a whole number from/);
    for (const bad of [['set-cache-mib'], ['bigger', '1'], []]) await assert.rejects(run(base, ['view3d', ...bad]), /Use view3d show/);
    assert.deepEqual(storage.readSettings(base).view3d, { maxElements: 20000000, cacheMib: 64 });
    await run(base, ['view3d', 'set-max-elements', 'default']);
    lines.length = 0; await run(base, ['view3d', 'show']);
    assert.deepEqual(JSON.parse(lines[0]), { maxElements: 8388608, cacheMib: 64, cached: { models: 0, mib: 0 }, setByEnvironment: [] });
    await run(base, ['view3d', 'clear-cache']);
});

test('the progress of a download', async () => {
    const { arrived } = await module3d('loading');
    assert.deepEqual([arrived('the mesh', 2.51e6, 28e6), arrived('the mesh', 1200)], ['Receiving the mesh: 2.5 MB of 28 MB', 'Receiving the mesh: 1 kB']);
});

test('the notice while loading: overlapping tasks keep their own text', async () => {
    const { Loading } = await module3d('loading');
    const parts = Object.fromEntries(['strong', 'span', 'progress', 'small'].map(tag => [tag, { textContent: '', removeAttribute() { this.value = undefined; } }]));
    const root = { dataset: {}, hidden: true, querySelector: tag => parts[tag] }, loading = new Loading(root), seen = () => [root.hidden, parts.strong.textContent, parts.span.textContent, parts.progress.value];
    const load = loading.start('Loading a', true);
    load.report('Preparing');
    const draw = loading.start('Updating');
    assert.deepEqual(seen(), [false, 'Loading a', 'Preparing', undefined]);
    draw.report('Receiving', .5);
    assert.deepEqual(seen(), [false, 'Loading a', 'Receiving', .5]);
    draw.end();
    assert.deepEqual(seen(), [false, 'Loading a', 'Preparing', undefined]);
    load.end();
    assert.equal(root.hidden, true);
});

test('colour tables', async () => {
    const { lookup, partColour } = await module3d('colours');
    for (const name of ['magnitude', 'signed', 'badHigh', 'badLow']) assert.ok(lookup(name).length === 256 && lookup(name).flat().every(v => Number.isInteger(v) && v >= 0 && v <= 255));
    assert.deepEqual(lookup('badLow')[0], lookup('badHigh')[255]);
    assert.equal(new Set(Array.from({ length: 24 }, (_, k) => String(partColour(k)))).size, 24);
});

// ---- the server ----
function vtu(mesh, arrays) {
    const parts = [], tags = [];
    let offset = 0;
    const add = (type, name, components, array) => {
        const data = Buffer.from(array.buffer), length = Buffer.alloc(8);
        length.writeBigUInt64LE(BigInt(data.length));
        parts.push(length, data); tags.push(`<DataArray type="${type}" Name="${name}" NumberOfComponents="${components}" format="appended" offset="${offset}"/>`); offset += 8 + data.length;
    };
    add('Float64', 'Points', 3, Float64Array.from(mesh.points)); add('Int64', 'connectivity', 1, BigInt64Array.from(mesh.connectivity, BigInt));
    for (const [name, type, components, values] of arrays) add(type, name, components, values);
    return Buffer.concat([Buffer.from(`<?xml version="1.0"?>\n<VTKFile type="UnstructuredGrid" version="1.0" byte_order="LittleEndian" header_type="UInt64">\n<Piece NumberOfPoints="${mesh.points.length / 3}" NumberOfCells="${mesh.cells}">\n${tags.join('\n')}\n<AppendedData encoding="raw">\n_`), ...parts, Buffer.from('\n</AppendedData></VTKFile>')]);
}
test('results and model files go to the browser as meshes and fields', async t => {
    const temp = await fs.mkdtemp(path.join(await fs.realpath(os.tmpdir()), 'omfdm-view3d-unit-')), base = path.join(temp, 'workspace');
    await fs.mkdir(base);
    const ws = new Workspace(base, 'user_a');
    await ws.init();
    const mesh = box(6, 2, 2, 2), n = mesh.cells, B = Float64Array.from({ length: 3 * n }, (_, k) => k / 7), run = async (name, files) => {
        for (const [file, content] of Object.entries(files)) { const target = await ws.resolve(`results/${name}/${file}`, { create: true, internal: true }); await fs.mkdir(path.dirname(target), { recursive: true }); await fs.writeFile(target, content); }
    };
    const field = vtu(mesh, [['material', 'Int32', 1, Int32Array.from(mesh.group, k => k - 1)], ['B', 'Float64', 3, B], ['secret', 'Float64', 1, new Float64Array(n)]]);
    const report = { engine: 'fem3d', status: 'ok', materials: ['iron'], warnings: ['careful'], estimate: { unknowns: 7 }, peak_memory_gb: 1 };
    await run('full', { 'fem_report.json': JSON.stringify(report), 'Fields/step_0000.vtu': field, 'Fields/step_0002.vtu': field, 'Torque/torque.csv': 'step,rotor_angle_deg,torque_Nm,converged\n0,0,1.5,1\n1,5,2.5,0\n',
        'Forces/forces.csv': 'step,rotor_angle_deg,body,force_x_N,force_y_N,force_z_N,torque_x_Nm,torque_y_Nm,torque_z_Nm\n0,0,iron, long,1,2,3,4,5,6\n0,0,_other,-1,-2,-3,-4,-5,-6\n1,5,iron, long,nan,2,3,4,5,6\n1,5,_other\n',
        '.inputs/config.yaml': 'materials:\n  iron: {rgb: [1, 2, 3], mu_r: 1000}\n', 'run-inputs.json': JSON.stringify({ files: [{ id: 'configs/m.yaml' }] }) });
    const triangles = { points: mesh.points, cells: 2, connectivity: Uint32Array.of(0, 1, 2, 1, 2, 3) };
    await run('section', { 'fem_report.json': JSON.stringify({ ...report, status: 'mesh_only' }), 'Mesh/section.vtu': vtu(triangles, [['region', 'Int32', 1, Int32Array.of(4, 9)]]), 'Mesh/mesh_check.json': JSON.stringify({ faces: [{ face: 4, material: null }, { face: 9, material: 'iron' }] }) });
    await run('broken', { 'fem_report.json': JSON.stringify({ ...report, status: 'error', error: 'no memory' }), 'Mesh/mesh.vtu': field.subarray(0, 900) });
    await run('empty', { 'fem_report.json': JSON.stringify({ ...report, status: 'error', error: 'no part in /srv/app/models/a.step' }) });
    await run('moved', { 'fem_report.json': JSON.stringify(report), 'Fields/step_0000.vtu': field, 'Steps/steps.csv': 'step,coenergy_J,converged,step_splits,pin_x_m,pin_y_m,pin_z_m\n0,2,1,0,0,0,0.001\n' });
    await run('flat', { 'fem_report.json': JSON.stringify({ engine: 'fem' }) });
    await fs.writeFile(await ws.resolve('models/a.step', { create: true }), 'step');

    let waiting = null; // called when the solver starts, for a preview that ends only when it is cancelled
    let previews = 0, tools = null; // no tools: nothing is kept
    let folder = null, answer = { ok: true, kind: 'cad', cells: 'triangles', parts: [{ part: 1, name: '1' }] };
    const solver3d = { tools: async () => tools, async preview(at, id, output, cancelled) {
        ++previews;
        assert.equal(id, 'models/a.step'); folder = path.dirname(output);
        if (waiting) { waiting(); await new Promise(resolve => cancelled.addEventListener('abort', resolve)); fail('CANCELLED', 'cancelled', 499); }
        if (answer.ok) await fs.writeFile(output, vtu(triangles, [['part', 'Int32', 1, Int32Array.of(1, 1)]])); return answer;
    } };
    const app = express();
    const jobs = { async scrubReport(user, report) { assert.equal(user, 'user_a'); return JSON.parse(JSON.stringify(report).replaceAll('/srv/app', '[workspace]')); } };
    installView3dRoutes(app, base, async () => ({ solver3d, jobs }));
    const server = await new Promise(resolve => { const s = app.listen(0, '127.0.0.1', () => resolve(s)); });
    t.after(async () => { await new Promise(resolve => server.close(resolve)); await noLinks(temp); assert.ok(path.basename(temp).startsWith('omfdm-view3d-unit-')); await fs.rm(temp, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 }); await noLinks(privateDirectory(base), { missing: true }); await fs.rm(privateDirectory(base), { recursive: true, force: true, maxRetries: 10, retryDelay: 100 }); });
    const get = address => fetch(`http://127.0.0.1:${server.address().port}/api/view3d${address}${address.includes('?') ? '&' : '?'}userId=user_a`), { readMesh } = await module3d('mesh');
    const problem = async address => { const response = await get(address), { code, success } = await response.json(); assert.equal(success, false); return [response.status, code]; };

    const listed = await (await get('')).json();
    assert.deepEqual(listed.results.map(r => [r.name, r.steps, r.status, r.config]).sort(), [['broken', 0, 'error', null], ['empty', 0, 'error', null], ['full', 2, 'ok', 'm.yaml'], ['moved', 1, 'ok', null], ['section', 0, 'mesh_only', null]]);
    assert.deepEqual(listed.models.map(m => m.name), ['a.step']);

    const { result } = await (await get('/results/full')).json();
    assert.deepEqual([result.steps, result.hasMesh, result.sectionOnly, result.report.warnings, result.torque], [[0, 2], true, false, ['careful'], [{ step: 0, angle: 0, torque: 1.5, converged: true }, { step: 1, angle: 5, torque: 2.5, converged: false }]]);
    assert.deepEqual([result.moves, (await (await get('/results/moved')).json()).result.moves], [[], [{ step: 0, coenergy: 2, converged: true, places: [{ name: 'pin', at: [0, 0, .001] }] }]]);
    // a value that is no number and a row cut off by the end of a run are left out
    assert.deepEqual(result.forces, [{ step: 0, angle: 0, body: 'iron, long', force: [1, 2, 3], torque: [4, 5, 6] }, { step: 0, angle: 0, body: '_other', force: [-1, -2, -3], torque: [-4, -5, -6] }]);
    // the length is known beforehand, for the progress in the browser
    const answered = await get('/results/full/mesh?step=2'), whole = await answered.arrayBuffer(), read = readMesh(whole);
    assert.equal(answered.headers.get('Content-Length'), String(whole.byteLength));
    assert.equal((await get('/results/full/field?step=2&field=B')).headers.get('Content-Length'), String(4 * 3 * n));
    assert.deepEqual([read.header.cells, read.header.arrays, read.header.groups.map(g => [g.id, g.rgb ?? null, g.air])], [n, [{ name: 'B', components: 3 }], [[-1, null, true], [0, [1, 2, 3], false]]]);
    assert.deepEqual([...read.mesh.points], [...mesh.points]); assert.deepEqual([...read.mesh.connectivity], [...mesh.connectivity]); assert.deepEqual([...read.mesh.group], [...mesh.group].map(k => k - 1));
    assert.deepEqual([...new Float32Array(await (await get('/results/full/field?step=2&field=B')).arrayBuffer())], [...Float32Array.from(B)]);
    assert.throws(() => readMesh(new Uint8Array(0).buffer));
    assert.equal(result.ironLoss, null);

    // the iron loss of the run is a field of the steps that have the mesh of the first one
    const density = Float64Array.from({ length: n }, (_, k) => k), other = box(2, 2, 2, 2);
    await run('lossy', { 'fem_report.json': JSON.stringify(report), 'Fields/step_0000.vtu': field, 'Fields/step_0001.vtu': vtu(other, [['material', 'Int32', 1, new Int32Array(other.cells)]]),
        'IronLoss/density.vtu': vtu(mesh, [['loss_density', 'Float64', 1, density]]), 'IronLoss/iron_loss.json': JSON.stringify({ materials: [{ material: 'iron', total: 2 }], total: { total: 2 } }) });
    assert.equal((await (await get('/results/lossy')).json()).result.ironLoss.total.total, 2);
    const arrays = async step => readMesh(await (await get(`/results/lossy/mesh?step=${step}`)).arrayBuffer()).header.arrays.map(a => a.name);
    assert.deepEqual([await arrays(0), await arrays(1)], [['B', 'loss_density'], []]);
    assert.deepEqual([...new Float32Array(await (await get('/results/lossy/field?step=0&field=loss_density')).arrayBuffer())], [...density]);
    assert.deepEqual(await problem('/results/lossy/field?step=1&field=loss_density'), [404, 'NOT_FOUND']);
    assert.deepEqual(await problem('/results/full/field?step=0&field=loss_density'), [404, 'NOT_FOUND']);

    // while the solver runs there is no report: the names come from the configuration
    await run('running', { 'Fields/step_0000.vtu': field, '.inputs/config.yaml': 'materials:\n  iron: {rgb: [1, 2, 3], mu_r: 1000}\n' });
    assert.deepEqual(readMesh(await (await get('/results/running/mesh?step=0')).arrayBuffer()).header.groups.map(g => g.name), ['Air (no material)', 'iron']);

    const section = readMesh(await (await get('/results/section/mesh')).arrayBuffer());
    assert.deepEqual([section.mesh.corners, [...section.mesh.group], (await (await get('/results/section')).json()).result.sectionOnly], [3, [-1, 0], true]);
    const empty = (await (await get('/results/empty')).json()).result;
    assert.deepEqual([empty.hasMesh, empty.report.error], [false, 'no part in [workspace]/models/a.step'], 'no paths of the server');
    assert.deepEqual(await problem('/results/full/mesh?step=1'), [404, 'NOT_FOUND']);
    assert.deepEqual(await problem('/results/full/mesh?step=-1'), [400, 'INVALID_INPUT']);
    assert.deepEqual(await problem('/results/full/field?step=0&field=secret'), [400, 'INVALID_INPUT']);
    assert.deepEqual(await problem('/results/full/field?step=0&field=H'), [404, 'NOT_FOUND']);
    assert.deepEqual(await problem('/results/none'), [404, 'ENOENT']);
    assert.deepEqual(await problem('/results/..%2F..%2Fx'), [400, 'INVALID_INPUT']);
    // a file that ends early: an error, or an answer that breaks off
    await assert.rejects(async () => { const response = await get('/results/broken/mesh'); if (!response.ok) throw Error((await response.json()).error); readMesh(await response.arrayBuffer()); });

    const model = readMesh(await (await get('/models/a.step')).arrayBuffer());
    assert.deepEqual([[...model.mesh.group], model.header.groups.map(g => g.id)], [[1, 1], [-1, 1]]);
    // the temporary file goes after the answer
    for (let k = 0; k < 50 && await fs.stat(folder).catch(() => null); ++k) await new Promise(resolve => setTimeout(resolve, 20));
    await assert.rejects(fs.stat(folder), { code: 'ENOENT' });
    // a client that goes away ends the solver, and the temporary files go
    const leave = new AbortController(), started = new Promise(resolve => { waiting = resolve; });
    const left = assert.rejects(fetch(`http://127.0.0.1:${server.address().port}/api/view3d/models/a.step?userId=user_a`, { signal: leave.signal }), { name: 'AbortError' });
    await started; waiting = null; leave.abort(); await left;
    for (let k = 0; k < 50 && await fs.stat(folder).catch(() => null); ++k) await new Promise(resolve => setTimeout(resolve, 20));
    await assert.rejects(fs.stat(folder), { code: 'ENOENT' });
    // with a known solver the surface of a CAD model is made once, also for requests at the same time
    tools = ['solver 1']; previews = 0;
    const surfaces = async () => (await Promise.all([1, 2].map(() => get('/models/a.step')))).map(r => r.status);
    assert.deepEqual([await surfaces(), await surfaces(), previews], [[200, 200], [200, 200], 1]);
    assert.deepEqual([...readMesh(await (await get('/models/a.step')).arrayBuffer()).mesh.group], [1, 1]);
    const cache = new ModelCache(base);
    assert.equal((await cache.status()).models, 1);
    // another file, or another solver, is another surface; a failed one is not kept
    await fs.writeFile(await ws.resolve('models/a.step'), 'step 2'); await get('/models/a.step');
    tools = ['solver 2']; await get('/models/a.step');
    assert.deepEqual([previews, (await cache.status()).models], [3, 3]);
    await fs.writeFile(await ws.resolve('models/a.step'), 'step 3'); answer = { ok: false, error: 'no solids' };
    assert.deepEqual(await problem('/models/a.step'), [400, 'INVALID_MODEL']);
    // the working folder goes after the answer
    const folders = async count => { for (let k = 0; k < 50 && (await fs.readdir(cache.directory)).length !== count; ++k) await new Promise(resolve => setTimeout(resolve, 20)); assert.equal((await fs.readdir(cache.directory)).length, count); };
    await folders(3);
    answer = { ok: true, kind: 'cad', cells: 'triangles', parts: [{ part: 1, name: '1' }] };
    // one that is not whole is made again
    await get('/models/a.step'); const [newest] = await cache.entries(); await fs.rm(path.join(newest.folder, 'model.vtu')); previews = 0;
    assert.deepEqual([(await get('/models/a.step')).status, (await get('/models/a.step')).status, previews], [200, 200, 1]);
    // no room: nothing is kept
    await view3d.save(base, 'cacheMib', '0'); await cache.trim(); await get('/models/a.step');
    await folders(0); assert.equal(previews, 2);
    // the limit of the server
    await view3d.save(base, 'maxElements', 1000); assert.equal((await (await get('')).json()).maxElements, 1000);
    storage.configure(base, { view3d: { maxElements: 1000 } });
    const large = box(6, 25, 25, 1); await run('large', { 'fem_report.json': JSON.stringify(report), 'Fields/step_0000.vtu': vtu(large, [['material', 'Int32', 1, large.group]]) });
    const refused = await (await get('/results/large/mesh?step=0')).json();
    assert.equal(refused.code, 'LIMIT_EXCEEDED'); assert.match(refused.error, /1250 elements; this server shows up to 1000/);
    tools = null;
    // a mesh without named volumes is shown; a volume called air is not at first
    answer = { ok: true, kind: 'msh', cells: 'tetrahedra', parts: [{ part: 0, name: 'Air' }, { part: 1, name: 'core' }] };
    assert.deepEqual(readMesh(await (await get('/models/a.step')).arrayBuffer()).header.groups.map(g => [g.name, g.air]), [['Unnamed volumes', false], ['Air', true], ['core', false]]);
    answer = { ok: false, error: 'no solids' };
    assert.deepEqual(await problem('/models/a.step'), [400, 'INVALID_MODEL']);
    await assert.rejects(fs.stat(folder), { code: 'ENOENT' });
    assert.deepEqual(await problem('/models/a.exe'), [400, 'INVALID_INPUT']);
});

test('a preset of a material counts for what it is, and a folder that stays does not hide the error', async t => {
    const temp = await fs.mkdtemp(path.join(await fs.realpath(os.tmpdir()), 'omfdm-preset-')); t.after(() => fs.rm(temp, { recursive: true, force: true }));
    const ws = new Workspace(path.join(temp, 'workspace'), 'user_a');
    await fs.mkdir(ws.base); await ws.init();
    const put = async (id, content) => { const target = await ws.resolve(id, { create: true, internal: true }); await fs.mkdir(path.dirname(target), { recursive: true }); await fs.writeFile(target, content); };
    await put('results/run/Mesh/mesh.vtu', vtu(box(6, 1, 1, 1), [['material', 'Int32', 1, new Int32Array(2)]]));
    await put('results/run/fem_report.json', JSON.stringify({ engine: 'fem3d', status: 'mesh_only', materials: ['gap', 'core', 'coil'] }));
    await put('results/run/.inputs/config.yaml', 'material_presets:\n  space: {mu_r: 1, rgb: [7, 8, 9]}\n  steel: {mu_r: 1000}\nmaterials:\n  gap: {preset: space}\n  core: {preset: steel}\n  coil: {preset: space, jz: 5}\n');
    const { vtu: open, groups } = await resultMesh(ws, 'run'); await open.close();
    assert.deepEqual(groups.slice(1).map(({ name, air, rgb }) => [name, air, rgb]), [['gap', true, [7, 8, 9]], ['core', false, null], ['coil', false, [7, 8, 9]]]);
    await put('models/a.msh', 'x');
    const remove = fs.rm, said = t.mock.method(console, 'error', () => {});
    t.mock.method(fs, 'rm', async (target, options) => { if (/omfdm|work/i.test(String(target))) throw Object.assign(Error('busy'), { code: 'EBUSY' }); return remove(target, options); });
    await assert.rejects(modelMesh(ws, { tools: async () => null, async preview() { return { ok: false, error: 'no such solid' }; } }, 'models/a.msh'), { code: 'INVALID_MODEL', message: 'no such solid' });
    assert.equal(said.mock.callCount(), 1);
    t.mock.restoreAll();
});

test('materials that are nothing but air', () => {
    for (const [name, material, air] of [['air', { mu_r: 1, rgb: [1, 2, 3] }, true], ['gap', { rgb: [1, 2, 3] }, true], ['air', { mu_r: 1, jz: 0, calc_force: false }, true], ['air', undefined, true], ['iron', undefined, false], ['iron', { mu_r: 1000 }, false],
        ['steel', { preset: 'pure_iron' }, false], ['coil', { mu_r: 1, jz: 5 }, false], ['magnet', { mu_r: 1, magnetization: {} }, false]]) assert.equal(isAir(name, material), air, name);
});
