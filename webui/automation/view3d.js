'use strict';
// Meshes and fields for the browser's 3D view, from the 3D solver's .vtu files. A mesh goes out as
//   uint32 length of the header, the header (JSON, padded with spaces to 4 bytes), then
//   float32 points (x, y, z) [m], uint32 connectivity, int32 group of each cell;
// a field as float32 values, cell by cell; everything little-endian.
const fs = require('node:fs/promises');
const os = require('node:os');
const path = require('node:path');
const { fail } = require('./workspace');
const { MODEL_ID } = require('./models');
const { Vtu } = require('./vtu');
const { materialsOf, stepFile, fieldSteps, meshFile, torqueTable, folder, json } = require('./results3d');
const MAX_CELLS = 8 * 1024 * 1024, PIECE = 262144;
// what a browser can show of the arrays per cell
const FIELDS = new Set(['B', 'H', 'A', 'J', 'M', 'mu_r', 'energy_density', 'B_magnitude']);

const bytes = array => Buffer.from(array.buffer, array.byteOffset, array.byteLength);
async function* pieces(vtu, name, count, width, convert) {
    for (let first = 0; first < count; first += PIECE) yield bytes(convert(await vtu.items(name, first, Math.min(PIECE, count - first), width)));
}
async function open(filename) {
    const vtu = await Vtu.open(filename);
    if (vtu.cells <= MAX_CELLS) return vtu;
    await vtu.close();
    return fail('LIMIT_EXCEEDED', `The mesh has ${vtu.cells} elements; this view shows up to ${MAX_CELLS}. Open the .vtu file in ParaView.`);
}
// {length in bytes, stream}. groupOf: (value of the array) => group number; without an array every cell is of group -1
function meshStream(vtu, { array, groups, groupOf = value => value }) {
    const arrays = [...vtu.arrays].filter(([name]) => FIELDS.has(name)).map(([name, { components }]) => ({ name, components }));
    let header = JSON.stringify({ points: vtu.points, cells: vtu.cells, corners: vtu.corners, arrays, groups });
    header += ' '.repeat((4 - Buffer.byteLength(header) % 4) % 4);
    const start = Buffer.alloc(4);
    start.writeUInt32LE(Buffer.byteLength(header));
    const head = Buffer.concat([start, Buffer.from(header)]);
    return { length: head.length + 4 * (3 * vtu.points + (vtu.corners + 1) * vtu.cells), stream: meshBytes(vtu, head, array, groupOf) };
}
async function* meshBytes(vtu, head, array, groupOf) {
    yield head;
    yield* pieces(vtu, 'Points', vtu.points, 3, values => Float32Array.from(values));
    yield* pieces(vtu, 'connectivity', vtu.cells, vtu.corners, values => values);
    if (vtu.arrays.has(array)) yield* pieces(vtu, array, vtu.cells, 1, values => Int32Array.from(values, groupOf));
    else for (let left = vtu.cells; left > 0; left -= PIECE) yield bytes(new Int32Array(Math.min(PIECE, left)).fill(-1));
}

// ---- results ----
// What can be shown, newest first: the 3D results, with the configuration they came from, and the model files.
async function sources(ws) {
    const all = async category => { const items = []; for (let offset = 0; offset !== null;) { const page = await ws.list({ category, offset, limit: 1000 }); items.push(...page.items); offset = page.nextOffset; } return items.sort((a, b) => b.modified.localeCompare(a.modified)); };
    const results = [];
    for (const { id, name, kind, modified } of await all('results')) {
        if (kind !== 'directory') continue;
        const report = await json(ws, `${id}/fem_report.json`), steps = await fieldSteps(ws, id);
        if (report ? report.engine !== 'fem3d' : !steps.size && !await json(ws, `${id}/Mesh/mesh_check.json`)) continue;
        const configuration = (await json(ws, `${id}/run-inputs.json`))?.files?.map(file => String(file?.id)).find(file => file.startsWith('configs/'));
        results.push({ name, modified, steps: steps.size, status: report?.status ?? null, config: configuration ? configuration.slice(8) : null });
    }
    return { results, models: (await all('models')).filter(({ id }) => MODEL_ID.test(id)).map(({ name, modified }) => ({ name, modified })) };
}
// Nothing magnetic, no current: hidden at first.
function isAir(name, material) {
    if (!material || typeof material !== 'object') return /^air$/i.test(name);
    const plain = Object.entries(material).filter(([key, value]) => !['rgb', 'mu_r', 'calc_force', 'description', 'comment'].includes(key) && !(key === 'jz' && value !== '' && Number(value) === 0));
    return !plain.length && Number(material.mu_r ?? 1) === 1;
}
async function materialGroups(ws, id, names) {
    const { colours, definitions } = await materialsOf(ws, id);
    return [{ id: -1, name: 'Air (no material)', air: true },
        // no report before the run ends: the solver numbers the materials in the order of the YAML
        ...(names || Object.keys(definitions)).map((name, k) => ({ id: k, name, rgb: colours[name] || null, air: isAir(name, definitions[name]) }))];
}
async function resultInfo(ws, name) {
    const id = folder(`results/${name}`), report = await json(ws, `${id}/fem_report.json`);
    const steps = [...(await fieldSteps(ws, id)).keys()], torque = await torqueTable(ws, id);
    const mesh = steps.length ? null : await meshFile(ws, id);
    if (!report && !steps.length && !mesh) { await fs.access(await ws.resolve(id)); fail('NOT_FOUND', 'This is not the result of a 3D analysis, or it has no mesh yet', 404); }
    const at = name => torque ? torque.columns.indexOf(name) : -1;
    return {
        name, steps, sectionOnly: Boolean(mesh?.regions), hasMesh: Boolean(steps.length || mesh),
        report: report && { status: report.status, error: report.error, warnings: report.warnings || [], mesh: report.mesh || null, estimate: report.estimate || null, seconds: report.seconds, peakMemoryGb: report.peak_memory_gb },
        torque: torque && at('torque_Nm') >= 0 ? torque.rows.map(row => ({ step: row[at('step')], angle: row[at('rotor_angle_deg')] ?? null, torque: row[at('torque_Nm')], converged: row[at('converged')] !== 0 })) : []
    };
}
// step: a step with fields; undefined: the mesh of a run without fields
async function resultMesh(ws, name, step) {
    const id = folder(`results/${name}`);
    if (step !== undefined) {
        const vtu = await open(await ws.resolve((await stepFile(ws, id, step)).id));
        return { vtu, groups: await materialGroups(ws, id, (await materialsOf(ws, id)).materials), array: 'material' };
    }
    const mesh = await meshFile(ws, id);
    if (!mesh) fail('NOT_FOUND', 'This result has no mesh', 404);
    const vtu = await open(await ws.resolve(mesh.id));
    return { vtu, groups: await materialGroups(ws, id, mesh.names), array: mesh.regions ? 'region' : 'material', groupOf: mesh.regions || undefined };
}
async function resultField(ws, name, step, field) {
    const id = folder(`results/${name}`);
    if (!FIELDS.has(field)) fail('INVALID_INPUT', `field: one of ${[...FIELDS].join(', ')}`);
    const vtu = await open(await ws.resolve((await stepFile(ws, id, step)).id));
    if (vtu.arrays.has(field)) {
        const { components } = vtu.arrays.get(field);
        return { vtu, length: 4 * components * vtu.cells, stream: pieces(vtu, field, vtu.cells, components, values => Float32Array.from(values)) };
    }
    await vtu.close();
    return fail('NOT_FOUND', `The field files of this result hold no ${field}`, 404);
}

// ---- model files ----
// The solver's picture of a model in a temporary file; done() removes it. cancelled: an AbortSignal
async function modelMesh(ws, solver3d, id, cancelled) {
    const directory = await fs.mkdtemp(path.join(await fs.realpath(os.tmpdir()), 'omfdm-view-'));
    const done = () => fs.rm(directory, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 }); // Gmsh may still be ending
    try {
        const { ok, error, kind, parts } = await solver3d.preview(ws, id, path.join(directory, 'model.vtu'), cancelled);
        if (!ok) fail('INVALID_MODEL', error || 'The model could not be read');
        const groups = parts.map(part => ({ id: part.part, name: String(part.name), rgb: null, air: kind === 'msh' && isAir(String(part.name)) }));
        // of a .msh the elements of no named volume, which may be all of them
        groups.unshift(kind === 'msh' ? { id: -1, name: 'Unnamed volumes', rgb: [150, 162, 170], air: false } : { id: -1, name: 'Air between the parts', air: true });
        return { vtu: await open(path.join(directory, 'model.vtu')), groups, array: 'part', kind, done };
    } catch (e) { await done(); throw e; }
}
module.exports = { MAX_CELLS, isAir, meshStream, sources, resultInfo, resultMesh, resultField, modelMesh };
