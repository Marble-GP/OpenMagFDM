'use strict';
// What the result folder of a 3D analysis says: the torque and forces over its steps, its warnings, pictures and values of its fields.
const fs = require('node:fs/promises');
const yaml = require('js-yaml');
const { fail } = require('./workspace');
const { sliceField, sampleFields } = require('./fields3d');
const { DENSITY } = require('./iron-loss');
const isFem3dReport = report => report?.engine === 'fem3d';
const missing = e => { if (e.code !== 'ENOENT') throw e; return null; };

const TABLE_LIMIT = 16 * 1024 * 1024;
// The lines of a CSV file, the header first, or null.
async function lines(ws, file) {
    try {
        const filename = await ws.resolve(file);
        if ((await fs.stat(filename)).size > TABLE_LIMIT) return null;
        return (await fs.readFile(filename, 'utf8')).split('\n').map(line => line.trim()).filter(Boolean);
    } catch (e) { return missing(e); }
}
// {file, columns, rows}: the steps of Torque/torque.csv, or null.
async function torqueTable(ws, id) {
    const file = `${id}/Torque/torque.csv`, [header = '', ...steps] = await lines(ws, file) || [];
    const columns = header.split(','), torque = columns.indexOf('torque_Nm');
    const rows = steps.map(line => line.split(',').map(Number)).filter(row => row.length === columns.length && Number.isFinite(row[torque]));
    return rows.length ? { file, columns, rows } : null;
}
// {file, rows}: the steps of Steps/steps.csv, which a model without a rotor has in place of the torque, or null. A row's
// places: where the parts of every slide are [m], from the columns NAME_x_m, NAME_y_m and NAME_z_m.
async function stepTable(ws, id) {
    const file = `${id}/Steps/steps.csv`, [header = '', ...steps] = await lines(ws, file) || [];
    const columns = header.split(','), at = name => columns.indexOf(name);
    if (['step', 'coenergy_J', 'converged'].some(name => at(name) < 0)) return null;
    // the name of a slide may hold a comma: its columns are the last ones, three each
    const fixed = at('step_splits') + 1, names = [...header.split(',').slice(fixed).join(',').matchAll(/(.+?)_x_m,\1_y_m,\1_z_m(?:,|$)/g)].map(match => match[1]);
    const rows = steps.map(line => line.split(',').map(Number)).filter(row => row.length === fixed + 3 * names.length && row.every(Number.isFinite)).map(row => ({
        step: row[at('step')], coenergy: row[at('coenergy_J')], converged: row[at('converged')] !== 0,
        places: names.map((name, k) => ({ name, at: row.slice(fixed + 3 * k, fixed + 3 * k + 3) }))
    }));
    return rows.length ? { file, rows } : null;
}
// The steps of a model without a rotor, or null.
async function stepSummary(ws, id) {
    const table = await stepTable(ws, id);
    if (!table) return null;
    const { file, rows } = table, first = rows[0], last = rows.at(-1);
    return {
        file, steps: rows.length, first_coenergy_J: first.coenergy, last_coenergy_J: last.coenergy,
        slides: last.places.map(({ name, at }, k) => ({ name, first_m: first.places[k].at, last_m: at })),
        not_converged_steps: rows.filter(row => !row.converged).map(row => row.step).slice(0, 100)
    };
}
// {file, rows}: the force [N] and the torque about the origin [N m] of every body of Forces/forces.csv at every step, or null.
async function forceTable(ws, id) {
    const file = `${id}/Forces/forces.csv`, [header, ...table] = await lines(ws, file) || [];
    if (header !== 'step,rotor_angle_deg,body,force_x_N,force_y_N,force_z_N,torque_x_Nm,torque_y_Nm,torque_z_Nm') return null;
    // the name of a material may hold a comma
    const rows = table.map(line => /^([^,]+),([^,]+),(.+)((?:,[^,]+){6})$/.exec(line)).filter(Boolean).map(([, step, angle, body, values]) => {
        const v = values.slice(1).split(',').map(Number);
        return { step: Number(step), angle: Number(angle), body, force: v.slice(0, 3), torque: v.slice(3) };
    }).filter(row => [row.step, row.angle, ...row.force, ...row.torque].every(Number.isFinite));
    return rows.length ? { file, rows } : null;
}
// Mean and peak-to-peak of the rows of every body, or null.
async function forceSummary(ws, id) {
    const table = await forceTable(ws, id);
    if (!table) return null;
    const bodies = new Map();
    for (const row of table.rows) if (!bodies.get(row.body)?.push(row)) bodies.set(row.body, [row]);
    const each = (rows, key, of) => [0, 1, 2].map(k => of(rows.map(row => row[key][k])));
    const mean = v => v.reduce((a, b) => a + b, 0) / v.length, swing = v => v.reduce((a, b) => Math.max(a, b)) - v.reduce((a, b) => Math.min(a, b));
    return { file: table.file, bodies: [...bodies].map(([body, rows]) => ({ body, steps: rows.length,
        mean_force_N: each(rows, 'force', mean), peak_to_peak_force_N: each(rows, 'force', swing),
        mean_torque_Nm: each(rows, 'torque', mean), peak_to_peak_torque_Nm: each(rows, 'torque', swing) })) };
}
// The torque over the steps, or null.
async function torqueSummary(ws, id) {
    const table = await torqueTable(ws, id);
    if (!table) return null;
    const { file, columns, rows } = table, value = (row, name) => row[columns.indexOf(name)] ?? null;
    let sum = 0, low = Infinity, high = -Infinity;
    for (const row of rows) { const torque = value(row, 'torque_Nm'); sum += torque; low = Math.min(low, torque); high = Math.max(high, torque); }
    return {
        file, steps: rows.length, mean_Nm: sum / rows.length, min_Nm: low, max_Nm: high, peak_to_peak_Nm: high - low,
        first_angle_deg: value(rows[0], 'rotor_angle_deg'), last_angle_deg: value(rows.at(-1), 'rotor_angle_deg'),
        not_converged_steps: rows.filter(row => value(row, 'converged') === 0).map(row => value(row, 'step')).slice(0, 100)
    };
}
function fem3dWarnings(report) {
    const out = [];
    if (report.status === 'mesh_only') out.push('3D mesh-only run: no fields were solved. Check the mesh and the warnings, then start the analysis without meshOnly.');
    else if (report.status === 'not_converged') out.push('3D: some steps did not converge; their results are diagnostic.');
    else if (report.status !== 'ok') out.push(`3D run status ${report.status || 'unknown'}${report.error ? `: ${report.error}` : ''}`);
    for (const warning of Array.isArray(report.warnings) ? report.warnings : []) out.push(`3D: ${warning}`);
    return out;
}

// ---- fields ----
async function exists(ws, id) {
    try { await fs.access(await ws.resolve(id)); return true; } catch (e) { missing(e); return false; }
}
// {number: file name} of the steps with fields
async function fieldSteps(ws, id) {
    let names;
    try { names = await fs.readdir(await ws.resolve(`${id}/Fields`)); } catch (e) { missing(e); return new Map(); }
    return new Map(names.map(name => [/^step_(\d+)\.vtu$/.exec(name)?.[1], name]).filter(([step]) => step).map(([step, name]) => [Number(step), name]).sort((a, b) => a[0] - b[0]));
}
async function json(ws, id) {
    try { return JSON.parse(await fs.readFile(await ws.resolve(id), 'utf8')); }
    catch (e) { if (e instanceof SyntaxError) return null; return missing(e); }
}
// The materials' names by the numbers of the field files, their entries of the YAML and the colours it gives them.
async function materialsOf(ws, id) {
    const report = await json(ws, `${id}/fem_report.json`), colours = {};
    let definitions = {};
    try {
        const config = yaml.load(await fs.readFile(await ws.resolve(`${id}/.inputs/config.yaml`), 'utf8'));
        definitions = { ...config?.materials };
        // a preset's keys under those of the material, as the solver reads them
        for (const [name, material] of Object.entries(definitions)) {
            const preset = config.material_presets?.[material?.preset];
            if (preset && typeof preset === 'object') { definitions[name] = { ...preset, ...material }; delete definitions[name].preset; }
        }
        for (const [name, material] of Object.entries(definitions))
            if (Array.isArray(material?.rgb) && material.rgb.length === 3 && material.rgb.every(c => Number.isInteger(c) && c >= 0 && c <= 255)) colours[name] = material.rgb;
    } catch (e) { if (!(e instanceof yaml.YAMLException)) missing(e); }
    return { materials: Array.isArray(report?.materials) ? report.materials : null, colours, definitions };
}
function folder(id) {
    if (!/^results\/[^/]+$/.test(id)) fail('INVALID_INPUT', 'Expected a result directory ID');
    return id;
}
// The field file of a step (the last one when step is omitted): {step, id}, or null without field files.
async function stepFile(ws, id, step) {
    const steps = await fieldSteps(ws, id);
    if (step === undefined && !steps.size) return null;
    const wanted = step ?? [...steps.keys()].at(-1);
    if (!steps.has(wanted)) fail('NOT_FOUND', `No fields of step ${wanted}: ${steps.size ? `there are ${steps.size} steps with fields, ${[...steps.keys()][0]} to ${[...steps.keys()].at(-1)}` : 'this result has no field files'} (steps count from 0; export.field_every of the YAML)`, 404);
    return { step: wanted, id: `${id}/Fields/${steps.get(wanted)}` };
}
// The mesh of a run without field files: {id, names of its materials, regions: (value of `region`) => material number,
// for a mesh of the section alone}, or null.
async function meshFile(ws, id) {
    const { materials } = await materialsOf(ws, id);
    if (await exists(ws, `${id}/Mesh/mesh.vtu`)) return { id: `${id}/Mesh/mesh.vtu`, names: materials, regions: null };
    const faces = (await json(ws, `${id}/Mesh/mesh_check.json`))?.faces;
    if (!Array.isArray(faces) || !await exists(ws, `${id}/Mesh/section.vtu`)) return null;
    const names = materials || [...new Set(faces.map(face => face.material).filter(Boolean))];
    const numbers = new Map(faces.map(face => [face.face, face.material ? names.indexOf(face.material) : -1]));
    return { id: `${id}/Mesh/section.vtu`, names, regions: region => numbers.get(region) ?? -1 };
}
// The iron loss of the run on the mesh of the first step: {step: null, id}
async function lossFile(ws, id) {
    if (!await exists(ws, `${id}/${DENSITY}`)) fail('NOT_FOUND', 'This result has no iron loss (iron_loss in the YAML, with the coefficients of the materials and a transient analysis over one period)', 404);
    return { step: null, id: `${id}/${DENSITY}` };
}
async function fieldSlice(ws, input) {
    const id = folder(input.id);
    if (input.bounds && !(input.bounds[1] > input.bounds[0] && input.bounds[3] > input.bounds[2])) fail('INVALID_INPUT', 'bounds: [low, high, low, high] of the picture\'s two axes [m]');
    if (input.range && !(input.range[1] > input.range[0])) fail('INVALID_INPUT', 'range: [low, high]');
    const { materials, colours } = await materialsOf(ws, id);
    const loss = input.field === 'loss_density';
    let file = loss ? await lossFile(ws, id) : await stepFile(ws, id, input.step), regions = null, names = materials;
    if (!file) {
        // a mesh-only run (or one without field files): the parts of the mesh
        if (input.field !== 'material') fail('NOT_FOUND', 'This result has no field files: a mesh-only or unfinished run, or export.fields is false. Only the field material can be drawn, from its mesh.', 404);
        const mesh = await meshFile(ws, id);
        if (!mesh) fail('NOT_FOUND', 'This result has no mesh', 404);
        file = { step: null, id: mesh.id };
        ({ names, regions } = mesh);
    }
    const { png, info } = await sliceField(await ws.resolve(file.id), {
        field: input.field, component: input.component, axis: input.axis, position: input.position ?? null, bounds: input.bounds ?? null, width: input.width,
        range: input.range ?? null, materials: names, colours, regions, title: loss ? 'one period, ' : file.step === null ? '' : `step ${file.step}, `
    });
    return { png, info: { id, file: file.id, step: file.step, ...info } };
}
async function fieldSample(ws, input) {
    const id = folder(input.id);
    if (Boolean(input.points) === Boolean(input.circle)) fail('INVALID_INPUT', 'Give either points or circle');
    const { materials } = await materialsOf(ws, id), loss = input.fields.includes('loss_density');
    if (loss && input.fields.length > 1) fail('INVALID_INPUT', 'loss_density belongs to the whole run, not to a step: ask for it alone');
    const file = loss ? await lossFile(ws, id) : await stepFile(ws, id, input.step);
    if (!file) fail('NOT_FOUND', 'This result has no field files: a mesh-only or unfinished run, or export.fields is false.', 404);
    let points = input.points, angles = null;
    if (input.circle) {
        const { radius, z, count, start_deg: start, span_deg: span } = input.circle;
        angles = Array.from({ length: count }, (_, k) => start + k * span / count);
        points = angles.map(angle => [radius * Math.cos(angle * Math.PI / 180), radius * Math.sin(angle * Math.PI / 180), z]);
    }
    const sample = await sampleFields(await ws.resolve(file.id), { fields: input.fields, points, materials });
    if (angles) { sample.columns.unshift('theta_deg'); sample.rows.forEach((row, k) => row.unshift(Number(angles[k].toPrecision(8)))); }
    return { id, file: file.id, step: file.step, ...sample };
}
module.exports = { isFem3dReport, torqueTable, torqueSummary, stepTable, stepSummary, forceTable, forceSummary, fem3dWarnings, fieldSteps, materialsOf, stepFile, meshFile, folder, json, fieldSlice, fieldSample };
