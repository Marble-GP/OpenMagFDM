'use strict';
// The configuration manuals for automation clients, a section at a time, and starter files for 3D analyses.
const fs = require('node:fs/promises');
const path = require('node:path');
const { fail } = require('./workspace');
const DOCUMENTS = { '2d': 'CONFIGURATION.md', '3d': 'CONFIGURATION_3D.md' };
const CHUNK = 24000;
// What users read: the Help page of the WebUI lists these, and the assistant answers from them.
const MANUALS = ['CONFIGURATION.md', 'CONFIGURATION_3D.md', 'OPERATIONS.md', 'CLI.md', 'MCP_INTEGRATION.md', 'EMF_FILTER.md', 'REST_API.md'];

// Releases and the repository have docs/ next to the WebUI's folder or executable.
async function manualFolder(base, name = DOCUMENTS['2d']) {
    for (const folder of [path.join(base, 'docs'), path.join(__dirname, '..', '..', 'docs')])
        try { await fs.access(path.join(folder, name)); return folder; }
        catch (e) { if (!['ENOENT', 'ENOTDIR'].includes(e.code)) throw e; }
    return fail('NOT_FOUND', 'The manuals (docs/) are not installed next to this server', 404);
}
const manual = async (base, name) => (await fs.readFile(path.join(await manualFolder(base, name), name), 'utf8')).replace(/\r\n/g, '\n');
// [{section, level, start, end}] of the headings; a section ends at the next heading of its level or above.
function headings(text) {
    const found = [];
    let at = 0, code = false;
    for (const line of text.split('\n')) {
        if (line.startsWith('```')) code = !code;
        const match = code ? null : /^(#{1,6}) (.+)$/.exec(line);
        if (match) found.push({ section: match[2].trim(), level: match[1].length, start: at });
        at += line.length + 1;
    }
    return found.map((heading, k) => ({ ...heading, end: found.slice(k + 1).find(next => next.level <= heading.level)?.start ?? text.length }));
}
async function configReference(base, { document, section, offset }) {
    const text = await manual(base, DOCUMENTS[document]), all = headings(text);
    const sections = all.map(({ section: name, level, start, end }) => ({ section: name, level, characters: end - start }));
    if (section === undefined) return { document, sections, content: null, nextOffset: null };
    const wanted = section.trim().toLowerCase(), named = test => all.find(heading => test(heading.section.toLowerCase()));
    const found = named(name => name === wanted) || named(name => name.startsWith(wanted)) || named(name => name.includes(wanted));
    if (!found) fail('NOT_FOUND', `No such section; there are: ${all.map(heading => heading.section).join(' | ')}`, 404);
    const content = text.slice(found.start + offset, Math.min(found.end, found.start + offset + CHUNK)), next = offset + content.length;
    return { document, section: found.section, content, nextOffset: content && found.start + next < found.end ? next : null };
}

async function readManual(base, name) {
    if (!MANUALS.includes(name)) fail('NOT_FOUND', 'There is no such manual', 404);
    return manual(base, name);
}
// [{document, title}]; one that a release does not have is left out.
async function listManuals(base) {
    const all = await Promise.all(MANUALS.map(async document => {
        try { return { document, title: headings(await manual(base, document))[0]?.section ?? document }; }
        catch (e) { if (e.code !== 'NOT_FOUND') throw e; return null; }
    }));
    return all.filter(Boolean);
}

// ---- starter files ----
const MODEL = 'models/example_machine.json';
// A two-pole surface-magnet machine with six slots [mm], arcs as DXF bulges.
function exampleSection() {
    const point = (r, degrees, bulge) => [r * Math.cos(degrees * Math.PI / 180), r * Math.sin(degrees * Math.PI / 180)].map(x => Number(x.toFixed(9))).concat(bulge ?? []);
    const segment = (r0, r1, centre, half) => { const bulge = Number(Math.tan(half * Math.PI / 360).toFixed(12)); return [[point(r0, centre - half), point(r1, centre - half, bulge), point(r1, centre + half), point(r0, centre + half, -bulge)]]; };
    const circle = radius => ({ center: [0, 0], radius });
    const parts = [
        { role: 'stator', circles: [circle(20), circle(10.5)] },
        ...['A+', 'C-', 'B+', 'A-', 'C+', 'B-'].map((winding, k) => ({ role: 'coil', winding, loops: segment(10.5, 14, 30 + 60 * k, 10) })),
        { role: 'rotor', circles: [circle(8)] },
        ...[0, 180].map(centre => ({ role: 'magnet', loops: segment(8, 10, centre, 60) }))
    ];
    return `{"units": "mm", "domain": {"box": [-30, -30, 30, 30]},\n "parts": [\n  ${parts.map(part => JSON.stringify(part)).join(',\n  ')}\n ]}\n`;
}
const PHASES = ['A', 'B', 'C'], SHIFT = ['', ' - 2*pi/3', ' + 2*pi/3'], COLOURS = [[[200, 40, 40], [110, 20, 20]], [[40, 160, 40], [20, 90, 20]], [[40, 80, 200], [20, 40, 110]]];
const coils = PHASES.flatMap((phase, k) => ['pos', 'neg'].map((side, s) =>
    `  coil_${phase}_${side}: {rgb: [${COLOURS[k][s].join(', ')}], jz: "${s ? '-' : ''}$Je*cos($te0 + $rotor_angle${SHIFT[k]})"}\n`)).join('');
const linkage = `flux_linkage:\n${PHASES.map(phase => `  - {name: Phi_${phase}, material_a: coil_${phase}_pos, material_b: coil_${phase}_neg}\n`).join('')}`;
const common = `# Currents: $rotor_angle is the step's rotor angle [rad]; with p pole pairs use p*$rotor_angle.
variables: {Je: 5.0e6, te0: 0.4}   # current density amplitude [A/m^2], current angle [rad]
`;
const materials = `materials:
  air: {rgb: [255, 255, 255], mu_r: 1}
  iron: {rgb: [128, 128, 128], mu_r: 1000}   # or preset / B-H for saturation
  magnet: {rgb: [200, 0, 200], mu_r: 1.05, magnetization: {Br: 1.0, pattern: parallel, angle: 0}, calc_force: true}
${coils}${linkage}`;
function machineTemplate() {
    return {
        content: `# Starter 3D machine (two poles, six slots) from the polygon section ${MODEL}: store the returned model
# there with model_write, or draw another section in its format. All keys: config_reference with document 3d.
# Then analysis_check, analysis_start with meshOnly true, a look at the material picture, and the full run.
dimension: 3
${common}section:
  polygons: ${MODEL}
  parts:                                   # the parts' own keys -> materials
    - {match: {role: stator}, material: iron}
    - {match: {role: rotor}, material: iron}
    - {match: {role: magnet}, material: magnet}
${PHASES.flatMap(phase => [`    - {match: {winding: ${phase}+}, material: coil_${phase}_pos}\n`, `    - {match: {winding: ${phase}-}, material: coil_${phase}_neg}\n`]).join('')}gap_band: {r_inner: 0.0100, r_outer: 0.0105, layers: 4, sectors: 360}   # inside the air gap [m]; the rotor turns by 360 / sectors deg
section_mesh: {max_size: 0.002}
stack: {z0: 0, z1: 0.010, layers: 2}      # axial length [m]; add air layers and coil_ends for end effects
${materials}transient: {enabled: true, total_steps: 3, slides: [{kind: band, angle_deg: 5}]}   # rotor turn per step
# Iron loss: turn the rotor by exactly one period, add iron_loss: {period: SECONDS} here and to the iron
# iron_loss: {c1: ..., c2: ..., k: ...}, the coefficients of c1 f B^k + c2 (f B)^2 (config_reference, section Iron loss).
export: {fields: [B], field_every: 1}
`,
        model: { id: MODEL, content: exampleSection() }
    };
}
function cadTemplate() {
    return {
        content: `# Starter for a whole 3D model (tetrahedra by Gmsh): skewed rotors, end windings, shapes that change along z.
# 1. Upload the STEP file (transfer_begin kind model, transfer_append, model_import). 2. model_inspect lists its solids by
# number with their extents: fill in parts, rotor and the sliding surface (inside the air gap, through no solid): radius for a
# radial gap, z for an axial gap, profile: [[r, z], ...] for any other. Magnets of an axial gap: pattern axial_array.
# 3. analysis_check, then analysis_start with meshOnly true. A finished Gmsh mesh takes msh: models/NAME.msh instead of cad and
# parts (see config_reference, document 3d, section Whole 3D models).
# Without a rotor (an actuator, a solenoid, parts that stand still) leave out rotor and sliding_surface; parts that move
# along a line then take transient.slides with kind linear (section Models without a rotor).
# A machine that repeats round the axis is solved faster as one sector: mesh_3d.sector (section Sectors of whole models).
dimension: 3
${common}mesh_3d:
  cad: models/motor.step
  parts:                                   # name -> the CAD file's solids; each name is a material below
    iron: [1, 2]
    magnet: [3, 4]
    coil_A_pos: [5]
    coil_A_neg: [6]
    coil_B_pos: [7]
    coil_B_neg: [8]
    coil_C_pos: [9]
    coil_C_neg: [10]
  rotor: [magnet]                          # the parts that turn (give the rotor core its own part and material name)
  sliding_surface: {radius: 0.01025, sectors: 360}   # [m]; its step (360 / sectors deg) no wider than the air gap
${materials}transient: {enabled: true, total_steps: 1, slides: [{kind: band, angle_deg: 5}]}   # rotor turn per step
export: {fields: [B], field_every: 1}
`
    };
}
// The manuals for the Help page: the list, and one as Markdown.
function installManualRoutes(app, base) {
    const refused = (res, e) => res.status(e.statusCode || 500).json({ success: false, code: e.code || 'OPERATION_FAILED', error: e.statusCode ? e.message : 'The manuals could not be read' });
    app.get('/api/manuals', async (req, res) => {
        try { res.json({ success: true, manuals: await listManuals(base) }); } catch (e) { refused(res, e); }
    });
    app.get('/api/manuals/:document', async (req, res) => {
        try { res.type('text/markdown').send(await readManual(base, req.params.document)); } catch (e) { refused(res, e); }
    });
}
module.exports = { MANUALS, manualFolder, configReference, headings, readManual, installManualRoutes, machineTemplate, cadTemplate };
