'use strict';
// FEM support in the WebUI: editor checks, execution review, the FEM Mesh plot
// summary and the result routes that expose FEM mesh artifacts.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const yaml = require('js-yaml');
const schema = require('../public/yaml-schema.json');
const api = require('../public/yaml-intellisense');
const core = require('../public/workspace-core');
const app = fs.readFileSync(require.resolve('../public/app.js'), 'utf8');
const server = fs.readFileSync(require.resolve('../server.js'), 'utf8');
const html = fs.readFileSync(require.resolve('../public/index.html'), 'utf8');
const check = text => api.analyze(text, schema, yaml);
const fem = 'solver:\n  engine: fem\n';

test('mesh_only is a known boolean under solver.fem', () => {
    assert.deepEqual(check(fem + '  fem:\n    mesh_only: true\n'), []);
    assert.equal(check(fem + '  fem:\n    mesh_only: 3\n')[0].type, 'error');
    assert.equal(check('mesh_only: true\n')[0].type, 'warning');
});

test('FEM refusals of the solver are reported in the editor', () => {
    const errors = text => check(text).filter(d => d.type === 'error').map(d => d.text);
    assert.deepEqual(errors(fem + 'coordinate_system: polar\n'), []);
    assert.ok(errors(fem + 'coordinate_system: spherical\n').some(t => /cartesian and polar/.test(t)));
    const anti = 'coordinate_system: polar\npolar_domain: {theta_range: 2*pi}\npolar_boundary_conditions:\n' +
        '  theta_min: {type: periodic, value: -1}\n  theta_max: {type: periodic, value: -1}\n';
    assert.match(errors(fem + anti)[0], /anti-periodic theta over the full turn/);
    assert.deepEqual(errors(fem + anti.replace('2*pi', 'pi/2')), []);
    const dd = check(fem + 'domain_decomposition:\n  enabled: true\n');
    assert.equal(dd.length, 1);
    assert.equal(dd[0].type, 'warning');
    assert.match(dd[0].text, /FDM solution mode/);
    assert.match(errors(fem + '  fem:\n    mesh:\n      min_angle_deg: 33\n')[0], /0 to 30 degrees/);
    assert.deepEqual(errors(fem + '  fem:\n    mesh:\n      min_angle_deg: 30\n'), []);
    // Transient runs (parallel chunks included) and formula mu_r/jz are
    // evaluated through the FDM model.
    assert.deepEqual(check(fem + 'transient:\n  enabled: true\n  total_steps: 4\n  parallel_chunks: 2\n'), []);
    assert.deepEqual(check(fem + 'materials:\n  coil:\n    rgb: [255, 0, 0]\n    jz: "$I/area"\n    mu_r: "1e3"\n'), []);
    // The same settings are valid for the FDM engine.
    assert.deepEqual(errors('coordinate_system: polar\ntransient:\n  enabled: true\nmaterials:\n  c: {rgb: [1,2,3], jz: "$I"}\n'), []);
});

test('execution review shows the engine and the FEM mesh settings', () => {
    const fdm = core.inspect('materials: {air: {mu_r: 1}}', schema, yaml).summary;
    assert.equal(fdm.engine, 'fdm (default)');
    assert.equal(fdm.femMesh, null);
    const s = core.inspect(fem + '  fem:\n    mesh_only: true\n    mesh: {min_spacing: 0.001}\n', schema, yaml).summary;
    assert.equal(s.engine, 'fem');
    assert.deepEqual(s.femMesh, {meshOnly: true, minSpacing: '0.001', maxSpacing: '10·dx (default)',
        minAngle: '25 (default)',
        growth: 'none (default)', materialSizes: '', refinement: false});
    assert.equal(core.inspect(fem + '  fem: 3\n', schema, yaml).summary.femMesh.meshOnly, false);
});

test('FEM mesh summary reports status, quality and issues once', () => {
    const context = vm.createContext({});
    vm.runInContext(app.slice(app.indexOf('function femMeshSummary'), app.indexOf('async function renderFemMesh')), context);
    const ok = context.femMeshSummary({nodes: 10, triangles: 12, issues: [],
        quality: {passed: true, min_angle_deg: 27.04, min_angle_gate_deg: 25}, checks: {flagged_triangles: 0}},
        {status: 'mesh_only', solver: undefined});
    assert.equal(ok.passed, true);
    assert.equal(ok.text, 'mesh only · 10 nodes / 12 triangles · min angle 27.0° (gate 25°)');
    assert.deepEqual(ok.issues, []);
    const bad = context.femMeshSummary({nodes: 200, triangles: 300, issues: ['mesh quality gate failed: min angle 12 < 30'],
        quality: {passed: false, min_angle_deg: 12, min_angle_gate_deg: 30}, checks: {flagged_triangles: 4}},
        {status: 'mesh_failed', error: 'FEM_MESH_FAILED: min angle 12 < 30'});
    assert.equal(bad.passed, false);
    assert.match(bad.text, /mesh failed .* 4 flagged/);
    assert.equal(bad.issues.length, 1);
    const rejected = context.femMeshSummary({nodes: 1, triangles: 1, issues: [], quality: {passed: true}},
        {status: 'rejected', error: 'FEM_UNSUPPORTED: no return path'});
    assert.deepEqual(Array.from(rejected.issues), ['FEM_UNSUPPORTED: no return path']);
    const nonconverged = context.femMeshSummary({issues: [], quality: {passed: true}},
        {status: 'nonconverged', solver: {converged: false}});
    assert.deepEqual(Array.from(nonconverged.issues), ['nonlinear solve did not converge']);
    // A transient run remeshes every step: the plot names the step of its mesh.
    const transient = context.femMeshSummary({nodes: 5, triangles: 6, step: 1, remeshed_each_step: true, issues: [],
        quality: {passed: true, min_angle_deg: 26, min_angle_gate_deg: 25}}, {status: 'completed'});
    assert.match(transient.text, /^solved · step 1 mesh \(remeshed each step\): 5 nodes \/ 6 triangles/);
    // Size control: the grading and each sized material's edge against its target.
    const sized = context.femMeshSummary({nodes: 5, triangles: 6, issues: [], quality: {passed: true, min_angle_deg: 26, min_angle_gate_deg: 25},
        size_control: {max_growth_ratio: 1.3}, checks: {materials: [{name: 'air', mean_edge_m: 0.003},
            {name: 'rotor', mean_edge_m: 0.00048, fem_max_spacing_m: 0.0005}]}}, {status: 'mesh_only'});
    assert.match(sized.text, / · growth ≤ 1\.3 · rotor edge 0\.480 mm \(target 0\.500 mm\)$/);
    const forces = context.femMeshSummary({issues: [], quality: {passed: true}},
        {status: 'completed', solver: {converged: true, force_not_converged_steps: 2}});
    assert.deepEqual(Array.from(forces.issues), ['forces not converged to force_tolerance in 2 step(s); refine the mesh']);
});

test('force rows: _GROUP rows are drawn dashed and stay out of the totals', () => {
    const context = vm.createContext({});
    vm.runInContext(app.slice(app.indexOf('function parseForcesCsv'), app.indexOf('async function loadForceData')), context);
    const csv = 'Material,RGB_R,RGB_G,RGB_B,Force_X[N/m],Force_Y[N/m],Force_Magnitude[N/m],Force_Radial[N/m],Torque_Origin[N*m/m],Torque_Center[N*m/m],Magnetic_Energy[J/m],Boundary_Pixels\r\n' +
        '# _GROUP:a+b: touching bodies\r\n' +
        'rotor,100,100,100,1,2,0,0,3,3,0,10\r\nmagnet,255,0,0,4,5,0,0,6,6,0,10\r\n' +
        '_GROUP:rotor+magnet,100,100,100,5,7,0,0,9,9,0,20\r\n_SYSTEM_TOTAL,0,0,0,0,0,0,0,0,0,42,0\r\n';
    const parsed = context.parseForcesCsv(csv);
    assert.deepEqual(Array.from(parsed.materials, m => m.name), ['rotor', 'magnet', '_GROUP:rotor+magnet']);
    assert.deepEqual({...parsed.total}, {force_x: 5, force_y: 7, torque: 9});
    assert.equal(parsed.system_total_energy, 42);
    assert.equal(parsed.materials[2].group, true);
    assert.deepEqual({...context.forceRowStyle('_GROUP:rotor+magnet')}, {label: 'rotor+magnet (group)', dash: 'dash'});
    assert.deepEqual({...context.forceRowStyle('rotor')}, {label: 'rotor', dash: 'solid'});
    assert.equal(context.parseForcesCsv('no header'), null);
    // Every force-vs-step trace uses the row style.
    assert.equal((app.match(/name: forceRowStyle\(matName\)\.label/g) || []).length, 4);
});

test('polar and cartesian YAML templates carry the commented FEM switch', () => {
    const context = vm.createContext({});
    vm.runInContext(app.slice(app.indexOf('function femSwitchCommentLines'), app.indexOf('// Build the polar coordinate_system')), context);
    const lines = Array.from(context.femSwitchCommentLines());
    assert.ok(lines.every(l => l.startsWith('#')));
    for (const key of ['engine: fem', 'mesh_only: true', 'gap_layers: 2', 'force_tolerance: 0.05', 'max_growth_ratio: 1.3', 'fem_max_spacing'])
        assert.ok(lines.some(l => l.includes(key)), key);
    // Uncommented, the block is a valid FEM configuration.
    const block = lines.slice(1).map(l => l.replace(/^# ?/, '')).join('\n') + '\n';
    assert.deepEqual(check(block).filter(d => d.type === 'error'), []);
    const polar = app.slice(app.indexOf('function buildPolarYamlBlock'), app.indexOf('function buildPolarYamlBlock') + 6000);
    assert.match(polar, /lines\.push\(\.\.\.femSwitchCommentLines\(\)\)/);
    assert.equal((app.match(/lines\.push\(\.\.\.femSwitchCommentLines\(\)\)/g) || []).length, 2);
});

test('FEM element sizes (max_growth_ratio, fem_max_spacing) are checked in the editor and shown in the run review', () => {
    const errors = text => check(text).filter(d => d.type === 'error').map(d => d.text);
    const cart = 'mesh: {dx: 0.001, dy: 0.001}\n';
    const sized = fem + '  fem:\n    mesh:\n      max_growth_ratio: 1.3\n' + cart + 'materials:\n  rotor: {rgb: [1,2,3], mu_r: 1000, fem_max_spacing: 0.002}\n';
    assert.deepEqual(check(sized), []);
    assert.match(errors(fem + '  fem:\n    mesh:\n      max_growth_ratio: 1\n')[0], /ratio above 1/);
    assert.match(errors(fem + '  fem:\n    mesh:\n      max_growth_ratio: fast\n').join(' '), /ratio above 1/);
    assert.match(errors(fem + cart + 'materials:\n  rotor: {rgb: [1,2,3], fem_max_spacing: -1}\n')[0], /positive length/);
    assert.match(errors(fem + cart + 'materials:\n  rotor: {rgb: [1,2,3], fem_max_spacing: 0.0005}\n')[0], /Below the FEM min_spacing \(0\.001 m\)/);
    assert.deepEqual(errors(fem + '  fem:\n    mesh:\n      min_spacing: 0.0002\n' + cart + 'materials:\n  rotor: {rgb: [1,2,3], fem_max_spacing: 0.0005}\n'), []);
    // min_spacing <= 0 is the default (dx), as in the solver.
    assert.match(errors(fem + '  fem:\n    mesh:\n      min_spacing: 0\n' + cart + 'materials:\n  rotor: {rgb: [1,2,3], fem_max_spacing: 0.0005}\n')[0], /Below the FEM min_spacing/);
    // The FDM ignores it: a warning, not an error.
    const fdm = check(cart + 'materials:\n  rotor: {rgb: [1,2,3], fem_max_spacing: 0.002}\n');
    assert.deepEqual(fdm.map(d => d.type), ['warning']);
    assert.match(fdm[0].text, /FEM only/);
    // Suggested under a material and under solver.fem.mesh.
    assert.ok(schema.keywords.materials.childrenProperties.includes('fem_max_spacing'));
    const summary = core.inspect(sized, schema, yaml).summary.femMesh;
    assert.equal(summary.growth, '1.3');
    assert.equal(summary.materialSizes, 'rotor 0.002');
    assert.equal(core.inspect(fem, schema, yaml).summary.femMesh.growth, 'none (default)');
});

test('FEM gap layers and force tolerance are checked in the editor and shown in the run review', () => {
    const errors = text => check(text).filter(d => d.type === 'error').map(d => d.text);
    assert.deepEqual(check(fem + '  fem:\n    mesh:\n      gap_layers: 3\n    refinement:\n      force_tolerance: 0.02\n'), []);
    assert.match(errors(fem + '  fem:\n    mesh:\n      gap_layers: 17\n')[0], /0 to 16/);
    assert.ok(errors(fem + '  fem:\n    mesh:\n      gap_layers: 1.5\n').length > 0);
    assert.match(errors(fem + '  fem:\n    refinement:\n      force_tolerance: 0\n')[0], /positive fraction/);
    const forceModel = fem + 'materials:\n  rotor: {rgb: [1,2,3], mu_r: 1000, calc_force: true}\n';
    assert.equal(core.inspect(forceModel, schema, yaml).summary.femMesh.refinement, 'forces');
    assert.equal(core.inspect(fem + '  fem:\n    refinement:\n      enabled: false\n' + 'materials:\n  rotor: {rgb: [1,2,3], calc_force: true}\n', schema, yaml).summary.femMesh.refinement, false);
    assert.equal(core.inspect(fem + '  fem:\n    refinement:\n      enabled: true\n', schema, yaml).summary.femMesh.refinement, true);
    // Only a calc_force body (as the solver's MatData::isBody) whose forces are written.
    const review = text => core.inspect(fem + text, schema, yaml).summary.femMesh.refinement;
    assert.equal(review('materials:\n  marker: {rgb: [1,2,3], mu_r: 1, calc_force: true}\n'), false);
    assert.equal(review('materials:\n  coil: {rgb: [1,2,3], jz: "$I*2", calc_force: true}\n'), 'forces');
    assert.equal(review('materials:\n  pm: {rgb: [1,2,3], magnetization: {Br: 1.2}, calc_force: true}\n'), 'forces');
    assert.equal(review('materials:\n  coil: {rgb: [1,2,3], jz: 0, calc_force: true}\n'), false);
    assert.equal(review('materials:\n  rotor: {rgb: [1,2,3], mu_r: 1000, calc_force: true}\ntransient:\n  enabled: true\n  export_fields: [Az]\n'), false);
    assert.equal(review('materials:\n  rotor: {rgb: [1,2,3], mu_r: 1000, calc_force: true}\ntransient:\n  enabled: true\n  export_fields: [Az, Forces]\n'), 'forces');
});

test('FEM Mesh plot is registered and its artifacts are served from the result folder', () => {
    assert.match(app, /fem_mesh: \{ name: 'FEM Mesh', render: renderFemMesh \}/);
    assert.match(html, /data-plot-type="fem_mesh"/);
    assert.match(server, /app\.get\('\/api\/fem-mesh'/);
    assert.match(server, /image: \['Mesh', 'mesh\.png'\], json: \['Mesh', 'mesh\.json'\], report: \['fem_report\.json'\]/);
    // Mesh-only results have no Az folder but must still be listed.
    assert.match(server, /fem_report\.json'\)\);\s+await fs\.access\(path\.join\(folderPath, 'Mesh', 'mesh\.json'\)\)/);
});
