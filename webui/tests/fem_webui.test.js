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
        minAngle: '25 (default)', refinement: false});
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
});

test('FEM Mesh plot is registered and its artifacts are served from the result folder', () => {
    assert.match(app, /fem_mesh: \{ name: 'FEM Mesh', render: renderFemMesh \}/);
    assert.match(html, /data-plot-type="fem_mesh"/);
    assert.match(server, /app\.get\('\/api\/fem-mesh'/);
    assert.match(server, /image: \['Mesh', 'mesh\.png'\], json: \['Mesh', 'mesh\.json'\], report: \['fem_report\.json'\]/);
    // Mesh-only results have no Az folder but must still be listed.
    assert.match(server, /fem_report\.json'\)\);\s+await fs\.access\(path\.join\(folderPath, 'Mesh', 'mesh\.json'\)\)/);
});
