(function (root, factory) {
    if (typeof module === 'object' && module.exports) module.exports = factory(require('./yaml-intellisense'));
    else root.WorkspaceCore = factory(root.OpenMagYaml);
})(typeof globalThis !== 'undefined' ? globalThis : this, function (assist) {
    'use strict';
    // A body for the FEM forces (as MatData::isBody): a current (nonzero or a
    // formula/array), a magnetization, a B-H curve, mu_r != 1 or a preset (a formula
    // counts as a body).
    function forceBody(m) {
        const nonzero = v => v !== undefined && v !== null && (typeof v !== 'number' || v !== 0) &&
            !(typeof v === 'string' && Number(v) === 0 && v.trim() !== '');
        const mu = m.mu_r;
        const muBody = mu !== undefined && mu !== null && (typeof mu !== 'number' || Math.abs(mu - 1) > 1e-12) &&
            !(typeof mu === 'string' && mu.trim() !== '' && Number(mu) === 1);
        return nonzero(m.jz) || m.magnetization !== undefined || m['B-H'] !== undefined || m.preset !== undefined || muBody;
    }
    // refinement: true (configured), 'forces' (automatic: a calc_force body,
    // Forces exported and no refinement.enabled) or false.
    function femMesh(fem, materials, exportFields) {
        const mesh = fem?.mesh && typeof fem.mesh === 'object' ? fem.mesh : {};
        const num = (v, fallback) => ['number', 'string'].includes(typeof v) ? String(v) : fallback;
        const enabled = fem?.refinement && typeof fem.refinement === 'object' ? fem.refinement.enabled : undefined;
        const forcesWritten = !Array.isArray(exportFields) || exportFields.length === 0 || exportFields.includes('Forces');
        const anyForce = forcesWritten && materials && typeof materials === 'object' &&
            Object.values(materials).some(m => m && typeof m === 'object' && m.calc_force === true && forceBody(m));
        const sizes = materials && typeof materials === 'object' ? Object.entries(materials)
            .filter(([, m]) => m && typeof m === 'object' && ['number', 'string'].includes(typeof m.fem_max_spacing))
            .map(([name, m]) => `${name} ${m.fem_max_spacing}`) : [];
        return {meshOnly: fem?.mesh_only === true, minSpacing: num(mesh.min_spacing, 'dx (default)'),
            maxSpacing: num(mesh.max_spacing, '10·dx (default)'), minAngle: num(mesh.min_angle_deg, '25 (default)'),
            growth: num(mesh.max_growth_ratio, 'none (default)'), materialSizes: sizes.join(', '),
            refinement: enabled === true ? true : enabled === undefined && anyForce ? 'forces' : false};
    }
    // The files a 3D configuration names: [{key, id}]
    const MODEL_KEYS = ['section.polygons', 'section.image.file', 'section.cad.file', 'section.cad.part_data', 'mesh_3d.cad', 'mesh_3d.msh'];
    const modelFiles = doc => MODEL_KEYS.map(key => ({key, id: key.split('.').reduce((at, part) => at?.[part], doc)})).filter(({id}) => typeof id === 'string' && id);
    function dirty(current, saved) { return saved !== null && current !== saved; }
    function inspect(content, schema, yaml) {
        const diagnostics = assist.analyze(content, schema, yaml);
        let doc;
        try { doc = yaml.load(content); } catch (_) { doc = null; }
        const object = doc && typeof doc === 'object' && !Array.isArray(doc);
        const scalar = (v, fallback) => ['number', 'string', 'boolean'].includes(typeof v) ? String(v) : fallback;
        const library = object && Object.hasOwn(doc, 'material_presets') && !Object.hasOwn(doc, 'materials');
        const presets = library && doc.material_presets;
        const summary = library ? {
            kind: 'materials',
            materialCount: presets && typeof presets === 'object' && !Array.isArray(presets) ? Object.keys(presets).length : 0,
        } : object && String(doc.dimension) === '3' ? {
            kind: 'config',
            engine: 'fem3d',
            modelFiles: modelFiles(doc),
            femMesh: null,
            coordinates: `3D (${['section', 'mesh_3d'].filter(key => doc[key]).join(', ') || 'no model yet'})`,
            solver: 'newton',
            nonlinear: 'by the materials (B-H, mu_r of $H)',
            tolerance: scalar(doc.solver_3d?.newton?.tolerance, 'solver default'),
            steps: scalar(doc.transient?.total_steps, '1'),
            transient: scalar(doc.transient?.enabled, 'false (default)'),
            threads: scalar(doc.omp?.threads, 'runtime default'),
            chunks: 'not used',
            materialCount: doc.materials && typeof doc.materials === 'object' ? Object.keys(doc.materials).length : 0,
        } : object ? {
            kind: 'config',
            engine: scalar(doc.solver?.engine, 'fdm (default)'),
            femMesh: doc.solver?.engine === 'fem' ? femMesh(doc.solver.fem, doc.materials, doc.transient?.export_fields) : null,
            coordinates: scalar(doc.coordinate_system, 'cartesian (default)'),
            solver: scalar(doc.nonlinear_solver?.solver_type, 'solver default'),
            nonlinear: scalar(doc.nonlinear_solver?.enabled, 'false (default)'),
            tolerance: scalar(doc.nonlinear_solver?.tolerance, 'solver default'),
            steps: scalar(doc.transient?.total_steps, 'solver default'),
            transient: scalar(doc.transient?.enabled, 'false (default)'),
            threads: scalar(doc.omp?.threads, 'runtime default'),
            chunks: scalar(doc.transient?.parallel_chunks, 'solver default'),
            materialCount: doc.materials && typeof doc.materials === 'object' ? Object.keys(doc.materials).length : 0,
        } : null;
        return {version: 1, valid: Boolean(object) && !diagnostics.some(d => d.type === 'error'), diagnostics, summary,
            scope: summary?.engine === 'fem3d' ? 'Syntax only: the 3D solver checks a 3D configuration itself (analysis_check, or MagFEM3D --check).'
                : 'Editor assistance only; formulas, external files and physical consistency are not fully evaluated.'};
    }
    function files(items, query, sort) {
        const q = query.trim().toLocaleLowerCase();
        return items.filter(f => !q || String(f.name).toLocaleLowerCase().includes(q)).slice().sort((a, b) => {
            if (sort === 'size') return (Number(b.size) || 0) - (Number(a.size) || 0) || String(a.name).localeCompare(String(b.name));
            if (sort === 'name') return String(a.name).localeCompare(String(b.name), undefined, {numeric: true});
            return (Date.parse(b.modified || b.mtime || '') || 0) - (Date.parse(a.modified || a.mtime || '') || 0) || String(a.name).localeCompare(String(b.name));
        });
    }
    return {dirty, inspect, files};
});
