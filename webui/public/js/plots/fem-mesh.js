// FEM mesh image and its summary.
import { AppState } from '../core/state.js';
import { loadImageDataUrl } from './image-tools.js';
import { getContainerSize, restoreZoomState, setupZoomTracking } from './plotly-base.js';
import {
    discardStaleRender, ensureDashboardRenderContext, isRenderContextCurrent, newPlotForRender,
    preparePlotlyContainer, showPlotMessage,
} from '../results/render-context.js';

// One-line summary of FEM mesh artifacts (Mesh/mesh.json + fem_report.json).
// Pure function: shared with the tests.
function femMeshSummary(mesh, report) {
    const q = mesh?.quality || {}, num = (v, d = 1) => Number.isFinite(v) ? v.toFixed(d) : '?';
    const parts = [];
    if (report?.status) parts.push(report.status === 'completed' ? 'solved' : report.status.replace(/_/g, ' '));
    // A transient run remeshes every step; the artifacts are one step's mesh.
    const stepLabel = mesh?.remeshed_each_step ? `step ${mesh.step ?? 1} mesh (remeshed each step): ` : '';
    parts.push(`${stepLabel}${mesh?.nodes ?? '?'} nodes / ${mesh?.triangles ?? '?'} triangles`);
    parts.push(`min angle ${num(q.min_angle_deg)}° (gate ${num(q.min_angle_gate_deg, 0)}°)`);
    if (mesh?.checks?.flagged_triangles > 0) parts.push(`${mesh.checks.flagged_triangles} flagged (orange)`);
    const growth = mesh?.size_control?.max_growth_ratio;
    if (Number.isFinite(growth)) parts.push(`growth ≤ ${growth}`);
    const mm = v => Number.isFinite(v) ? (v * 1e3).toPrecision(3) : '?';
    for (const m of Array.isArray(mesh?.checks?.materials) ? mesh.checks.materials : [])
        if (Number.isFinite(m?.fem_max_spacing_m))
            parts.push(`${m.name} edge ${mm(m.mean_edge_m)} mm (target ${mm(m.fem_max_spacing_m)} mm)`);
    const issues = Array.isArray(mesh?.issues) ? mesh.issues.slice() : [];
    const reason = String(report?.error || '').replace(/^FEM_[A-Z_]+:\s*/, '');
    if (reason && !issues.some(i => i.includes(reason))) issues.unshift(report.error);
    if (report?.solver && report.solver.converged === false && report.status !== 'mesh_only') issues.push('nonlinear solve did not converge');
    if (report?.solver?.force_not_converged_steps > 0)
        issues.push(`forces not converged to force_tolerance in ${report.solver.force_not_converged_steps} step(s); refine the mesh`);
    return {passed: q.passed === true, text: parts.join(' · '), issues};
}

export async function renderFemMesh(containerId, step, renderContext = null) {
    renderContext = ensureDashboardRenderContext(containerId, step, renderContext);
    const resultPath = renderContext.resultPath;
    if (!resultPath) throw new Error('No result selected');
    const container = document.getElementById(containerId);
    if (!container) return;
    const url = file => `/api/fem-mesh?result=${encodeURIComponent(resultPath)}&file=${file}&t=${Date.now()}`;
    const signal = renderContext.controller.signal;
    try {
        const meshResponse = await fetch(url('json'), { signal });
        if (!meshResponse.ok) throw new Error('FEM mesh artifacts not available');
        const mesh = await meshResponse.json();
        const report = await fetch(url('report'), { signal })
            .then(r => r.ok ? r.json() : null)
            .catch(error => { if (error && error.name === 'AbortError') throw error; return null; });
        const imageUrl = mesh.files?.image ? await loadImageDataUrl(url('image'), signal) : null;
        const summary = femMeshSummary(mesh, report);

        preparePlotlyContainer(container, renderContext);
        const size = getContainerSize(container);
        // mesh.png covers whole image pixels: pixel i spans [(i-0.5)dx, (i+0.5)dx].
        const e = mesh.image?.extent_m || {xmin: 0, xmax: 1, ymin: 0, ymax: 1};
        const mm = v => v * 1000;
        const issueText = summary.issues.slice(0, 3).map(i => `⚠ ${String(i).replace(/[<>&]/g, '')}`).join('<br>');
        let layout = {
            width: size.width,
            height: size.height,
            margin: { l: 45, r: 10, t: issueText ? 60 : 40, b: 35 },
            title: { text: `FEM Mesh — ${summary.text.replace(/[<>&]/g, '')}`, font: { size: 12, color: summary.passed ? '#333' : '#b00' } },
            xaxis: { title: 'X [mm]', range: [mm(e.xmin), mm(e.xmax)], showgrid: false, zeroline: false },
            yaxis: { title: 'Y [mm]', range: [mm(e.ymin), mm(e.ymax)], showgrid: false, zeroline: false, scaleanchor: 'x' },
            images: imageUrl ? [{
                source: imageUrl, xref: 'x', yref: 'y', x: mm(e.xmin), y: mm(e.ymax),
                sizex: mm(e.xmax - e.xmin), sizey: mm(e.ymax - e.ymin), sizing: 'stretch', layer: 'below'
            }] : [],
            annotations: issueText ? [{ text: issueText, xref: 'paper', yref: 'paper', x: 0, y: 1, yanchor: 'bottom',
                xanchor: 'left', showarrow: false, align: 'left', font: { size: 12, color: '#b00' } }] : [],
        };
        if (!imageUrl) layout.annotations.push({ text: 'No mesh image (mesh generation produced no triangles)',
            xref: 'paper', yref: 'paper', x: 0.5, y: 0.5, showarrow: false });
        layout = restoreZoomState(containerId, layout);
        await newPlotForRender(container, [], layout, { responsive: true, displayModeBar: AppState.showPlotlyModeBar }, renderContext);
        setupZoomTracking(containerId);
    } catch (error) {
        if ((error && error.name === 'AbortError') || !isRenderContextCurrent(renderContext, container)) {
            discardStaleRender(container, renderContext);
            return;
        }
        showPlotMessage(container, '<div style="padding: 20px; text-align: center; color: #666;">FEM mesh not available<br><small>(only results of solver.engine: fem have Mesh/mesh.json)</small></div>', renderContext);
    }
}
