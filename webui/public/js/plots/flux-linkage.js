// Flux linkage and back-EMF timelines.
import { AppState } from '../core/state.js';
import { escapeHtml } from '../core/ui.js';
import { getContainerSize } from './plotly-base.js';
import { getCurrentResultPath } from '../results/field-data.js';
import {
    assertRenderContextCurrent, discardStaleRender, ensureDashboardRenderContext,
    isRenderContextCurrent, newPlotForRender, preparePlotlyContainer, showPlotMessage,
} from '../results/render-context.js';

// Phase Z: Flux Linkage / Back-EMF timeline (CSV-driven)
//
// Source: <resultPath>/FluxLinkage/flux_linkage.csv written by the solver's
// exportFluxLinkageCSV() (MagneticFieldAnalyzer.cpp:2347+). Header row is
//   step,<Phi_name_1>,<Phi_name_2>,...
// Each subsequent row is a step index and one Φ value per defined path.
//
// The solver rewrites this CSV after every completed step. Never retain it
// across dashboard reloads: a result path can keep growing during analysis.
// Two palette items consume this:
//   - flux_linkage_time  → Φ(step)
//   - back_emf_time      → -dΦ/dstep (back-EMF convention, proportional to
//                          the per-phase induced voltage when the rotor
//                          advances uniformly per step)
//
// Plotly's built-in legend click hides/shows traces, so the user can
// inspect one phase at a time without us writing a custom legend.
async function loadFluxLinkageData(providedResultPath = null, signal = null) {
    const resultPath = providedResultPath || getCurrentResultPath();
    if (!resultPath) return null;

    try {
        const response = await fetch(
            `/api/load-csv-raw?result=${encodeURIComponent(resultPath)}`
            + `&file=FluxLinkage/flux_linkage.csv`,
            signal ? { cache: 'no-store', signal } : { cache: 'no-store' });
        if (!response.ok) return null;
        const text = await response.text();
        if (!text || !text.trim()) return null;

        return FluxFilter.parseFlux(text);
    } catch (e) {
        if (e && e.name === 'AbortError') throw e;
        throw e;
    }
}

// Map "Phi_Coil_A" / "Phi_A" / "PhiA" → red, B → green, C → blue.
// IPMSM / electrical-engineering convention. Falls back to Plotly auto
// for anything that doesn't pattern-match.
function fluxPhaseColor(name) {
    const u = name.toUpperCase();
    if (/(^|[_-])A$|COIL[_-]?A|PHI[_-]?A|_PHASEA/.test(u)) return '#d62728';
    if (/(^|[_-])B$|COIL[_-]?B|PHI[_-]?B|_PHASEB/.test(u)) return '#2ca02c';
    if (/(^|[_-])C$|COIL[_-]?C|PHI[_-]?C|_PHASEC/.test(u)) return '#1f77b4';
    return null;
}

function fluxFilterSettings(plotId, resultPath = getCurrentResultPath()) {
    const saved = AppState.plotConfigs[plotId]?.fluxFilter;
    // A period asserted for one result must never leak into another model.
    return FluxFilter.options(saved && saved.resultPath === resultPath ? saved : {});
}

export function fluxFilterControls(plotId) {
    const settings = fluxFilterSettings(plotId);
    return `<fieldset class="flux-filter-controls"><legend>Flux / EMF estimate</legend>
        <div class="config-row"><label for="fluxMode_${plotId}">Processing:</label>
        <select id="fluxMode_${plotId}" onchange="updateFluxFilterInputs('${plotId}')">
            <option value="off" ${settings.mode === 'off' ? 'selected' : ''}>Off — raw data</option>
            <option value="local" ${settings.mode === 'local' ? 'selected' : ''}>Robust local fit</option>
            <option value="periodic" ${settings.mode === 'periodic' ? 'selected' : ''}>Repeating-state blend + local fit</option>
        </select></div>
        <div class="config-row"><label for="fluxWindow_${plotId}">Fit window:</label>
            <input type="number" id="fluxWindow_${plotId}" min="5" max="51" step="2" value="${settings.window}" ${settings.mode === 'off' ? 'disabled' : ''}><span>samples (odd)</span></div>
        <div class="config-row"><label for="fluxPeriod_${plotId}">Full-state period:</label>
            <input type="number" id="fluxPeriod_${plotId}" min="6" step="1" value="${settings.period || ''}" ${settings.mode !== 'periodic' ? 'disabled' : ''}><span>steps</span></div>
        <p class="flux-filter-help">Fit the flux first, then differentiate the fitted curve. Raw data stays visible; solver files are unchanged.
        Adaptive weights reduce isolated deviations but may also change real harmonics.</p>
        <p class="flux-filter-help">Repeating-state mode needs at least two periods. Specify a period in which <strong>geometry, excitation and boundary conditions all repeat</strong>.
        Equal rotor angle or translated position alone is not enough. Non-converged points and gaps are not filled.</p>
        <p id="fluxError_${plotId}" class="flux-filter-error" role="alert" tabindex="-1"></p>
        </fieldset>`;
}

export function updateFluxFilterInputs(plotId) {
    const mode = document.getElementById('fluxMode_' + plotId).value;
    document.getElementById('fluxWindow_' + plotId).disabled = mode === 'off';
    document.getElementById('fluxPeriod_' + plotId).disabled = mode !== 'periodic';
}

async function loadFluxQuality(resultPath, signal) {
    const response = await fetch(`/api/load-csv-raw?result=${encodeURIComponent(resultPath)}&file=FluxLinkage/flux_linkage_status.csv`, {cache: 'no-store', signal});
    if (response.status === 404) return null; // Legacy result; quality is unknown.
    if (!response.ok) throw Error('Quality metadata unavailable; estimate withheld.');
    return FluxFilter.parseStatus(await response.text());
}

function calculateFluxEstimate(data, settings, status, signal) {
    if (signal.aborted) return Promise.reject(new DOMException('Aborted', 'AbortError'));
    if (settings.mode === 'off') return Promise.resolve(FluxFilter.analyze(data, settings, status));
    if (typeof Worker === 'undefined') {
        if (data.steps.length * data.phiNames.length > 5000) return Promise.reject(Error('A Web Worker is required to filter this many samples.'));
        return Promise.resolve(FluxFilter.analyze(data, settings, status));
    }
    return new Promise((resolve, reject) => {
        const worker = new Worker('flux-filter-worker.js');
        const finish = (error, result) => {
            signal.removeEventListener('abort', abort); worker.terminate();
            if (error) reject(error); else resolve(result);
        };
        const abort = () => finish(new DOMException('Aborted', 'AbortError'));
        signal.addEventListener('abort', abort, {once: true});
        worker.onmessage = event => finish(event.data.error ? Error(event.data.error) : null, event.data.result);
        worker.onerror = () => finish(Error('Flux estimate worker failed; raw results remain available with processing Off.'));
        worker.postMessage({data, settings, status});
    });
}

async function renderFluxTimeline(containerId, step, renderContext, derivative) {
    const container = document.getElementById(containerId);
    if (!container) return;
    renderContext = ensureDashboardRenderContext(containerId, step, renderContext);
    const plotId = containerId.replace('container-', '');
    const settings = fluxFilterSettings(plotId, renderContext.resultPath);
    try {
        const data = await loadFluxLinkageData(renderContext.resultPath, renderContext.controller.signal);
        assertRenderContextCurrent(renderContext, container);
        if (!data || data.steps.length < (derivative ? 2 : 1)) {
            showPlotMessage(container, '<div style="padding:20px">Flux linkage data is not available. Define flux_linkage in the YAML and run a transient analysis.</div>', renderContext);
            return;
        }
        let quality = null, qualityError = '';
        if (settings.mode !== 'off') {
            try { quality = await loadFluxQuality(renderContext.resultPath, renderContext.controller.signal); }
            catch (error) { if (error.name === 'AbortError') throw error; qualityError = error.message; }
        }
        let actualSettings = qualityError ? {...settings, mode: 'off'} : settings, analysis;
        try { analysis = await calculateFluxEstimate(data, actualSettings, quality, renderContext.controller.signal); }
        catch (error) {
            if (error.name === 'AbortError') throw error;
            qualityError = error.message;
            actualSettings = {...settings, mode: 'off'};
            analysis = FluxFilter.analyze(data, actualSettings, quality);
        }
        assertRenderContextCurrent(renderContext, container);
        const traces = [], notes = new Set();
        let excluded = 0, pooled = 0, maxDifference = 0;
        const colors = ['#d62728', '#2ca02c', '#1f77b4', '#9467bd', '#8c564b', '#17becf'];
        data.phiNames.forEach((name, index) => {
            const result = analysis[name], color = fluxPhaseColor(name) || colors[index % colors.length];
            const label = derivative ? name.replace(/^Phi/i, 'EMF').replace(/^Φ/i, 'EMF') : name;
            const x = derivative ? result.x.map(v => v + 1) : data.steps.map(v => v + 1);
            const raw = derivative ? result.raw : data.phiSeries[name];
            const estimated = derivative ? result.estimated : result.smoothed;
            const filtered = actualSettings.mode !== 'off';
            traces.push({x, y: raw, type: 'scatter', mode: 'lines+markers', name: filtered ? `${label} (raw)` : label,
                line: {width: filtered ? 1 : 2, color, dash: filtered ? 'dot' : 'solid'}, marker: {size: 4, color}, opacity: filtered ? .45 : 1, connectgaps: false});
            if (filtered && estimated.some(Number.isFinite)) traces.push({x, y: estimated, type: 'scatter', mode: 'lines', name: `${label} (estimate)`,
                line: {width: 2.5, color}, connectgaps: false, customdata: raw,
                hovertemplate: 'Step %{x}<br>Estimate %{y:.6e}<br>Raw %{customdata:.6e}<extra>%{fullData.name}</extra>'});
            excluded = Math.max(excluded, result.excluded); pooled = Math.max(pooled, result.pooled);
            if (Number.isFinite(result.differenceRms)) maxDifference = Math.max(maxDifference, result.differenceRms);
            if (filtered && result.note) notes.add(result.note);
        });
        let note = derivative ? 'Derivative per step — physical time is not stored; this is not voltage in V.' : '';
        if (settings.mode !== 'off') {
            note = qualityError || `${settings.mode === 'periodic' ? 'Repeating state' : 'Robust local fit'} · ${settings.window} samples · ${excluded} excluded${pooled ? ` · ${pooled} matched samples` : ''} · ${quality === null ? 'convergence metadata unavailable' : 'convergence metadata applied'}`;
            note += '<br>' + (qualityError ? 'Raw data retained.' : Array.from(notes).join(' '));
            if (derivative && !qualityError) note += `<br>Max RMS difference from raw derivative: ${maxDifference.toExponential(3)} (not an error bound).`;
        }
        preparePlotlyContainer(container, renderContext);
        const size = getContainerSize(container), config = AppState.plotConfigs[plotId] || {};
        const lineLength = Math.max(28, Math.floor((size.width - 90) / 5.3));
        const noteLines = note ? note.split('<br>').flatMap(line => {
            const lines = [''];
            for (const word of line.split(' ')) {
                if (lines[lines.length - 1].length + word.length > lineLength) lines.push('');
                lines[lines.length - 1] += (lines[lines.length - 1] ? ' ' : '') + word;
            }
            return lines;
        }) : [];
        const layout = {
            width: size.width, height: size.height, margin: {l: 65, r: 20, t: note ? 25 + noteLines.length * 13 : 20, b: 60},
            xaxis: {title: 'Step', zeroline: false},
            yaxis: {title: derivative ? '-dΦ/dstep [Wb/m per step]' : 'Φ [Wb/m]', zeroline: true, tickformat: '.2e'},
            legend: {orientation: 'h', x: 0, y: -.18}, showlegend: true, hovermode: 'closest',
            annotations: note ? [{xref: 'paper', yref: 'paper', x: 0, y: 1.04, xanchor: 'left', yanchor: 'bottom', showarrow: false,
                align: 'left', font: {size: 10, color: '#526477'}, text: noteLines.map(escapeHtml).join('<br>')}] : []
        };
        if (Array.isArray(config.xRange)) layout.xaxis.range = config.xRange;
        if (Array.isArray(config.yRange)) layout.yaxis.range = config.yRange;
        await newPlotForRender(container, traces, layout, {responsive: true, displayModeBar: AppState.showPlotlyModeBar}, renderContext);
    } catch (error) {
        if (error.name === 'AbortError' || !isRenderContextCurrent(renderContext, container)) { discardStaleRender(container, renderContext); return; }
        showPlotMessage(container, `<div style="padding:20px">${escapeHtml(error.message)}</div>`, renderContext);
    }
}

export async function renderFluxLinkageTime(containerId, step, renderContext = null) {
    return renderFluxTimeline(containerId, step, renderContext, false);
}

export async function renderBackEMFTime(containerId, step, renderContext = null) {
    return renderFluxTimeline(containerId, step, renderContext, true);
}
