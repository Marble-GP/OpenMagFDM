// Iron loss over one period of the field: per material, per harmonic, and its map.
import { AppState } from '../core/state.js';
import { escapeHtml } from '../core/ui.js';
import { flipVertical } from '../results/field-math.js';
import { loadFieldData } from '../results/field-data.js';
import {
    assertRenderContextCurrent, discardStaleRender, ensureDashboardRenderContext,
    isRenderContextCurrent, newPlotForRender, preparePlotlyContainer, showPlotMessage,
} from '../results/render-context.js';
import { getContainerSize, plotHeatmap } from './plotly-base.js';

const NONE = 'This result has no iron loss. Give the period of the field under iron_loss and the coefficients c1, c2 and k of the materials in the YAML, then run a transient analysis over one period.';
const HYSTERESIS = '#3b76af', EDDY = '#c4711f';
const digits = value => Number(value.toPrecision(4)).toString();

async function file(name, context) {
    const response = await fetch(`/api/load-csv-raw?result=${encodeURIComponent(context.resultPath)}&file=IronLoss/${name}`, { cache: 'no-store', signal: context.controller.signal });
    return response.ok ? response.text() : null;
}

// {harmonic, frequency, hysteresis, eddy} over all materials, from IronLoss/harmonics.csv. A material's name may hold a
// comma (it is quoted then), so the numbers are read from the end of the line.
export function lossByHarmonic(csv) {
    const sums = new Map();
    for (const line of csv.trim().split(/\r?\n/).slice(1)) {
        const [harmonic, frequency, , hysteresis, eddy] = line.split(',').slice(-5).map(Number);
        if (![harmonic, frequency, hysteresis, eddy].every(Number.isFinite)) continue;
        const sum = sums.get(harmonic) || { harmonic, frequency, hysteresis: 0, eddy: 0 };
        sum.hysteresis += hysteresis; sum.eddy += eddy;
        sums.set(harmonic, sum);
    }
    return [...sums.values()].sort((a, b) => a.harmonic - b.harmonic);
}

// Two bars on top of each other per entry of x, with the sum above them.
async function bars(container, context, x, rows, { xaxis, title, hover }) {
    const size = getContainerSize(container), totals = rows.map(row => row.hysteresis + row.eddy), largest = Math.max(...totals);
    const bar = (name, key, color) => ({
        x, y: rows.map(row => row[key]), name, type: 'bar', ...(rows.length < 3 && { width: .4 }), marker: { color, line: { color: '#fff', width: 1 } }, customdata: rows.map((row, k) => hover(row, totals[k])),
        hovertemplate: `${name} %{y:.4g} W/m<br>%{customdata}<extra></extra>`
    });
    preparePlotlyContainer(container, context);
    await newPlotForRender(container, [bar('Hysteresis', 'hysteresis', HYSTERESIS), bar('Eddy currents', 'eddy', EDDY)], {
        width: size.width, height: size.height, ...(title && { title: { text: title, font: { size: 13 } } }), barmode: 'stack', bargap: .35, margin: { l: 60, r: 15, t: title ? 60 : 35, b: 45 },
        xaxis, yaxis: { title: 'Loss [W/m]', rangemode: 'tozero' }, legend: { orientation: 'h', traceorder: 'normal', x: 0, y: 1.02, yanchor: 'bottom' }, dragmode: false,
        annotations: rows.length > 12 ? [] : rows.map((row, k) => ({ x: x[k], y: totals[k], text: totals[k] > 1e-3 * largest ? digits(totals[k]) : '', showarrow: false, yanchor: 'bottom', font: { size: 12 } }))
    }, { responsive: true, displayModeBar: AppState.showPlotlyModeBar }, context);
}

async function render(containerId, step, renderContext, draw) {
    const container = document.getElementById(containerId);
    if (!container) return;
    const context = ensureDashboardRenderContext(containerId, step, renderContext);
    try {
        const text = await file('iron_loss.json', context), loss = text && JSON.parse(text);
        assertRenderContextCurrent(context, container);
        if (!loss) return void showPlotMessage(container, `<p class="plot-message">${NONE}</p>`, context);
        // like the other sums, for the whole machine when a sector is shown as one
        const view = context.polarView || {}, copies = view.isPolar && view.fullModel && view.fullModelMultiplier > 1 ? view.fullModelMultiplier : 1;
        await draw(container, context, loss, copies, copies > 1 ? 'the full machine' : '');
    } catch (error) {
        if (error?.name === 'AbortError' || !isRenderContextCurrent(context, container)) return void discardStaleRender(container, context);
        console.error('Iron loss plot error:', error);
        showPlotMessage(container, `<p class="plot-message" data-state="error">Error: ${escapeHtml(error.message)}</p>`, context);
    }
}

export const renderIronLoss = (containerId, step, renderContext = null) => render(containerId, step, renderContext, (container, context, loss, copies, where) =>
    bars(container, context, loss.materials.map(row => escapeHtml(row.material)), loss.materials.map(row => ({ ...row, hysteresis: row.hysteresis * copies, eddy: row.eddy * copies })), {
        xaxis: { type: 'category', automargin: true }, title: `Iron loss ${digits(loss.total.total * copies)} W/m${where && ` in ${where}`}, ${digits(loss.fundamental_Hz)} Hz`,
        hover: (row, total) => `together ${digits(total)} W/m<br>mean ${digits(row.mean_W_per_m3)}, largest ${digits(row.max_W_per_m3)} W/m³`
    }));

export const renderIronLossHarmonics = (containerId, step, renderContext = null) => render(containerId, step, renderContext, async (container, context, loss, copies, where) => {
    const csv = await file('harmonics.csv', context);
    assertRenderContextCurrent(context, container);
    const rows = lossByHarmonic(csv || '').map(row => ({ ...row, hysteresis: row.hysteresis * copies, eddy: row.eddy * copies }));
    if (!rows.length) return void showPlotMessage(container, '<p class="plot-message">This result has no IronLoss/harmonics.csv.</p>', context);
    await bars(container, context, rows.map(row => row.harmonic), rows, {
        xaxis: { title: `Harmonic of ${digits(loss.fundamental_Hz)} Hz`, tickformat: 'd', dtick: rows.length <= 24 ? 1 : undefined },
        title: where && `Iron loss of ${where}`, hover: (row, total) => `harmonic ${row.harmonic}, ${digits(row.frequency)} Hz: together ${digits(total)} W/m`
    });
});

export async function renderIronLossDensity(containerId, step, renderContext = null) {
    const context = ensureDashboardRenderContext(containerId, step, renderContext), container = document.getElementById(containerId);
    const text = await file('iron_loss.json', context);
    if (container) assertRenderContextCurrent(context, container);
    if (!text) return void (container && showPlotMessage(container, `<p class="plot-message">${NONE}</p>`, context));
    // one map for the run, in the positions of the first step
    const data = await loadFieldData('IronLoss', 1, context.resultPath, context.controller.signal);
    await plotHeatmap(containerId, flipVertical(data), 'Iron loss [W/m³]', true, false, context);
}
