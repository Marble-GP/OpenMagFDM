// Shared Plotly heatmap, contour, sizing and zoom state.
import { AppState } from '../core/state.js';
import { axisRange, axisValues, gridAxes, gridPicture } from './axes.js';
import { transformPolarToCartesian } from '../results/polar-transform.js';
import {
    newPlotForRender, preparePlotlyContainer, removeZoomTracking, showPlotMessage, snapshotPolarView,
} from '../results/render-context.js';

export function getContainerSize(container) {
    const rect = container.getBoundingClientRect();
    console.log(`Container rect: ${rect.width}x${rect.height}`);

    // Account for padding: 10px * 2 sides = 20px
    // Don't use default if size is too small (before initialization)
    const padding = 20;
    return {
        width: rect.width > 50 ? Math.max(rect.width - padding, 100) : 400,
        height: rect.height > 50 ? Math.max(rect.height - padding, 100) : 400
    };
}

function resolvePlotContainer(elementOrId) {
    return typeof elementOrId === 'string'
        ? document.getElementById(elementOrId)
        : elementOrId;
}

// Plotly may hold the title as an object.
const axisTitle = axis => axis.title?.text ?? axis.title ?? '';

/**
 * Save current zoom state of a plot
 * @param {string} containerId - Plot container ID
 * @param {object} layout - Plotly layout object with xaxis and yaxis
 */
function saveZoomState(containerId, layout) {
    if (layout && layout.xaxis && layout.yaxis) {
        AppState.plotZoomStates[containerId] = {
            xaxis: { range: layout.xaxis.range, title: axisTitle(layout.xaxis) },
            yaxis: { range: layout.yaxis.range, title: axisTitle(layout.yaxis) }
        };
    }
}

/**
 * Restore saved zoom state to a plot layout
 * @param {string} containerId - Plot container ID
 * @param {object} layout - Plotly layout object to modify
 * @returns {object} - Modified layout with restored zoom state
 */
export function restoreZoomState(containerId, layout) {
    const savedState = AppState.plotZoomStates[containerId];
    if (savedState && savedState.xaxis && savedState.yaxis) {
        if (!layout.xaxis) layout.xaxis = {};
        if (!layout.yaxis) layout.yaxis = {};
        // A zoom over r and θ says nothing about the arc view, nor the other way round.
        if (['xaxis', 'yaxis'].some(key => savedState[key].title !== axisTitle(layout[key]))) return layout;
        layout.xaxis.range = savedState.xaxis.range;
        layout.yaxis.range = savedState.yaxis.range;
    }
    return layout;
}

/**
 * Setup zoom state tracking for a Plotly container
 * @param {string} containerId - Plot container ID
 */
export function setupZoomTracking(containerOrId) {
    const container = resolvePlotContainer(containerOrId);
    if (!container) return;
    const containerId = container.id;

    removeZoomTracking(container);
    const handler = (eventData) => {
        // Save zoom state when user zooms/pans
        if (eventData['xaxis.range[0]'] !== undefined || eventData['xaxis.range'] !== undefined) {
            const layout = container.layout;
            saveZoomState(containerId, layout);
        }
    };
    container._zoomTrackingHandler = handler;
    container.on('plotly_relayout', handler);
}

// The drag mode that the tile of a plot shows: a plot drawn anew has to go on in it.
export function tileDragmode(container) {
    const mode = container.closest('.plot-tile')?.querySelector('.interaction-mode-btn')?.dataset.mode;
    return mode === 'zoom' || mode === 'pan' ? mode : false;
}

// Keeps the view of a plot inside a tile in state.zoomRange when the user zooms or pans.
export function trackZoomRange(plotDiv, state) {
    plotDiv.on('plotly_relayout', eventData => {
        if (!Object.keys(eventData || {}).some(key => /^[xy]axis\.(range|autorange)/.test(key))) return;
        const { xaxis, yaxis } = plotDiv._fullLayout;
        state.zoomRange = { xRange: [...xaxis.range], yRange: [...yaxis.range] };
    });
}

/**
 * A picture over the axes {x, y} of plots/axes.js, with the traces on it
 * @param {HTMLElement} container - Emptied plot container
 * @param {{x: object, y: object}} axes - From gridAxes()
 * @param {string} source - Address of the picture
 */
export async function plotPicture(container, axes, source, renderContext, { traces = [], title = null } = {}) {
    const { width, height } = getContainerSize(container), axis = side => ({ title: side.title, range: axisRange(side), showgrid: false });
    const layout = restoreZoomState(container.id, {
        width, height, margin: { l: 35, r: 10, t: title ? 25 : 10, b: 35 }, ...(title && { title: { text: title, font: { size: 12 } } }),
        xaxis: { ...axis(axes.x), ...(axes.sameScale && { scaleanchor: 'y', scaleratio: 1 }) }, yaxis: axis(axes.y),
        images: [gridPicture(axes, source, traces.length ? 'below' : 'above')], dragmode: false
    });
    await newPlotForRender(container, traces, layout, { responsive: true, displayModeBar: AppState.showPlotlyModeBar }, renderContext);
    setupZoomTracking(container);
}

// The axes of the plane around a polar model, from -r_end to r_end.
export function arcAxes(conditions, sameScale) {
    const r = (conditions.polar?.r_end || conditions.r_o || 1) * 1000, axis = title => ({ title, start: -r, end: r, step: 0 });
    return { x: axis('X [mm]'), y: axis('Y [mm]'), sameScale };
}

// signed: Az and Jz change their sign at the anti-periodic sides of a sector
export async function plotHeatmap(elementOrId, data, title, usePhysicalAxes = false, useHarmonicMean = false, renderContext = null, signed = false) {
    const container = resolvePlotContainer(elementOrId);
    const elementId = container?.id || String(elementOrId);
    const analysisConditions = renderContext?.analysisConditions || AppState.analysisConditions;
    const polarView = renderContext?.polarView || snapshotPolarView(analysisConditions);
    if (!container) {
        console.error(`plotHeatmap: Container not found: ${elementId}`);
        return;
    }

    if (!data || data.length === 0) {
        showPlotMessage(container, '<p>No data available</p>', renderContext);
        return;
    }

    if (typeof FieldGPU !== 'undefined' && FieldGPU.render(container, data, title, usePhysicalAxes, useHarmonicMean, renderContext)) return;
    // Clear container before plotting
    preparePlotlyContainer(container, renderContext, true);

    // Get container size
    const size = getContainerSize(container);

    const colorbarThickness = Math.min(24, Math.floor(size.width * 0.1));

    // Separate title into graph title and colorbar title (unit)
    // Expected format: "Physical Quantity [Unit]" or just "Title"
    let graphTitle = title;
    let colorbarTitle = '';
    const unitMatch = title.match(/^(.+?)\s+(\[.+?\])(.*)$/);
    if (unitMatch) {
        graphTitle = unitMatch[1] + (unitMatch[3] || ''); // Physical quantity + any suffix
        colorbarTitle = unitMatch[2]; // [Unit]
    }

    // Get plot configuration if available
    // elementId might be "container-plot-1", but plotConfigs uses "plot-1"
    const plotId = elementId.replace('container-', '');
    const plotConfig = AppState.plotConfigs[plotId] || {};

    console.log(`plotHeatmap: elementId=${elementId}, plotId=${plotId}, config=`, plotConfig);

    const trace = {
        z: data,
        type: 'heatmap',
        colorscale: plotConfig.colorscale || 'Viridis',
        colorbar: {
            title: colorbarTitle,
            thickness: colorbarThickness,
            len: 1.0
        }
    };

    // Apply z-range (colorscale range) if configured
    if (plotConfig.zRange && plotConfig.zRange !== 'auto') {
        trace.zmin = plotConfig.zRange[0];
        trace.zmax = plotConfig.zRange[1];
    }

    // Generate physical axes if requested and conditions are available
    let xaxis, yaxis;
    if (usePhysicalAxes && polarView.cartesianTransform) {
        Object.assign(trace, transformPolarToCartesian(data, analysisConditions, {
            repeats: polarView.fullModel ? polarView.fullModelMultiplier : 1, harmonicMean: useHarmonicMean, signed
        }));
        const axes = arcAxes(analysisConditions);
        xaxis = { title: axes.x.title, range: [axes.x.start, axes.x.end], ...(polarView.aspectLocked !== false && { scaleanchor: 'y', scaleratio: 1 }) };
        yaxis = { title: axes.y.title, range: [axes.y.start, axes.y.end] };
    } else {
        const axes = gridAxes(usePhysicalAxes ? analysisConditions : null, data.length, data[0]?.length || 0);
        if (usePhysicalAxes && analysisConditions) Object.assign(trace, { x: axisValues(axes.x), y: axisValues(axes.y) });
        xaxis = { title: axes.x.title };
        yaxis = { title: axes.y.title };
    }

    // Update title for full model
    if (polarView.isPolar && polarView.fullModel && polarView.fullModelMultiplier > 1) {
        graphTitle += ` (Full Model ×${polarView.fullModelMultiplier})`;
    }

    let layout = {
        width: size.width,
        height: size.height,
        title: graphTitle,
        xaxis: xaxis,
        yaxis: yaxis,
        margin: { t: 40, r: colorbarThickness + 15, b: 40, l: 60 },
        dragmode: false
    };

    // Apply plot configuration ranges if specified
    if (plotConfig.xRange && plotConfig.xRange !== 'auto') {
        layout.xaxis.range = plotConfig.xRange;
    }
    if (plotConfig.yRange && plotConfig.yRange !== 'auto') {
        layout.yaxis.range = plotConfig.yRange;
    }

    // Restore saved zoom state if exists (only if no fixed range configured)
    if (!plotConfig.xRange || plotConfig.xRange === 'auto') {
        layout = restoreZoomState(elementId, layout);
    }

    const plot = await newPlotForRender(
        container,
        [trace],
        layout,
        { responsive: true, displayModeBar: AppState.showPlotlyModeBar },
        renderContext
    );
    setupZoomTracking(container);
    return plot;
}
