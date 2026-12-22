// Shared Plotly heatmap, contour, sizing and zoom state.
import { AppState } from '../core/state.js';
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

/**
 * Save current zoom state of a plot
 * @param {string} containerId - Plot container ID
 * @param {object} layout - Plotly layout object with xaxis and yaxis
 */
function saveZoomState(containerId, layout) {
    if (layout && layout.xaxis && layout.yaxis) {
        AppState.plotZoomStates[containerId] = {
            xaxis: { range: layout.xaxis.range },
            yaxis: { range: layout.yaxis.range }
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

export async function plotHeatmap(elementOrId, data, title, usePhysicalAxes = false, useHarmonicMean = false, renderContext = null) {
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

    // Colorbar width should be 10% of total width (9:1 ratio)
    const colorbarThickness = Math.floor(size.width * 0.1);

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
    if (usePhysicalAxes && analysisConditions) {
        const rows = data.length;
        const cols = data[0]?.length || 0;
        const coordSys = analysisConditions.coordinate_system || 'cartesian';

        if (coordSys === 'polar' && polarView.cartesianTransform) {
            // Apply polar to cartesian transformation
            const transformedData = transformPolarToCartesian(
                data,
                analysisConditions,
                polarView.fullModel,
                useHarmonicMean,
                polarView.fullModelMultiplier
            );

            trace.x = transformedData.x;
            trace.y = transformedData.y;
            trace.z = transformedData.z;

            const r_o = analysisConditions.polar?.r_end || analysisConditions.r_o || 1;
            xaxis = {
                title: 'X [mm]',
                range: [-r_o * 1000, r_o * 1000],
                ...(polarView.aspectLocked !== false && { scaleanchor: 'y', scaleratio: 1 })
            };
            yaxis = {
                title: 'Y [mm]',
                range: [-r_o * 1000, r_o * 1000]
            };
        } else if (coordSys === 'polar') {
            // Original polar view (r vs theta)
            const theta_start = analysisConditions.theta_start || 0;
            const dr = analysisConditions.dr || 0.001;
            const dtheta = analysisConditions.dtheta || 0.001;
            const r_orientation = analysisConditions.polar?.r_orientation || 'horizontal';

            // Determine nr and ntheta based on r_orientation
            let nr, ntheta;
            if (r_orientation === 'horizontal') {
                // data[theta][r]: rows = ntheta, cols = nr
                nr = cols;
                ntheta = rows;
            } else {
                // data[r][theta]: rows = nr, cols = ntheta
                nr = rows;
                ntheta = cols;
            }

            // r: mm (from 0), theta: radians
            const rVals = Array.from({ length: nr }, (_, i) => i * dr * 1000);
            const thetaVals = Array.from({ length: ntheta }, (_, i) => theta_start + i * dtheta);

            if (r_orientation === 'horizontal') {
                trace.x = rVals;
                trace.y = thetaVals;
                xaxis = { title: 'r - r_start [mm]' };
                yaxis = { title: 'θ [rad]' };
            } else {
                trace.x = thetaVals;
                trace.y = rVals;
                xaxis = { title: 'θ [rad]' };
                yaxis = { title: 'r - r_start [mm]' };
            }
        } else {
            // Cartesian coordinates
            const dx = analysisConditions.dx || 0.001;
            const dy = analysisConditions.dy || 0.001;

            // Cartesian: both in mm
            const xVals = Array.from({ length: cols }, (_, i) => i * dx * 1000);
            const yVals = Array.from({ length: rows }, (_, i) => i * dy * 1000);

            trace.x = xVals;
            trace.y = yVals;
            xaxis = { title: 'X [mm]' };
            yaxis = { title: 'Y [mm]' };
        }
    } else {
        xaxis = { title: 'X [pixels]' };
        yaxis = { title: 'Y [pixels]' };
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
