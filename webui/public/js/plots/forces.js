// Force and torque timelines.
import { AppState } from '../core/state.js';
import { getContainerSize } from './plotly-base.js';
import { getCurrentResultPath } from '../results/field-data.js';
import {
    assertRenderContextCurrent, discardStaleRender, ensureDashboardRenderContext,
    isRenderContextCurrent, newPlotForRender, preparePlotlyContainer, showPlotMessage,
} from '../results/render-context.js';

// Helper: Load force data for a specific step
// Forces CSV rows. Material rows are bodies; rows starting with "_" are not
// (_SYSTEM_TOTAL: the co-energy; _GROUP:a+b: touching bodies as one rigid
// body, already the sum of its materials) and stay out of the totals.
// Pure function: shared with the tests.
function parseForcesCsv(textData) {
    const lines = String(textData || '').trim().split(/\r?\n/);
    const headerIdx = lines.findIndex(l => l.startsWith('Material,'));
    if (headerIdx === -1) return null;
    const headers = lines[headerIdx].split(',');
    const col = test => headers.findIndex(h => h && test(h.trim()));
    const materialIdx = col(h => h === 'Material');
    const rgbRIdx = col(h => h.includes('RGB_R')), rgbGIdx = col(h => h.includes('RGB_G')), rgbBIdx = col(h => h.includes('RGB_B'));
    const forceXIdx = col(h => h.includes('Force_X')), forceYIdx = col(h => h.startsWith('Force_Y'));
    const torqueOriginIdx = col(h => h.includes('Torque_Origin'));
    const energyIdx = col(h => h.includes('Magnetic_Energy'));
    // Fallback: old format (Torque only)
    const torqueIdx = torqueOriginIdx !== -1 ? torqueOriginIdx : col(h => h.includes('Torque'));
    if (forceXIdx === -1 || forceYIdx === -1 || torqueIdx === -1) return null;
    const materials = [];
    const total = { force_x: 0, force_y: 0, torque: 0 };
    let systemTotalEnergy = 0;
    for (let i = headerIdx + 1; i < lines.length; i++) {
        const line = lines[i].trim();
        if (line.startsWith('#') || line.length === 0) continue;
        const values = line.split(',');
        if (values.length <= Math.max(forceXIdx, forceYIdx, torqueIdx)) continue;
        const name = materialIdx !== -1 ? values[materialIdx].trim() : `Material_${materials.length}`;
        if (name === '_SYSTEM_TOTAL') {
            systemTotalEnergy = energyIdx !== -1 ? (parseFloat(values[energyIdx]) || 0) : 0;
            continue;
        }
        const int = idx => idx !== -1 ? parseInt(values[idx]) || 0 : 0;
        const row = {
            name,
            color: `rgb(${int(rgbRIdx)}, ${int(rgbGIdx)}, ${int(rgbBIdx)})`,
            force_x: parseFloat(values[forceXIdx]) || 0,
            force_y: parseFloat(values[forceYIdx]) || 0,
            torque: parseFloat(values[torqueIdx]) || 0,
            energy: energyIdx !== -1 ? (parseFloat(values[energyIdx]) || 0) : 0,
            group: name.startsWith('_GROUP:')
        };
        materials.push(row);
        if (name.startsWith('_')) continue;
        total.force_x += row.force_x;
        total.force_y += row.force_y;
        total.torque += row.torque;
    }
    return { total, materials, system_total_energy: systemTotalEnergy };
}

// Legend label and line style of a Forces row: a _GROUP row is drawn dashed
// as "a+b (group)".
export function forceRowStyle(name) {
    if (String(name).startsWith('_GROUP:')) return { label: `${name.slice(7)} (group)`, dash: 'dash' };
    return { label: name, dash: 'solid' };
}

export async function loadForceData(step, providedResultPath = null, signal = null) {
    const resultPath = providedResultPath || getCurrentResultPath();
    if (!resultPath) return null;

    try {
        const response = await fetch(
            `/api/load-csv-raw?result=${encodeURIComponent(resultPath)}&file=Forces/step_${String(step).padStart(4, '0')}.csv`,
            signal ? { signal } : undefined
        );

        if (!response.ok) {
            console.warn(`Forces data not found for step ${step}`);
            return null;
        }

        const textData = await response.text();

        if (!textData || textData.trim().length === 0) {
            console.warn(`Empty forces data for step ${step}`);
            return null;
        }
        const parsed = parseForcesCsv(textData);
        if (!parsed) console.error(`Forces file for step ${step} has no header or force columns`);
        else if (parsed.materials.length === 0) console.log(`No valid data rows found in forces file for step ${step}`);
        return parsed;
    } catch (error) {
        if (error && error.name === 'AbortError') throw error;
        console.error(`Force data load error for step ${step}:`, error);
        return null;
    }
}

export async function renderForceXTime(containerId, step, renderContext = null) {
    const container = document.getElementById(containerId);
    if (!container) return;
    renderContext = ensureDashboardRenderContext(containerId, step, renderContext);
    const resultPath = renderContext.resultPath;
    const totalSteps = AppState.totalSteps;
    try {
        // Load all steps data
        const allStepsData = [];
        let hasData = false;

        for (let i = 0; i < totalSteps; i++) {
            const data = await loadForceData(i + 1, resultPath, renderContext.controller.signal);
            assertRenderContextCurrent(renderContext, container);
            allStepsData.push(data || null);
            if (data) hasData = true;
        }

        if (!hasData) {
            showPlotMessage(container, '<div style="padding: 20px; text-align: center; color: #999;">No Forces data available</div>', renderContext);
            return;
        }

        preparePlotlyContainer(container, renderContext);
        const size = getContainerSize(container);

        // x-axis values: 1..totalSteps array (1-based)
        const xSteps = Array.from({ length: totalSteps }, (_, k) => k + 1);

        // Get list of material names (from first step)
        const materialNames = new Set();
        allStepsData.forEach(data => {
            if (data && data.materials) {
                data.materials.forEach(mat => materialNames.add(mat.name));
            }
        });

        // Create traces per material
        const traces = [];

        // Calculate marker sizes (always return array)
        const getMarkerSizes = (baseSize, highlightSize) => {
            return Array.from({ length: totalSteps }, (_, i) => {
                return (AppState.isAnimating && (i + 1 === renderContext.step)) ? highlightSize : baseSize;
            });
        };

        // Full model multiplier for polar coordinates
        const forceMultiplier = (AppState.isPolarCoordinates && AppState.polarFullModel && AppState.polarFullModelMultiplier > 1)
            ? AppState.polarFullModelMultiplier
            : 1;

        // Trace per material
        materialNames.forEach(matName => {
            const forceData = [];
            let matColor = null;

            for (let i = 0; i < totalSteps; i++) {
                const stepData = allStepsData[i];
                if (stepData && stepData.materials) {
                    const mat = stepData.materials.find(m => m.name === matName);
                    if (mat) {
                        forceData.push(mat.force_x * forceMultiplier);
                        if (!matColor) matColor = mat.color;
                    } else {
                        forceData.push(0);
                    }
                } else {
                    forceData.push(0);
                }
            }

            traces.push({
                x: xSteps,
                y: forceData,
                type: 'scatter',
                mode: 'lines+markers',
                name: forceRowStyle(matName).label,
                line: { color: matColor, width: 2, dash: forceRowStyle(matName).dash },
                marker: { color: matColor, size: getMarkerSizes(6, 14) }
            });
        });

        // Get data range
        const allForces = traces.flatMap(t => t.y);
        const maxForce = Math.max(...allForces.map(Math.abs));
        const yrange = maxForce > 1e-10 ? undefined : [-0.1, 0.1];

        // Legend position: inside plot if traces <= 3, outside otherwise
        const legendConfig = traces.length <= 3
            ? { x: 0.02, y: 0.98, xanchor: 'left', yanchor: 'top' }
            : { x: 1.02, y: 1, xanchor: 'left' };

        const yaxisTitle = forceMultiplier > 1
            ? `Force X [N/m] (×${forceMultiplier})`
            : 'Force X [N/m]';

        // Get plot configuration if available
        const plotId = containerId.replace('container-', '');
        const plotConfig = AppState.plotConfigs[plotId] || {};

        console.log(`renderForceXTime: containerId=${containerId}, plotId=${plotId}, config=`, plotConfig);

        const layout = {
            width: size.width,
            height: size.height,
            margin: { l: 45, r: 10, t: 10, b: 35 },
            xaxis: { title: 'Step', range: [1, totalSteps] },
            yaxis: { title: yaxisTitle, range: yrange },
            showlegend: true,
            legend: legendConfig,
            dragmode: false
        };

        // Apply plot configuration ranges if specified
        if (plotConfig.xRange && plotConfig.xRange !== 'auto') {
            layout.xaxis.range = plotConfig.xRange;
        }
        if (plotConfig.yRange && plotConfig.yRange !== 'auto') {
            layout.yaxis.range = plotConfig.yRange;
        }

        await newPlotForRender(container, traces, layout, { responsive: true, displayModeBar: AppState.showPlotlyModeBar }, renderContext);
    } catch (error) {
        if ((error && error.name === 'AbortError') || !isRenderContextCurrent(renderContext, container)) {
            discardStaleRender(container, renderContext);
            return;
        }
        console.error('Force X time plot error:', error);
        showPlotMessage(container, `<div style="padding: 20px; text-align: center; color: red;">Error: ${error.message}</div>`, renderContext);
    }
}

export async function renderForceYTime(containerId, step, renderContext = null) {
    const container = document.getElementById(containerId);
    if (!container) return;
    renderContext = ensureDashboardRenderContext(containerId, step, renderContext);
    const resultPath = renderContext.resultPath;
    const totalSteps = AppState.totalSteps;
    try {
        // Load all steps data
        const allStepsData = [];
        let hasData = false;

        for (let i = 0; i < totalSteps; i++) {
            const data = await loadForceData(i + 1, resultPath, renderContext.controller.signal);
            assertRenderContextCurrent(renderContext, container);
            allStepsData.push(data || null);
            if (data) hasData = true;
        }

        if (!hasData) {
            showPlotMessage(container, '<div style="padding: 20px; text-align: center; color: #999;">No Forces data available</div>', renderContext);
            return;
        }

        preparePlotlyContainer(container, renderContext);
        const size = getContainerSize(container);

        const xSteps = Array.from({ length: totalSteps }, (_, k) => k + 1);

        const materialNames = new Set();
        allStepsData.forEach(data => {
            if (data && data.materials) {
                data.materials.forEach(mat => materialNames.add(mat.name));
            }
        });

        const traces = [];

        const getMarkerSizes = (baseSize, highlightSize) => {
            return Array.from({ length: totalSteps }, (_, i) => {
                return (AppState.isAnimating && (i + 1 === renderContext.step)) ? highlightSize : baseSize;
            });
        };

        // Full model multiplier for polar coordinates
        const forceMultiplier = (AppState.isPolarCoordinates && AppState.polarFullModel && AppState.polarFullModelMultiplier > 1)
            ? AppState.polarFullModelMultiplier
            : 1;

        materialNames.forEach(matName => {
            const forceData = [];
            let matColor = null;

            for (let i = 0; i < totalSteps; i++) {
                const stepData = allStepsData[i];
                if (stepData && stepData.materials) {
                    const mat = stepData.materials.find(m => m.name === matName);
                    if (mat) {
                        forceData.push(mat.force_y * forceMultiplier);
                        if (!matColor) matColor = mat.color;
                    } else {
                        forceData.push(0);
                    }
                } else {
                    forceData.push(0);
                }
            }

            traces.push({
                x: xSteps,
                y: forceData,
                type: 'scatter',
                mode: 'lines+markers',
                name: forceRowStyle(matName).label,
                line: { color: matColor, width: 2, dash: forceRowStyle(matName).dash },
                marker: { color: matColor, size: getMarkerSizes(6, 14) }
            });
        });

        const allForces = traces.flatMap(t => t.y);
        const maxForce = Math.max(...allForces.map(Math.abs));
        const yrange = maxForce > 1e-10 ? undefined : [-0.1, 0.1];

        // Legend position: inside plot if traces <= 3, outside otherwise
        const legendConfig = traces.length <= 3
            ? { x: 0.02, y: 0.98, xanchor: 'left', yanchor: 'top' }
            : { x: 1.02, y: 1, xanchor: 'left' };

        const yaxisTitle = forceMultiplier > 1
            ? `Force Y [N/m] (×${forceMultiplier})`
            : 'Force Y [N/m]';

        // Get plot configuration if available
        const plotId = containerId.replace('container-', '');
        const plotConfig = AppState.plotConfigs[plotId] || {};

        const layout = {
            width: size.width,
            height: size.height,
            margin: { l: 45, r: 10, t: 10, b: 35 },
            xaxis: { title: 'Step', range: [1, totalSteps] },
            yaxis: { title: yaxisTitle, range: yrange },
            showlegend: true,
            legend: legendConfig,
            dragmode: false
        };

        // Apply plot configuration ranges if specified
        if (plotConfig.xRange && plotConfig.xRange !== 'auto') {
            layout.xaxis.range = plotConfig.xRange;
        }
        if (plotConfig.yRange && plotConfig.yRange !== 'auto') {
            layout.yaxis.range = plotConfig.yRange;
        }

        await newPlotForRender(container, traces, layout, { responsive: true, displayModeBar: AppState.showPlotlyModeBar }, renderContext);
    } catch (error) {
        if ((error && error.name === 'AbortError') || !isRenderContextCurrent(renderContext, container)) {
            discardStaleRender(container, renderContext);
            return;
        }
        console.error('Force Y time plot error:', error);
        showPlotMessage(container, `<div style="padding: 20px; text-align: center; color: red;">Error: ${error.message}</div>`, renderContext);
    }
}

export async function renderTorqueTime(containerId, step, renderContext = null) {
    const container = document.getElementById(containerId);
    if (!container) return;
    renderContext = ensureDashboardRenderContext(containerId, step, renderContext);
    const resultPath = renderContext.resultPath;
    const totalSteps = AppState.totalSteps;
    try {
        // Load all steps data
        const allStepsData = [];
        let hasData = false;

        for (let i = 0; i < totalSteps; i++) {
            const data = await loadForceData(i + 1, resultPath, renderContext.controller.signal);
            assertRenderContextCurrent(renderContext, container);
            allStepsData.push(data || null);
            if (data) hasData = true;
        }

        if (!hasData) {
            showPlotMessage(container, '<div style="padding: 20px; text-align: center; color: #999;">No Forces data available</div>', renderContext);
            return;
        }

        preparePlotlyContainer(container, renderContext);
        const size = getContainerSize(container);

        const xSteps = Array.from({ length: totalSteps }, (_, k) => k + 1);

        const materialNames = new Set();
        allStepsData.forEach(data => {
            if (data && data.materials) {
                data.materials.forEach(mat => materialNames.add(mat.name));
            }
        });

        const traces = [];

        const getMarkerSizes = (baseSize, highlightSize) => {
            return Array.from({ length: totalSteps }, (_, i) => {
                return (AppState.isAnimating && (i + 1 === renderContext.step)) ? highlightSize : baseSize;
            });
        };

        // Full model multiplier for polar coordinates
        const torqueMultiplier = (AppState.isPolarCoordinates && AppState.polarFullModel && AppState.polarFullModelMultiplier > 1)
            ? AppState.polarFullModelMultiplier
            : 1;

        materialNames.forEach(matName => {
            const torqueData = [];
            let matColor = null;

            for (let i = 0; i < totalSteps; i++) {
                const stepData = allStepsData[i];
                if (stepData && stepData.materials) {
                    const mat = stepData.materials.find(m => m.name === matName);
                    if (mat) {
                        torqueData.push(mat.torque * torqueMultiplier);
                        if (!matColor) matColor = mat.color;
                    } else {
                        torqueData.push(0);
                    }
                } else {
                    torqueData.push(0);
                }
            }

            traces.push({
                x: xSteps,
                y: torqueData,
                type: 'scatter',
                mode: 'lines+markers',
                name: forceRowStyle(matName).label,
                line: { color: matColor, width: 2, dash: forceRowStyle(matName).dash },
                marker: { color: matColor, size: getMarkerSizes(6, 14) }
            });
        });

        const allTorques = traces.flatMap(t => t.y);
        const maxTorque = Math.max(...allTorques.map(Math.abs));
        const yrange = maxTorque > 1e-10 ? undefined : [-0.1, 0.1];

        // Legend position: inside plot if traces <= 3, outside otherwise
        const legendConfig = traces.length <= 3
            ? { x: 0.02, y: 0.98, xanchor: 'left', yanchor: 'top' }
            : { x: 1.02, y: 1, xanchor: 'left' };

        const yaxisTitle = torqueMultiplier > 1
            ? `Torque [Nm/m] (×${torqueMultiplier})`
            : 'Torque [Nm/m]';

        // Get plot configuration if available
        const plotId = containerId.replace('container-', '');
        const plotConfig = AppState.plotConfigs[plotId] || {};

        const layout = {
            width: size.width,
            height: size.height,
            margin: { l: 45, r: 10, t: 10, b: 35 },
            xaxis: { title: 'Step', range: [1, totalSteps] },
            yaxis: { title: yaxisTitle, range: yrange },
            showlegend: true,
            legend: legendConfig,
            dragmode: false
        };

        // Apply plot configuration ranges if specified
        if (plotConfig.xRange && plotConfig.xRange !== 'auto') {
            layout.xaxis.range = plotConfig.xRange;
        }
        if (plotConfig.yRange && plotConfig.yRange !== 'auto') {
            layout.yaxis.range = plotConfig.yRange;
        }

        await newPlotForRender(container, traces, layout, { responsive: true, displayModeBar: AppState.showPlotlyModeBar }, renderContext);
    } catch (error) {
        if ((error && error.name === 'AbortError') || !isRenderContextCurrent(renderContext, container)) {
            discardStaleRender(container, renderContext);
            return;
        }
        console.error('Torque time plot error:', error);
        showPlotMessage(container, `<div style="padding: 20px; text-align: center; color: red;">Error: ${error.message}</div>`, renderContext);
    }
}
