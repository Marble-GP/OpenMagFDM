// Energy and virtual work timelines.
import { AppState } from '../core/state.js';
import { forceRowStyle, loadForceData } from './forces.js';
import { getContainerSize } from './plotly-base.js';
import {
    assertRenderContextCurrent, discardStaleRender, ensureDashboardRenderContext,
    isRenderContextCurrent, newPlotForRender, preparePlotlyContainer, showPlotMessage,
} from '../results/render-context.js';

export async function renderEnergyTime(containerId, step, renderContext = null) {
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
            showPlotMessage(container, '<div style="padding: 20px; text-align: center; color: #999;">No Energy data available</div>', renderContext);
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

        // Full model multiplier for polar coordinates (energy is also multiplied for full model)
        const energyMultiplier = (AppState.isPolarCoordinates && AppState.polarFullModel && AppState.polarFullModelMultiplier > 1)
            ? AppState.polarFullModelMultiplier
            : 1;

        // Per-material energy traces
        materialNames.forEach(matName => {
            const energyData = [];
            let matColor = null;

            for (let i = 0; i < totalSteps; i++) {
                const stepData = allStepsData[i];
                if (stepData && stepData.materials) {
                    const mat = stepData.materials.find(m => m.name === matName);
                    if (mat) {
                        energyData.push(mat.energy);
                        if (!matColor) matColor = mat.color;
                    } else {
                        energyData.push(0);
                    }
                } else {
                    energyData.push(0);
                }
            }

            traces.push({
                x: xSteps,
                y: energyData,
                type: 'scatter',
                mode: 'lines+markers',
                name: forceRowStyle(matName).label,
                line: { color: matColor, width: 2, dash: forceRowStyle(matName).dash },
                marker: { color: matColor, size: getMarkerSizes(6, 14) }
            });
        });

        // Add system total energy as black line
        const systemEnergyData = [];
        let hasSystemEnergy = false;
        for (let i = 0; i < totalSteps; i++) {
            const stepData = allStepsData[i];
            if (stepData && stepData.system_total_energy !== undefined) {
                systemEnergyData.push(stepData.system_total_energy * energyMultiplier);
                hasSystemEnergy = true;
            } else {
                systemEnergyData.push(0);
            }
        }

        if (hasSystemEnergy) {
            traces.push({
                x: xSteps,
                y: systemEnergyData,
                type: 'scatter',
                mode: 'lines+markers',
                name: 'System Total',
                line: { color: '#000000', width: 2 },
                marker: { color: '#000000', size: getMarkerSizes(6, 14) }
            });
        }

        // Legend position: inside plot if traces <= 3, outside otherwise
        const legendConfig = traces.length <= 3
            ? { x: 0.02, y: 0.98, xanchor: 'left', yanchor: 'top' }
            : { x: 1.02, y: 1, xanchor: 'left' };

        await newPlotForRender(container, traces, {
            width: size.width,
            height: size.height,
            margin: { l: 45, r: 10, t: 10, b: 35 },
            xaxis: { title: 'Step', range: [1, totalSteps] },
            yaxis: { title: 'Energy [J/m]' },
            showlegend: true,
            legend: legendConfig,
            dragmode: false
        }, { responsive: true, displayModeBar: AppState.showPlotlyModeBar }, renderContext);
    } catch (error) {
        if ((error && error.name === 'AbortError') || !isRenderContextCurrent(renderContext, container)) {
            discardStaleRender(container, renderContext);
            return;
        }
        console.error('Energy time plot error:', error);
        showPlotMessage(container, `<div style="padding: 20px; text-align: center; color: red;">Error: ${error.message}</div>`, renderContext);
    }
}

export async function renderVirtualWork(containerId, step, renderContext = null) {
    const container = document.getElementById(containerId);
    if (!container) return;
    renderContext = ensureDashboardRenderContext(containerId, step, renderContext);
    const resultPath = renderContext.resultPath;
    const totalSteps = AppState.totalSteps;
    const analysisConditions = AppState.analysisConditions;
    try {
        // Load all steps data
        const allStepsData = [];
        let hasData = false;

        for (let i = 0; i < totalSteps; i++) {
            const data = await loadForceData(i + 1, resultPath, renderContext.controller.signal);
            assertRenderContextCurrent(renderContext, container);
            allStepsData.push(data || null);
            if (data && data.system_total_energy !== undefined) hasData = true;
        }

        if (!hasData) {
            showPlotMessage(container, '<div style="padding: 20px; text-align: center; color: #999;">No System Energy data available</div>', renderContext);
            return;
        }

        preparePlotlyContainer(container, renderContext);
        const size = getContainerSize(container);

        const xSteps = Array.from({ length: totalSteps }, (_, k) => k + 1);

        // Full model multiplier for polar coordinates
        const energyMultiplier = (AppState.isPolarCoordinates && AppState.polarFullModel && AppState.polarFullModelMultiplier > 1)
            ? AppState.polarFullModelMultiplier
            : 1;

        // Extract system total energy for each step
        const energyData = [];
        for (let i = 0; i < totalSteps; i++) {
            const stepData = allStepsData[i];
            if (stepData && stepData.system_total_energy !== undefined) {
                energyData.push(stepData.system_total_energy * energyMultiplier);
            } else {
                energyData.push(0);
            }
        }

        // Determine displacement per step and units based on coordinate system and slide direction
        let displacementPerStep = 1;  // default
        let yAxisTitle = '+dW/dx [N/m]';
        let isAngular = false;

        if (analysisConditions) {
            const transient = analysisConditions.transient;
            const slidePixelsPerStep = transient?.slide_pixels_per_step || 1;
            const slideDirection = transient?.slide_direction || 'horizontal';
            const coordSystem = analysisConditions.coordinate_system || 'cartesian';

            if (coordSystem === 'polar') {
                const polar = analysisConditions.polar;
                const rOrientation = polar?.r_orientation || 'horizontal';
                const dr = analysisConditions.dr || 0.001;
                const dtheta = analysisConditions.dtheta || 0.01;

                // Determine if sliding is in theta direction (angular) or r direction (radial)
                // r_orientation = 'horizontal': r along x-axis, theta along y-axis
                //   slide_direction = 'vertical' → theta direction → torque
                //   slide_direction = 'horizontal' → r direction → force
                // r_orientation = 'vertical': r along y-axis, theta along x-axis
                //   slide_direction = 'vertical' → r direction → force
                //   slide_direction = 'horizontal' → theta direction → torque

                if ((rOrientation === 'horizontal' && slideDirection === 'vertical') ||
                    (rOrientation === 'vertical' && slideDirection === 'horizontal')) {
                    // Theta direction sliding → torque
                    displacementPerStep = slidePixelsPerStep * dtheta;  // [rad]
                    yAxisTitle = '+dW/dθ (Torque) [N·m/m]';
                    isAngular = true;
                } else {
                    // R direction sliding → force
                    displacementPerStep = slidePixelsPerStep * dr;  // [m]
                    yAxisTitle = '+dW/dr [N/m]';
                }
            } else {
                // Cartesian coordinates
                const dx = analysisConditions.dx || 0.001;
                const dy = analysisConditions.dy || 0.001;

                if (slideDirection === 'horizontal') {
                    displacementPerStep = slidePixelsPerStep * dx;  // [m]
                    yAxisTitle = '+dW/dx [N/m]';
                } else {
                    displacementPerStep = slidePixelsPerStep * dy;  // [m]
                    yAxisTitle = '+dW/dy [N/m]';
                }
            }
        }

        // Calculate virtual work: F = +dW/dx for constant-current systems (Jz specified)
        // Note: For constant-flux systems, F = -dW/dx. OpenMagFDM uses constant current.
        const virtualWorkData = [];
        for (let i = 0; i < totalSteps; i++) {
            if (i === 0) {
                // Forward difference for first point
                if (totalSteps > 1) {
                    const dW = energyData[1] - energyData[0];
                    virtualWorkData.push(dW / displacementPerStep);
                } else {
                    virtualWorkData.push(0);
                }
            } else if (i === totalSteps - 1) {
                // Backward difference for last point
                const dW = energyData[i] - energyData[i - 1];
                virtualWorkData.push(dW / displacementPerStep);
            } else {
                // Central difference for interior points
                const dW = energyData[i + 1] - energyData[i - 1];
                virtualWorkData.push(dW / (2 * displacementPerStep));
            }
        }

        const getMarkerSizes = (baseSize, highlightSize) => {
            return Array.from({ length: totalSteps }, (_, i) => {
                return (AppState.isAnimating && (i + 1 === renderContext.step)) ? highlightSize : baseSize;
            });
        };

        const traces = [{
            x: xSteps,
            y: virtualWorkData,
            type: 'scatter',
            mode: 'lines+markers',
            name: 'Virtual Work',
            line: { color: '#d62728', width: 2 },
            marker: { color: '#d62728', size: getMarkerSizes(6, 14) }
        }];

        await newPlotForRender(container, traces, {
            width: size.width,
            height: size.height,
            margin: { l: 55, r: 10, t: 10, b: 35 },
            xaxis: { title: 'Step', range: [1, totalSteps] },
            yaxis: { title: yAxisTitle },
            showlegend: false,
            dragmode: false
        }, { responsive: true, displayModeBar: AppState.showPlotlyModeBar }, renderContext);
    } catch (error) {
        if ((error && error.name === 'AbortError') || !isRenderContextCurrent(renderContext, container)) {
            discardStaleRender(container, renderContext);
            return;
        }
        console.error('Virtual work plot error:', error);
        showPlotMessage(container, `<div style="padding: 20px; text-align: center; color: red;">Error: ${error.message}</div>`, renderContext);
    }
}
