// Flux linkage between two picked points.
import { AppState } from '../core/state.js';
import { loadImageDataUrl } from './image-tools.js';
import { getContainerSize } from './plotly-base.js';
import { loadFieldData } from '../results/field-data.js';
import { flipVertical } from '../results/field-math.js';
import { fluxLinkageState } from '../results/probe-state.js';
import {
    discardStaleRender, ensureDashboardRenderContext, isRenderContextCurrent, newPlotForRender,
    preparePlotlyContainer, showPlotMessage,
} from '../results/render-context.js';

export async function renderFluxLinkageInteractive(containerId, step, renderContext = null) {
    const container = document.getElementById(containerId);
    if (!container) return;
    renderContext = ensureDashboardRenderContext(containerId, step, renderContext);

    const resultPath = renderContext.resultPath;
    if (!resultPath) {
        showPlotMessage(container, '<div style="padding: 20px; text-align: center; color: red;">No result selected</div>', renderContext);
        return;
    }
    const analysisConditions = AppState.analysisConditions;

    // Initialize state for this container
    if (!fluxLinkageState[containerId]) {
        fluxLinkageState[containerId] = {
            startPoint: null,
            endPoint: null,
            selectingStart: true,
            fluxValue: null,
            zoomRange: null  // { xRange: [min, max], yRange: [min, max] } - preserved across re-renders
        };
    }

    const state = fluxLinkageState[containerId];

    try {
        // Load Az data
        const azData = await loadFieldData(
            'Az', step, resultPath, renderContext.controller.signal
        );

        if (!azData || azData.length === 0) {
            showPlotMessage(container, '<div style="padding: 20px; text-align: center; color: red;">No data available</div>', renderContext);
            return;
        }

        const dx = analysisConditions?.dx || 0.001;
        const dy = analysisConditions?.dy || 0.001;

        // Flip data for display
        const azFlipped = flipVertical(azData);
        const rows = azFlipped.length;
        const cols = azFlipped[0].length;

        preparePlotlyContainer(container, renderContext);
        const size = getContainerSize(container);

        // Create compact control bar (use panel header for mode toggle)
        const controlBar = document.createElement('div');
        controlBar.style.cssText = 'display: flex; align-items: center; gap: 8px; padding: 4px 8px; background: #f8f8f8; border-bottom: 1px solid #eee; font-size: 13px;';
        controlBar.innerHTML = `
            <span style="color: #666;">Φ = Az(end) - Az(start)</span>
        `;
        container.appendChild(controlBar);

        // Create plot area
        const plotDiv = document.createElement('div');
        plotDiv.id = containerId + '-plot';
        plotDiv.style.cssText = 'width: 100%; height: calc(100% - 28px);';
        container.appendChild(plotDiv);

        // Get input image URL
        const imgUrl = await loadImageDataUrl(
            `/api/get-step-input-image?result=${encodeURIComponent(resultPath)}&step=${step}&t=${Date.now()}`,
            renderContext.controller.signal
        );

        // Create X and Y coordinate arrays
        const xCoords = Array.from({ length: cols }, (_, i) => i * dx * 1000); // mm
        const yCoords = Array.from({ length: rows }, (_, j) => j * dy * 1000); // mm

        const xMax = (cols - 1) * dx * 1000;
        const yMax = (rows - 1) * dy * 1000;

        // Build traces for input image with point overlay
        const traces = [];

        // Add line between points if both selected
        if (state.startPoint && state.endPoint) {
            traces.push({
                x: [state.startPoint.x, state.endPoint.x],
                y: [state.startPoint.y, state.endPoint.y],
                mode: 'lines+markers',
                type: 'scatter',
                line: { color: 'yellow', width: 3 },
                marker: { size: 12, color: ['green', 'red'] },
                showlegend: false
            });
        } else {
            // Add individual markers
            if (state.startPoint) {
                traces.push({
                    x: [state.startPoint.x],
                    y: [state.startPoint.y],
                    mode: 'markers',
                    type: 'scatter',
                    marker: { size: 14, color: 'green', symbol: 'circle', line: { color: 'white', width: 2 } },
                    showlegend: false
                });
            }
        }

        // Calculate flux linkage if both points are set
        let fluxText = '';
        if (state.startPoint && state.endPoint) {
            // Convert mm to pixel indices
            const i0 = Math.round(state.startPoint.x / (dx * 1000));
            const j0 = Math.round(state.startPoint.y / (dy * 1000));
            const i1 = Math.round(state.endPoint.x / (dx * 1000));
            const j1 = Math.round(state.endPoint.y / (dy * 1000));

            // Clamp to valid range
            const i0c = Math.max(0, Math.min(cols - 1, i0));
            const j0c = Math.max(0, Math.min(rows - 1, j0));
            const i1c = Math.max(0, Math.min(cols - 1, i1));
            const j1c = Math.max(0, Math.min(rows - 1, j1));

            const azStart = azFlipped[j0c][i0c];
            const azEnd = azFlipped[j1c][i1c];
            const fluxLinkage = azEnd - azStart;

            state.fluxValue = fluxLinkage;

            fluxText = `Φ = ${fluxLinkage.toExponential(4)} Wb/m`;
        }

        // Status text (use Move mode in panel header to click)
        let statusText = '';
        let statusColor = '#666';
        if (state.startPoint && state.endPoint) {
            statusText = fluxText;
            statusColor = '#333';
        } else {
            statusText = state.selectingStart ? 'Move mode: click START' : 'Move mode: click END';
            statusColor = state.selectingStart ? 'green' : 'red';
        }

        // Use saved zoom range if available, otherwise use full range
        const xRangeToUse = state.zoomRange?.xRange || [0, xMax];
        const yRangeToUse = state.zoomRange?.yRange || [0, yMax];

        const layout = {
            width: size.width,
            height: size.height - 32,
            margin: { l: 50, r: 20, t: 30, b: 50 },
            title: {
                text: statusText,
                font: { size: 12, color: statusColor }
            },
            xaxis: { title: 'X [mm]', range: xRangeToUse },
            yaxis: { title: 'Y [mm]', range: yRangeToUse },
            showlegend: false,
            images: [{
                source: imgUrl,
                xref: 'x', yref: 'y',
                x: 0, y: yMax,
                sizex: xMax, sizey: yMax,
                sizing: 'stretch',
                opacity: 1.0,
                layer: 'below'
            }],
            dragmode: false,  // Default to move/click mode for point selection
            annotations: state.startPoint && state.endPoint ? [
                {
                    x: (state.startPoint.x + state.endPoint.x) / 2,
                    y: (state.startPoint.y + state.endPoint.y) / 2 + (yMax * 0.03),
                    text: fluxText,
                    showarrow: false,
                    font: { size: 14, color: 'white' },
                    bgcolor: 'rgba(0,0,0,0.7)',
                    borderpad: 4
                }
            ] : []
        };

        await newPlotForRender(plotDiv, traces, layout, { responsive: true, displayModeBar: false }, renderContext);

        // Store reference in main container for panel header toggle
        container._fluxLinkagePlotDiv = plotDiv;

        // Setup click handler using DOM event (works at any zoom level)
        // Remove existing handler if any
        if (plotDiv._clickHandler) {
            plotDiv.removeEventListener('click', plotDiv._clickHandler);
        }
        plotDiv._clickHandler = (evt) => {
            // Check if in move mode (dragmode: false)
            const currentDragmode = plotDiv.layout?.dragmode;
            if (currentDragmode && currentDragmode !== false) {
                return;  // Don't handle clicks in zoom/pan mode
            }

            // Get plot area bounding box
            const plotArea = plotDiv.querySelector('.nsewdrag');
            if (!plotArea) return;

            const rect = plotArea.getBoundingClientRect();
            const mouseX = evt.clientX - rect.left;
            const mouseY = evt.clientY - rect.top;

            // Check if click is within plot area
            if (mouseX < 0 || mouseX > rect.width || mouseY < 0 || mouseY > rect.height) {
                return;
            }

            // Convert pixel coordinates to data coordinates using current axis ranges
            const xaxis = plotDiv._fullLayout?.xaxis;
            const yaxis = plotDiv._fullLayout?.yaxis;
            if (!xaxis || !yaxis) return;

            const xRange = xaxis.range;
            const yRange = yaxis.range;

            const clickedX = xRange[0] + (mouseX / rect.width) * (xRange[1] - xRange[0]);
            const clickedY = yRange[1] - (mouseY / rect.height) * (yRange[1] - yRange[0]);  // Y is inverted

            // Save current zoom range before re-rendering
            state.zoomRange = {
                xRange: [...xRange],
                yRange: [...yRange]
            };

            if (state.selectingStart) {
                state.startPoint = { x: clickedX, y: clickedY };
                state.selectingStart = false;
                state.endPoint = null;
                state.fluxValue = null;
            } else {
                state.endPoint = { x: clickedX, y: clickedY };
                state.selectingStart = true;
            }

            // Re-render to update
            void renderFluxLinkageInteractive(containerId, AppState.currentStep).catch(error => {
                if (!error || error.name !== 'AbortError') console.error('Flux linkage re-render error:', error);
            });
        };
        plotDiv.addEventListener('click', plotDiv._clickHandler);

    } catch (error) {
        if ((error && error.name === 'AbortError') || !isRenderContextCurrent(renderContext, container)) {
            discardStaleRender(container, renderContext);
            return;
        }
        console.error('Flux linkage interactive error:', error);
        showPlotMessage(container, '<div style="padding: 20px; text-align: center; color: red;">Error loading data</div>', renderContext);
    }
}
