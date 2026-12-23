// Field along a line.
import { AppState } from '../core/state.js';
import { getCoarseningMaskArray } from './coarsening-mask.js';
import { loadImageDataUrl } from './image-tools.js';
import { getContainerSize } from './plotly-base.js';
import { loadFieldData } from '../results/field-data.js';
import { calculateMagneticField, flipVertical } from '../results/field-math.js';
import { lineProfileState } from '../results/probe-state.js';
import {
    discardStaleRender, ensureDashboardRenderContext, isRenderContextCurrent, newPlotForRender,
    preparePlotlyContainer, showPlotMessage,
} from '../results/render-context.js';

export async function renderLineProfile(containerId, step, renderContext = null) {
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
    if (!lineProfileState[containerId]) {
        lineProfileState[containerId] = {
            startPoint: null,
            endPoint: null,
            selectingStart: true,
            displayField: 'az',  // 'az', 'mu', 'bn', 'bt', 'hn', 'ht'
            zoomRange: null  // { xRange: [min, max], yRange: [min, max] } - preserved across re-renders
        };
    }

    const state = lineProfileState[containerId];

    try {
        // Load Az and Mu data
        const azData = await loadFieldData(
            'Az', step, resultPath, renderContext.controller.signal
        );
        const muData = await loadFieldData(
            'Mu', step, resultPath, renderContext.controller.signal
        );

        if (!azData || azData.length === 0) {
            showPlotMessage(container, '<div style="padding: 20px; text-align: center; color: red;">No data available</div>', renderContext);
            return;
        }

        const dx = analysisConditions?.dx || 0.001;
        const dy = analysisConditions?.dy || 0.001;

        // Flip data for display (analysis y-up to image y-down)
        const azFlipped = flipVertical(azData);
        const muFlipped = flipVertical(muData);

        // Load coarsening mask for coarsening-aware B/H computation
        const maskResult = await getCoarseningMaskArray(
            resultPath,
            step,
            renderContext.controller.signal
        ).catch(error => {
            if ((error && error.name === 'AbortError') ||
                error?.code === 'FIELD_MEMORY_BUDGET') throw error;
            return null;
        });
        const activeMask = maskResult ? maskResult.mask : null;

        const { Bx, By, B, Hx, Hy, H } = calculateMagneticField(
            azFlipped, muFlipped, dx, dy, activeMask, renderContext.analysisConditions
        );

        const rows = azFlipped.length;
        const cols = azFlipped[0].length;

        preparePlotlyContainer(container, renderContext);
        const size = getContainerSize(container);

        // Create compact control bar (use panel header for mode toggle)
        const controlBar = document.createElement('div');
        controlBar.style.cssText = 'display: flex; align-items: center; gap: 8px; padding: 4px 8px; background: #f8f8f8; border-bottom: 1px solid #eee; font-size: 11px;';
        controlBar.innerHTML = `
            <span style="color: #666;">Display:</span>
            <select id="${containerId}-field-select" style="padding: 2px 4px; font-size: 11px; border: 1px solid #ccc; border-radius: 3px;" onchange="setLineProfileField('${containerId}', this.value)">
                <option value="az" ${state.displayField === 'az' ? 'selected' : ''}>Az [Wb/m]</option>
                <option value="mu" ${state.displayField === 'mu' ? 'selected' : ''}>μ [H/m]</option>
                <option value="bn" ${state.displayField === 'bn' ? 'selected' : ''}>Bn [T]</option>
                <option value="bt" ${state.displayField === 'bt' ? 'selected' : ''}>Bt [T]</option>
                <option value="hn" ${state.displayField === 'hn' ? 'selected' : ''}>Hn [A/m]</option>
                <option value="ht" ${state.displayField === 'ht' ? 'selected' : ''}>Ht [A/m]</option>
            </select>
        `;
        container.appendChild(controlBar);

        // Create main content area
        const contentArea = document.createElement('div');
        contentArea.style.cssText = 'display: flex; height: calc(100% - 28px);';

        // Create two subplots: input image (left) and profile (right)
        const imageDiv = document.createElement('div');
        imageDiv.id = containerId + '-image';
        imageDiv.style.cssText = 'width: 50%; height: 100%;';

        const profileDiv = document.createElement('div');
        profileDiv.id = containerId + '-profile';
        profileDiv.style.cssText = 'width: 50%; height: 100%;';

        contentArea.appendChild(imageDiv);
        contentArea.appendChild(profileDiv);
        container.appendChild(contentArea);

        // Get input image URL
        const imgUrl = await loadImageDataUrl(
            `/api/get-step-input-image?result=${encodeURIComponent(resultPath)}&step=${step}&t=${Date.now()}`,
            renderContext.controller.signal
        );

        // Create X and Y coordinate arrays
        const xCoords = Array.from({ length: cols }, (_, i) => i * dx * 1000); // mm
        const yCoords = Array.from({ length: rows }, (_, j) => j * dy * 1000); // mm

        // Build traces for input image with line overlay
        const traces = [];

        // Add line trace if both points are selected
        if (state.startPoint && state.endPoint) {
            traces.push({
                x: [state.startPoint.x, state.endPoint.x],
                y: [state.startPoint.y, state.endPoint.y],
                mode: 'lines+markers',
                type: 'scatter',
                line: { color: 'lime', width: 3 },
                marker: { size: 10, color: ['green', 'red'] },
                name: 'Profile Line',
                showlegend: false
            });
        }

        // Add markers for selected points
        if (state.startPoint && !state.endPoint) {
            traces.push({
                x: [state.startPoint.x],
                y: [state.startPoint.y],
                mode: 'markers',
                type: 'scatter',
                marker: { size: 14, color: 'green', symbol: 'circle', line: { color: 'white', width: 2 } },
                showlegend: false
            });
        }

        const xMax = (cols - 1) * dx * 1000;
        const yMax = (rows - 1) * dy * 1000;

        // Status text for point selection (use Move mode in panel header to click)
        const statusText = state.selectingStart ? 'Move mode: click START' : 'Move mode: click END';
        const statusColor = state.selectingStart ? 'green' : 'red';

        // Use saved zoom range if available, otherwise use full range
        const xRangeToUse = state.zoomRange?.xRange || [0, xMax];
        const yRangeToUse = state.zoomRange?.yRange || [0, yMax];

        const imageLayout = {
            width: (size.width / 2) - 5,
            height: size.height - 30,
            margin: { l: 50, r: 10, t: 25, b: 40 },
            title: { text: statusText, font: { size: 10, color: statusColor } },
            xaxis: { title: 'X [mm]', range: xRangeToUse },
            yaxis: { title: 'Y [mm]', range: yRangeToUse },
            images: [{
                source: imgUrl,
                xref: 'x', yref: 'y',
                x: 0, y: yMax,
                sizex: xMax, sizey: yMax,
                sizing: 'stretch',
                opacity: 1.0,
                layer: 'below'
            }],
            dragmode: false  // Default to move/click mode for point selection
        };

        await newPlotForRender(imageDiv, traces, imageLayout, { responsive: true, displayModeBar: false }, renderContext);

        // Store reference in main container for panel header toggle
        container._lineProfileImageDiv = imageDiv;

        // Setup click handler using DOM event (works at any zoom level)
        // Remove existing handler if any
        if (imageDiv._clickHandler) {
            imageDiv.removeEventListener('click', imageDiv._clickHandler);
        }
        imageDiv._clickHandler = (evt) => {
            // Check if in move mode (dragmode: false)
            const currentDragmode = imageDiv.layout?.dragmode;
            if (currentDragmode && currentDragmode !== false) {
                return;  // Don't handle clicks in zoom/pan mode
            }

            // Get plot area bounding box
            const plotArea = imageDiv.querySelector('.nsewdrag');
            if (!plotArea) return;

            const rect = plotArea.getBoundingClientRect();
            const mouseX = evt.clientX - rect.left;
            const mouseY = evt.clientY - rect.top;

            // Check if click is within plot area
            if (mouseX < 0 || mouseX > rect.width || mouseY < 0 || mouseY > rect.height) {
                return;
            }

            // Convert pixel coordinates to data coordinates using current axis ranges
            const xaxis = imageDiv._fullLayout?.xaxis;
            const yaxis = imageDiv._fullLayout?.yaxis;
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
            } else {
                state.endPoint = { x: clickedX, y: clickedY };
                state.selectingStart = true;
            }

            void renderLineProfile(containerId, AppState.currentStep).catch(error => {
                if (!error || error.name !== 'AbortError') console.error('Line profile re-render error:', error);
            });
        };
        imageDiv.addEventListener('click', imageDiv._clickHandler);

        // Profile plot
        if (state.startPoint && state.endPoint) {
            // Calculate line direction for normal/tangent decomposition
            const lineVecX = state.endPoint.x - state.startPoint.x;
            const lineVecY = state.endPoint.y - state.startPoint.y;
            const lineLen = Math.sqrt(lineVecX * lineVecX + lineVecY * lineVecY);
            const tangentX = lineVecX / lineLen;  // Tangent unit vector
            const tangentY = lineVecY / lineLen;
            const normalX = -tangentY;  // Normal unit vector (perpendicular)
            const normalY = tangentX;

            // Extract profile data with vector decomposition
            const profileData = extractLineProfileEnhanced(
                state.startPoint, state.endPoint,
                azFlipped, muFlipped, Bx, By, Hx, Hy,
                normalX, normalY, tangentX, tangentY,
                dx, dy
            );

            // Select which data to display based on dropdown
            let yData, yLabel, yColor;
            switch (state.displayField) {
                case 'az':
                    yData = profileData.az;
                    yLabel = 'Az [Wb/m]';
                    yColor = '#1f77b4';
                    break;
                case 'mu':
                    yData = profileData.mu;
                    yLabel = 'μ [H/m]';
                    yColor = '#ff7f0e';
                    break;
                case 'bn':
                    yData = profileData.bn;
                    yLabel = 'Bn (normal) [T]';
                    yColor = '#2ca02c';
                    break;
                case 'bt':
                    yData = profileData.bt;
                    yLabel = 'Bt (tangent) [T]';
                    yColor = '#d62728';
                    break;
                case 'hn':
                    yData = profileData.hn;
                    yLabel = 'Hn (normal) [A/m]';
                    yColor = '#9467bd';
                    break;
                case 'ht':
                    yData = profileData.ht;
                    yLabel = 'Ht (tangent) [A/m]';
                    yColor = '#8c564b';
                    break;
                default:
                    yData = profileData.az;
                    yLabel = 'Az [Wb/m]';
                    yColor = '#1f77b4';
            }

            const profileTraces = [{
                x: profileData.distance,
                y: yData,
                name: yLabel,
                type: 'scatter',
                mode: 'lines',
                line: { color: yColor, width: 2 }
            }];

            const profileLayout = {
                width: (size.width / 2) - 5,
                height: size.height - 40,
                margin: { l: 60, r: 20, t: 30, b: 40 },
                title: { text: 'Line Profile', font: { size: 11 } },
                xaxis: { title: 'Distance [mm]' },
                yaxis: { title: yLabel },
                showlegend: false
            };

            await newPlotForRender(profileDiv, profileTraces, profileLayout, { responsive: true, displayModeBar: false }, renderContext);
        } else {
            // Show instructions
            profileDiv.innerHTML = `
                <div style="padding: 20px; text-align: center; color: #666; height: 100%; display: flex; flex-direction: column; justify-content: center;">
                    <p><strong>Line Profile</strong></p>
                    <p style="font-size: 0.85em; margin-top: 10px;">1. Set mode to "Select"</p>
                    <p style="font-size: 0.85em;">2. Click on image to set START point (green)</p>
                    <p style="font-size: 0.85em;">3. Click again to set END point (red)</p>
                    <p style="font-size: 0.85em; margin-top: 15px;">Choose field from dropdown:</p>
                    <p style="font-size: 0.8em; color: #888;">Az, μ, Bn/Bt (B normal/tangent), Hn/Ht (H normal/tangent)</p>
                </div>
            `;
        }
    } catch (error) {
        if ((error && error.name === 'AbortError') || !isRenderContextCurrent(renderContext, container)) {
            discardStaleRender(container, renderContext);
            return;
        }
        console.error('Line profile error:', error);
        showPlotMessage(container, '<div style="padding: 20px; text-align: center; color: red;">Error loading data</div>', renderContext);
    }
}

// Line profile control functions
export function setLineProfileField(containerId, field) {
    if (lineProfileState[containerId]) {
        lineProfileState[containerId].displayField = field;
        void renderLineProfile(containerId, AppState.currentStep).catch(error => {
            if (!error || error.name !== 'AbortError') console.error('Line profile field update error:', error);
        });
    }
}

// Helper: Extract field values along a line with vector decomposition
function extractLineProfileEnhanced(start, end, azData, muData, Bx, By, Hx, Hy, normalX, normalY, tangentX, tangentY, dx, dy) {
    const result = { distance: [], az: [], mu: [], bn: [], bt: [], hn: [], ht: [] };

    const rows = azData.length;
    const cols = azData[0].length;

    // Convert mm to pixel indices
    const x0 = Math.round(start.x / (dx * 1000));
    const y0 = Math.round(start.y / (dy * 1000));
    const x1 = Math.round(end.x / (dx * 1000));
    const y1 = Math.round(end.y / (dy * 1000));

    // Bresenham's line algorithm
    const points = [];
    let x = x0, y = y0;
    const dx_line = Math.abs(x1 - x0);
    const dy_line = Math.abs(y1 - y0);
    const sx = x0 < x1 ? 1 : -1;
    const sy = y0 < y1 ? 1 : -1;
    let err = dx_line - dy_line;

    while (true) {
        if (x >= 0 && x < cols && y >= 0 && y < rows) {
            points.push({ x, y });
        }

        if (x === x1 && y === y1) break;

        const e2 = 2 * err;
        if (e2 > -dy_line) {
            err -= dy_line;
            x += sx;
        }
        if (e2 < dx_line) {
            err += dx_line;
            y += sy;
        }
    }

    // Extract values at each point
    let cumDist = 0;
    for (let i = 0; i < points.length; i++) {
        const pt = points[i];

        if (i > 0) {
            const prev = points[i - 1];
            const ddx = (pt.x - prev.x) * dx * 1000;
            const ddy = (pt.y - prev.y) * dy * 1000;
            cumDist += Math.sqrt(ddx * ddx + ddy * ddy);
        }

        result.distance.push(cumDist);
        result.az.push(azData[pt.y][pt.x]);
        result.mu.push(muData[pt.y][pt.x]);

        // Get B and H components at this point
        const bx = Bx[pt.y] ? Bx[pt.y][pt.x] || 0 : 0;
        const by = By[pt.y] ? By[pt.y][pt.x] || 0 : 0;
        const hx = Hx[pt.y] ? Hx[pt.y][pt.x] || 0 : 0;
        const hy = Hy[pt.y] ? Hy[pt.y][pt.x] || 0 : 0;

        // Decompose into normal and tangent components
        // Normal: projection onto normal vector
        // Tangent: projection onto tangent vector
        result.bn.push(bx * normalX + by * normalY);
        result.bt.push(bx * tangentX + by * tangentY);
        result.hn.push(hx * normalX + hy * normalY);
        result.ht.push(hx * tangentX + hy * tangentY);
    }

    return result;
}
