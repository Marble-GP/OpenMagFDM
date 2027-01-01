// Field along a line.
import { AppState } from '../core/state.js';
import { axisRange, cellAt, gridAxes } from './axes.js';
import { getCoarseningMaskArray } from './coarsening-mask.js';
import { inputPicture } from './images.js';
import { getContainerSize, tileDragmode, trackZoomRange } from './plotly-base.js';
import { loadFieldData } from '../results/field-data.js';
import { calculateMagneticField, flipVertical } from '../results/field-math.js';
import { keepForAxes, lineProfileState } from '../results/probe-state.js';
import {
    discardStaleRender, ensureDashboardRenderContext, isRenderContextCurrent, newPlotForRender,
    preparePlotlyContainer, showPlotMessage,
} from '../results/render-context.js';

// What the plot can show along the line. In a polar grid a line is no straight one: there the parts of B and H are
// those along r and θ, otherwise those across the line and along it.
const quantities = polar => ({
    az: ['Az [Wb/m]', '#1f77b4'], mu: ['μ [H/m]', '#ff7f0e'],
    bn: [polar ? 'Br [T]' : 'Bn [T]', '#2ca02c'], bt: [polar ? 'Bθ [T]' : 'Bt [T]', '#d62728'],
    hn: [polar ? 'Hr [A/m]' : 'Hn [A/m]', '#9467bd'], ht: [polar ? 'Hθ [A/m]' : 'Ht [A/m]', '#8c564b']
});

export async function renderLineProfile(containerId, step, renderContext = null) {
    const container = document.getElementById(containerId);
    if (!container) return;
    renderContext = ensureDashboardRenderContext(containerId, step, renderContext);

    const resultPath = renderContext.resultPath;
    if (!resultPath) {
        showPlotMessage(container, '<p class="plot-message" data-state="error">No result selected</p>', renderContext);
        return;
    }
    const { analysisConditions } = renderContext, polar = analysisConditions?.coordinate_system === 'polar', shown = quantities(polar);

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
            showPlotMessage(container, '<p class="plot-message" data-state="error">No data available</p>', renderContext);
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

        const axes = gridAxes(analysisConditions, azFlipped.length, azFlipped[0].length);
        keepForAxes(state, axes);

        preparePlotlyContainer(container, renderContext);
        const size = getContainerSize(container);

        // Create compact control bar (use panel header for mode toggle)
        const controlBar = document.createElement('div');
        controlBar.className = 'plot-bar';
        controlBar.innerHTML = `
            <select id="${containerId}-field-select" aria-label="Quantity along the line" onchange="setLineProfileField('${containerId}', this.value)">
                ${Object.entries(shown).map(([key, [label]]) => `<option value="${key}" ${state.displayField === key ? 'selected' : ''}>${label}</option>`).join('')}
            </select>
        `;
        container.appendChild(controlBar);

        // Create main content area
        const contentArea = document.createElement('div');
        contentArea.style.cssText = 'display: flex; height: calc(100% - 32px);';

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

        const pictures = await inputPicture(resultPath, step, axes, renderContext);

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

        const statusText = state.selectingStart ? 'Click the start of a line' : 'Click its end';
        const statusColor = state.selectingStart ? 'green' : 'red';

        // Use saved zoom range if available, otherwise use full range
        const xRangeToUse = state.zoomRange?.xRange || axisRange(axes.x);
        const yRangeToUse = state.zoomRange?.yRange || axisRange(axes.y);

        const imageLayout = {
            width: (size.width / 2) - 5,
            height: size.height - 30,
            margin: { l: 50, r: 10, t: 25, b: 40 },
            title: { text: statusText, font: { size: 12, color: statusColor } },
            xaxis: { title: axes.x.title, range: xRangeToUse },
            yaxis: { title: axes.y.title, range: yRangeToUse },
            images: pictures,
            dragmode: tileDragmode(container)  // points are picked in the mode Move only
        };

        await newPlotForRender(imageDiv, traces, imageLayout, { responsive: true, displayModeBar: false }, renderContext);
        trackZoomRange(imageDiv, state);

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
            const profileData = lineProfile(analysisConditions, axes, state.startPoint, state.endPoint, { az: azFlipped, mu: muFlipped, Bx, By, Hx, Hy });
            const [yLabel, yColor] = shown[state.displayField], yData = profileData[state.displayField];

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
                title: { text: 'Along the line', font: { size: 12 } },
                xaxis: { title: 'Distance [mm]' },
                yaxis: { title: yLabel },
                showlegend: false
            };

            await newPlotForRender(profileDiv, profileTraces, profileLayout, { responsive: true, displayModeBar: false }, renderContext);
        } else {
            // Show instructions
            profileDiv.innerHTML = `
                <div class="plot-message">
                    <p>Click the start (green) and the end (red) of the line in the image. While the plot is in the mode Pan or Zoom, clicks do not set them.</p>
                    <p>${polar ? 'A line at one r goes round the axis; its distance is the length of the arc.' : 'n is the part across the line, to its left, t the part along it.'}</p>
                </div>
            `;
        }
    } catch (error) {
        if ((error && error.name === 'AbortError') || !isRenderContextCurrent(renderContext, container)) {
            discardStaleRender(container, renderContext);
            return;
        }
        console.error('Line profile error:', error);
        showPlotMessage(container, '<p class="plot-message" data-state="error">Error loading data</p>', renderContext);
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

/**
 * The values in the cells on the line between two points of the axes
 * @param {object} conditions - Analysis conditions
 * @param {{x: object, y: object}} axes - From gridAxes()
 * @param {{x: number, y: number}} start - In the units of the axes, as end
 * @param {object} fields - az, mu, Bx, By, Hx, Hy, the first row at the start of the y axis
 * @returns {object} - distance [mm] and az, mu, bn, bt, hn, ht; in a polar grid bn and hn are along r, bt and ht along θ
 */
export function lineProfile(conditions, axes, start, end, { az, mu, Bx, By, Hx, Hy }) {
    const result = { distance: [], az: [], mu: [], bn: [], bt: [], hn: [], ht: [] }, rows = az.length, cols = az[0].length;
    const polar = conditions?.coordinate_system === 'polar' ? conditions.polar : null, vertical = polar?.r_orientation === 'vertical';
    const [rAxis, thetaAxis] = vertical ? [axes.y, axes.x] : [axes.x, axes.y];
    // r [mm] and θ [rad] of a cell
    const place = ({ x, y }) => ({ r: polar.r_start * 1000 + (vertical ? y : x) * rAxis.step, theta: (vertical ? x : y) * thetaAxis.step });
    const between = polar ? (a, b) => {
        const [p, q] = [place(a), place(b)];
        return Math.hypot(q.r - p.r, (q.r + p.r) / 2 * (q.theta - p.theta));
    } : (a, b) => Math.hypot((b.x - a.x) * axes.x.step, (b.y - a.y) * axes.y.step);
    const length = Math.hypot(end.x - start.x, end.y - start.y) || 1, along = [(end.x - start.x) / length, (end.y - start.y) / length];
    // the two directions of the parts, in x and y
    const directions = polar ? cell => {
        const { theta } = place(cell);
        return [[Math.cos(theta), Math.sin(theta)], [-Math.sin(theta), Math.cos(theta)]];
    } : () => [[-along[1], along[0]], along];

    let before = null, distance = 0;
    for (const cell of cellsBetween({ x: cellAt(axes.x, start.x), y: cellAt(axes.y, start.y) }, { x: cellAt(axes.x, end.x), y: cellAt(axes.y, end.y) })) {
        const { x, y } = cell;
        if (x < 0 || x >= cols || y < 0 || y >= rows) continue;
        if (before) distance += between(before, cell);
        before = cell;
        const [n, t] = directions(cell), part = (X, Y, [a, b]) => (X[y]?.[x] || 0) * a + (Y[y]?.[x] || 0) * b;
        const values = { distance, az: az[y][x], mu: mu[y][x], bn: part(Bx, By, n), bt: part(Bx, By, t), hn: part(Hx, Hy, n), ht: part(Hx, Hy, t) };
        for (const key of Object.keys(result)) result[key].push(values[key]);
    }
    return result;
}

// The cells on a line, by Bresenham's algorithm.
function cellsBetween(from, to) {
    const cells = [], wide = Math.abs(to.x - from.x), high = Math.abs(to.y - from.y), sx = from.x < to.x ? 1 : -1, sy = from.y < to.y ? 1 : -1;
    let { x, y } = from, error = wide - high;
    for (;;) {
        cells.push({ x, y });
        if (x === to.x && y === to.y) return cells;
        const twice = 2 * error;
        if (twice > -high) { error -= high; x += sx; }
        if (twice < wide) { error += wide; y += sy; }
    }
}
