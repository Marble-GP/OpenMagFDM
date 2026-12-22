// Step input image.
import { AppState } from '../core/state.js';
import { loadImage, loadImageDataUrl } from './image-tools.js';
import { getContainerSize, restoreZoomState, setupZoomTracking } from './plotly-base.js';
import {
    discardStaleRender, ensureDashboardRenderContext, isRenderContextCurrent, newPlotForRender,
    preparePlotlyContainer, showPlotMessage,
} from '../results/render-context.js';

export async function renderStepInputImage(containerId, step, renderContext = null) {
    renderContext = ensureDashboardRenderContext(containerId, step, renderContext);
    const resultPath = renderContext.resultPath;
    const analysisConditions = AppState.analysisConditions;
    if (!resultPath) throw new Error('No result selected');

    const container = document.getElementById(containerId);
    if (!container) return;

    try {
        // Get step input image
        const imgUrl = await loadImageDataUrl(
            `/api/get-step-input-image?result=${encodeURIComponent(resultPath)}&step=${step}&t=${Date.now()}`,
            renderContext.controller.signal
        );

        preparePlotlyContainer(container, renderContext);
        const size = getContainerSize(container);

        // Load image to get dimensions
        const img = await loadImage(imgUrl, renderContext.controller.signal);

        const rows = img.height;
        const cols = img.width;

        // Generate physical coordinates if available
        let xTitle, yTitle, xMin, xMax, yMin, yMax;
        if (analysisConditions) {
            const coordSys = analysisConditions.coordinate_system || 'cartesian';
            if (coordSys === 'polar') {
                const theta_start = analysisConditions.theta_start || 0;
                const dr = analysisConditions.dr || 0.001;
                const dtheta = analysisConditions.dtheta || 0.001;
                xTitle = 'r - r_start [mm]';
                yTitle = 'θ [rad]';
                xMin = 0;
                xMax = (cols - 1) * dr * 1000;
                yMin = theta_start;
                yMax = theta_start + (rows - 1) * dtheta;
            } else {
                const dx = analysisConditions.dx || 0.001;
                const dy = analysisConditions.dy || 0.001;
                xTitle = 'X [mm]';
                yTitle = 'Y [mm]';
                xMin = 0;
                xMax = (cols - 1) * dx * 1000;
                yMin = 0;
                yMax = (rows - 1) * dy * 1000;
            }
        } else {
            xTitle = 'X [pixels]';
            yTitle = 'Y [pixels]';
            xMin = 0;
            xMax = cols - 1;
            yMin = 0;
            yMax = rows - 1;
        }

        // Display image using Plotly
        let layout = {
            width: size.width,
            height: size.height,
            margin: { l: 35, r: 10, t: 10, b: 35 },
            xaxis: {
                title: xTitle,
                range: [xMin, xMax],
                showgrid: false
            },
            yaxis: {
                title: yTitle,
                range: [yMin, yMax],
                showgrid: false
            },
            images: [
                {
                    source: imgUrl,
                    xref: 'x',
                    yref: 'y',
                    x: xMin,
                    y: yMax,
                    sizex: xMax - xMin,
                    sizey: yMax - yMin,
                    sizing: 'stretch',
                    opacity: 1.0,
                    layer: 'below'
                }
            ],
            dragmode: false
        };

        // Restore saved zoom state if exists
        layout = restoreZoomState(containerId, layout);

        await newPlotForRender(container, [], layout, { responsive: true, displayModeBar: AppState.showPlotlyModeBar }, renderContext);
        setupZoomTracking(containerId);
    } catch (error) {
        if ((error && error.name === 'AbortError') || !isRenderContextCurrent(renderContext, container)) {
            discardStaleRender(container, renderContext);
            return;
        }
        console.error('Step input image load error:', error);
        showPlotMessage(container, '<div style="padding: 20px; text-align: center; color: red;">Error loading image</div>', renderContext);
    }
}
