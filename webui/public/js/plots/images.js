// Step input image.
import { gridAxes, gridPicture } from './axes.js';
import { loadImageDataUrl, loadImageToCanvas, transformPolarImageToCartesian } from './image-tools.js';
import { arcAxes, plotPicture } from './plotly-base.js';
import {
    discardStaleRender, ensureDashboardRenderContext, isRenderContextCurrent, preparePlotlyContainer, showPlotMessage,
} from '../results/render-context.js';

// A picture with a pixel per cell, in the view chosen for polar results.
export async function plotGridCanvas(container, canvas, renderContext, options = {}) {
    const { analysisConditions, polarView } = renderContext;
    if (polarView.cartesianTransform) {
        const arc = transformPolarImageToCartesian(canvas, analysisConditions, polarView.fullModel ? polarView.fullModelMultiplier : 1);
        return await plotPicture(container, arcAxes(analysisConditions, polarView.aspectLocked !== false), arc.toDataURL('image/png'), renderContext, options);
    }
    return await plotPicture(container, gridAxes(analysisConditions, canvas.height, canvas.width), canvas.toDataURL('image/png'), renderContext, options);
}

// The input image behind a graph in the grid of a result: no picture where the run did not save one.
export async function inputPicture(resultPath, step, axes, renderContext) {
    const url = `/api/get-step-input-image?result=${encodeURIComponent(resultPath)}&step=${step}&t=${Date.now()}`;
    try {
        return [gridPicture(axes, await loadImageDataUrl(url, renderContext.controller.signal))];
    } catch (error) {
        if (error.name === 'AbortError') throw error;
        return [];
    }
}

export async function renderStepInputImage(containerId, step, renderContext = null) {
    renderContext = ensureDashboardRenderContext(containerId, step, renderContext);
    const resultPath = renderContext.resultPath;
    if (!resultPath) throw new Error('No result selected');

    const container = document.getElementById(containerId);
    if (!container) return;

    try {
        const canvas = await loadImageToCanvas(
            `/api/get-step-input-image?result=${encodeURIComponent(resultPath)}&step=${step}&t=${Date.now()}`,
            renderContext.controller.signal
        );
        preparePlotlyContainer(container, renderContext);
        await plotGridCanvas(container, canvas, renderContext);
    } catch (error) {
        if ((error && error.name === 'AbortError') || !isRenderContextCurrent(renderContext, container)) {
            discardStaleRender(container, renderContext);
            return;
        }
        console.error('Step input image load error:', error);
        showPlotMessage(container, '<p class="plot-message" data-state="error">Error loading image</p>', renderContext);
    }
}
