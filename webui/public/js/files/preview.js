// Preview of a result in the file manager.
import { createAbortError } from '../core/abort.js';
import { loadLibraries } from '../core/libraries.js';
import { AppState } from '../core/state.js';
import { getCoarseningMaskArray } from '../plots/coarsening-mask.js';
import { loadImageDataUrl } from '../plots/image-tools.js';
import { plotHeatmap } from '../plots/plotly-base.js';
import { acquireSharedFieldPayload } from '../results/field-data.js';
import { calculateMagneticField, flipVertical } from '../results/field-math.js';
import {
    createFilePreviewRenderContext, purgePlotlyTree, showPlotMessage,
} from '../results/render-context.js';

export function clearFilePreview({
    hide = false,
    descriptionHtml = '',
    plotHtml = '',
} = {}) {
    AppState.filePreviewController?.abort();
    AppState.filePreviewController = null;
    AppState.filePreviewResultPath = '';
    AppState.filePreviewGeneration++;

    const descDiv = document.getElementById('previewDescription');
    if (descDiv) descDiv.innerHTML = descriptionHtml;
    for (const id of ['filePreviewPlot1', 'filePreviewPlot2']) {
        const plot = document.getElementById(id);
        if (plot) showPlotMessage(plot, plotHtml);
    }

    const previewPanel = document.getElementById('filePreviewPanel');
    if (previewPanel) previewPanel.style.display = hide ? 'none' : 'block';
}

/**
 * Show output preview in right panel
 * @param {string} folderName - Folder name
 */
export async function showOutputPreview(folderName) {
    console.log('showOutputPreview called:', folderName);

    const previewPanel = document.getElementById('filePreviewPanel');
    const descDiv = document.getElementById('previewDescription');

    if (!previewPanel || !descDiv) {
        console.error('Preview panel elements not found');
        return;
    }

    clearFilePreview({
        descriptionHtml: '<em>Loading preview...</em>',
        plotHtml: '<div style="padding:20px; text-align:center; color:#999;">Loading...</div>',
    });
    const controller = new AbortController();
    const resultPath = `outputs/${AppState.userId}/${folderName}`;
    const previewContext = {
        generation: ++AppState.filePreviewGeneration,
        controller,
        resultPath,
    };
    AppState.filePreviewController = controller;
    AppState.filePreviewResultPath = resultPath;
    const assertCurrent = () => {
        if (controller.signal.aborted ||
            AppState.filePreviewGeneration !== previewContext.generation ||
            AppState.filePreviewController !== controller ||
            AppState.filePreviewResultPath !== resultPath) {
            throw createAbortError('File preview superseded');
        }
    };

    try {
        // Fetch description
        const descResponse = await fetch(
            `/api/user-outputs/${encodeURIComponent(folderName)}/description?userId=${AppState.userId}`,
            { signal: controller.signal }
        );
        const descResult = await descResponse.json();
        assertCurrent();

        if (descResult.success && descResult.description) {
            // Escape HTML and convert newlines to <br>
            const escapedDesc = descResult.description
                .replace(/&/g, '&amp;')
                .replace(/</g, '&lt;')
                .replace(/>/g, '&gt;')
                .replace(/\n/g, '<br>');
            descDiv.innerHTML = `<strong>Description:</strong><br>${escapedDesc}`;
        } else {
            descDiv.innerHTML = '<em>No description</em>';
        }

        // Render preview plots (similar to Run & Preview)
        console.log('Loading preview from:', resultPath);

        // Load analysis conditions for this result
        let previewConditions = { coordinate_system: 'cartesian', dx: 0.001, dy: 0.001 };
        try {
            const conditionsResponse = await fetch(
                `/api/get-conditions?result=${encodeURIComponent(resultPath)}`,
                { signal: controller.signal }
            );
            if (conditionsResponse.ok) {
                const conditionsText = await conditionsResponse.text();
                previewConditions = JSON.parse(conditionsText);
                console.log('Loaded preview analysis conditions:', previewConditions);
            }
        } catch (error) {
            if (error && error.name === 'AbortError') throw error;
            console.warn('Could not load analysis conditions:', error);
        }
        assertCurrent();

        previewContext.analysisConditions = previewConditions;
        await loadLibraries('plotly', 'geotiff');
        assertCurrent();
        await renderFileManagerPreview(resultPath, previewConditions, previewContext);
        assertCurrent();
        console.log('Preview rendered successfully');

    } catch (error) {
        if ((error && error.name === 'AbortError') || controller.signal.aborted) return;
        console.error('Error loading preview:', error);
        if (AppState.filePreviewController === controller) {
            clearFilePreview({
                descriptionHtml: '<em style="color:#dc3545;">Error loading preview</em>',
                plotHtml: '<div style="padding:20px; text-align:center; color:#dc3545;">Preview not available</div>',
            });
        }
    }
}

/**
 * Render preview plots for File Manager
 * @param {string} resultPath - Result path
 */
async function renderFileManagerPreview(resultPath, analysisConditions, previewContext) {
    console.log('renderFileManagerPreview called:', resultPath);

    const plot1 = document.getElementById('filePreviewPlot1');
    const plot2 = document.getElementById('filePreviewPlot2');

    if (!plot1 || !plot2) {
        console.error('Preview plot elements not found');
        return;
    }

    // Load step 1 data for preview
    const step = 1;
    const assertCurrent = () => {
        if (previewContext.controller.signal.aborted ||
            AppState.filePreviewGeneration !== previewContext.generation ||
            AppState.filePreviewController !== previewContext.controller ||
            AppState.filePreviewResultPath !== resultPath) {
            throw createAbortError('File preview superseded');
        }
    };

    // Plot 1: Input image (use simple HTML img tag)
    try {
        const imgUrl = await loadImageDataUrl(
            `/api/get-step-input-image?result=${encodeURIComponent(resultPath)}&step=${step}&t=${Date.now()}`,
            previewContext.controller.signal
        );
        assertCurrent();
        console.log('Loaded file preview input image:', resultPath);

        purgePlotlyTree(plot1);
        plot1.innerHTML = `
            <h4 style="text-align: center; margin-bottom: 10px;">Input Image (Step ${step})</h4>
            <img src="${imgUrl}"
                 style="max-width: 100%; max-height: calc(100% - 50px); object-fit: contain; display: block; margin: 0 auto;"
                 onerror="this.parentElement.innerHTML='<div style=\\'padding: 20px; text-align: center; color: #999;\\'>Input image not available</div>'">
        `;
        console.log('Input image HTML set');
    } catch (error) {
        if (error && error.name === 'AbortError') throw error;
        console.error('Error loading input image:', error);
        assertCurrent();
        showPlotMessage(plot1, '<div style="padding: 20px; text-align: center; color: #999;">Input image not available</div>');
    }

    // Plot 2: B magnitude (calculated from Az and Mu)
    let azLease = null;
    let muLease = null;
    try {
        // Get grid spacing (handle both Cartesian and Polar coordinate systems)
        let dx = 0.001;
        let dy = 0.001;

        if (analysisConditions) {
            if (analysisConditions.coordinate_system === 'polar') {
                dx = analysisConditions.dr || 0.001;
                dy = analysisConditions.dtheta || 0.001;
            } else {
                dx = analysisConditions.dx || 0.001;
                dy = analysisConditions.dy || 0.001;
            }
        }

        console.log('Using dx:', dx, 'dy:', dy, 'coordinate_system:', analysisConditions?.coordinate_system);

        azLease = await acquireSharedFieldPayload(
            'Az', step, resultPath, previewContext.controller.signal
        );
        const { data: azData } = azLease.payload;
        assertCurrent();
        muLease = await acquireSharedFieldPayload(
            'Mu', step, resultPath, previewContext.controller.signal
        );
        const { data: muData } = muLease.payload;
        assertCurrent();
        console.log('Loaded Az and Mu data');

        // Flip data from analysis coordinate system (y-up) to image coordinate system (y-down)
        const azFlipped = flipVertical(azData);
        const muFlipped = flipVertical(muData);

        // Load coarsening mask for coarsening-aware B computation
        const maskResult = await getCoarseningMaskArray(
            resultPath,
            step,
            previewContext.controller.signal
        ).catch(error => {
            if ((error && error.name === 'AbortError') ||
                error?.code === 'FIELD_MEMORY_BUDGET') throw error;
            return null;
        });
        assertCurrent();
        const activeMask = maskResult ? maskResult.mask : null;

        const { B } = calculateMagneticField(
            azFlipped, muFlipped, dx, dy, activeMask, analysisConditions
        );
        console.log('Calculated B magnitude');

        purgePlotlyTree(plot2);
        plot2.innerHTML = '';
        const graphDiv = document.createElement('div');
        graphDiv.id = `filePreviewGraph-${previewContext.generation}`;
        graphDiv.style.cssText = 'width:100%; height:100%;';
        plot2.appendChild(graphDiv);
        const renderContext = createFilePreviewRenderContext(previewContext, graphDiv);
        await plotHeatmap(graphDiv, B, '|B| [T]', true, false, renderContext);
        console.log('B magnitude plot rendered');
    } catch (error) {
        if ((error && error.name === 'AbortError') || previewContext.controller.signal.aborted) return;
        console.error('Error calculating B magnitude:', error);
        assertCurrent();
        showPlotMessage(plot2, '<div style="padding: 20px; text-align: center; color: #999;">B magnitude not available</div>');
    } finally {
        muLease?.release();
        azLease?.release();
    }
}
