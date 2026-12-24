// Field lines over the material image.
import { createAbortError } from '../core/abort.js';
import { recordMetric } from '../core/metrics.js';
import { AppState } from '../core/state.js';
import {
    applySobelEdgeDetection, calculateContourLineCount, dilateImage, loadImageToCanvas,
    makeBlackTransparent, mergeImages, transformPolarImageToCartesian,
} from './image-tools.js';
import { getContainerSize, restoreZoomState, setupZoomTracking } from './plotly-base.js';
import { estimateFieldDataBytes } from '../results/field-cache.js';
import { loadFieldData, reserveFieldDecodeWorkspace } from '../results/field-data.js';
import { flipVertical } from '../results/field-math.js';
import {
    discardStaleRender, ensureDashboardRenderContext, isRenderContextCurrent, newPlotForRender,
    preparePlotlyContainer, showPlotMessage,
} from '../results/render-context.js';

export async function renderAzBoundary(containerId, step, renderContext = null) {
    renderContext = ensureDashboardRenderContext(containerId, step, renderContext);
    const resultPath = renderContext.resultPath;
    if (!resultPath) throw new Error('No result selected');

    const container = document.getElementById(containerId);
    if (!container) return;

    try {
        // Load Az data with caching
        const azData = await loadFieldData(
            'Az', step, resultPath, renderContext.controller.signal
        );

        // Get input image URL (material image as background for field lines)
        const inputImgUrl = `/api/get-step-input-image?result=${encodeURIComponent(resultPath)}&step=${step}&t=${Date.now()}`;

        preparePlotlyContainer(container, renderContext, true);
        const size = getContainerSize(container);

        const coordSys = AppState.analysisConditions?.coordinate_system || 'cartesian';

        // Check if polar coordinate transformation is enabled
        if (coordSys === 'polar' && AppState.polarCartesianTransform) {
            // Image-based approach for polar transformation
            console.log('Using image-based approach for polar coordinate transformation');

            // Step 1: Draw contour lines to canvas (in polar coordinates)
            // numLines is auto-calculated based on image size
            const contourCanvas = await contourCanvasInWorker(azData, renderContext);

            // Step 2: Apply dilation to thicken lines (prevent breakage during transformation)
            dilateImage(contourCanvas, 1);

            // Step 3: Load input image (material image) to canvas
            const inputCanvas = await optionalMaterialCanvas(inputImgUrl, azData, renderContext, container);

            if (typeof FieldGPU !== 'undefined' && document.getElementById('fieldRenderer')?.value === 'gpu') {
                const makeTransparent = canvas => {
                    const ctx=canvas.getContext('2d'),image=ctx.getImageData(0,0,canvas.width,canvas.height);
                    for(let n=0;n<image.data.length;n+=4) if(image.data[n]+image.data[n+1]+image.data[n+2]<=90)image.data[n+3]=0;
                    ctx.putImageData(image,0,0);
                };
                makeTransparent(contourCanvas);makeTransparent(inputCanvas);
                const merged=mergeImages(contourCanvas,inputCanvas);
                if(FieldGPU.renderImage(container,azData,merged,'Az field lines + material image',renderContext))return;
            }

            // Step 4: Transform both images to cartesian coordinates
            // For contour: preserveColors=false (convert black to transparent)
            const contourCartesian = transformPolarImageToCartesian(
                contourCanvas,
                AppState.analysisConditions,
                AppState.polarFullModel,
                false
            );

            // For input image: preserveColors=true (keep material colors, only black becomes transparent)
            const inputCartesian = transformPolarImageToCartesian(
                inputCanvas,
                AppState.analysisConditions,
                AppState.polarFullModel,
                true
            );

            // Step 5: Merge images (overlay contour lines on material image)
            const mergedCanvas = mergeImages(contourCartesian, inputCartesian);

            // Step 6: Display as image in Plotly
            const mergedImageUrl = mergedCanvas.toDataURL('image/png');

            const r_o = AppState.analysisConditions.polar?.r_end || AppState.analysisConditions.r_o || 1;
            const xMin = -r_o * 1000;
            const xMax = r_o * 1000;
            const yMin = -r_o * 1000;
            const yMax = r_o * 1000;

            let layout = {
                width: size.width,
                height: size.height,
                margin: { l: 35, r: 10, t: 10, b: 35 },
                xaxis: {
                    title: 'X [mm]',
                    range: [xMin, xMax],
                    ...(AppState.polarAspectLocked && { scaleanchor: 'y', scaleratio: 1 })
                },
                yaxis: {
                    title: 'Y [mm]',
                    range: [yMin, yMax]
                },
                images: [{
                    source: mergedImageUrl,
                    xref: 'x',
                    yref: 'y',
                    x: xMin,
                    y: yMax,
                    sizex: xMax - xMin,
                    sizey: yMax - yMin,
                    sizing: 'stretch',
                    opacity: 1.0,
                    layer: 'above'
                }],
                dragmode: false
            };

            // Restore saved zoom state if exists
            layout = restoreZoomState(containerId, layout);

            await newPlotForRender(container, [], layout, { responsive: true, displayModeBar: AppState.showPlotlyModeBar }, renderContext);
            setupZoomTracking(containerId);

        } else {
            // Original Plotly contour approach for non-transformed coordinates
            const azFlipped = flipVertical(azData);
            const backgroundCanvas = await optionalMaterialCanvas(inputImgUrl, azData, renderContext, container);
            const transparentInputUrl = await makeBlackTransparent(backgroundCanvas.toDataURL(), 30, renderContext.controller.signal);

            const rows = azFlipped.length;
            const cols = azFlipped[0].length;

            let xVals, yVals, zVals, xTitle, yTitle, xMin, xMax, yMin, yMax;

            if (coordSys === 'polar') {
                // Original polar view (r vs theta)
                const theta_start = AppState.analysisConditions.theta_start || 0;
                const dr = AppState.analysisConditions.dr || 0.001;
                const dtheta = AppState.analysisConditions.dtheta || 0.001;
                const r_orientation = AppState.analysisConditions.polar?.r_orientation || 'horizontal';

                // Determine nr and ntheta based on r_orientation
                let nr, ntheta;
                if (r_orientation === 'horizontal') {
                    nr = cols;
                    ntheta = rows;
                } else {
                    nr = rows;
                    ntheta = cols;
                }

                const rVals = Array.from({ length: nr }, (_, i) => i * dr * 1000);
                const thetaVals = Array.from({ length: ntheta }, (_, i) => theta_start + i * dtheta);
                zVals = azFlipped;

                if (r_orientation === 'horizontal') {
                    xVals = rVals;
                    yVals = thetaVals;
                    xTitle = 'r - r_start [mm]';
                    yTitle = 'θ [rad]';
                    xMin = 0;
                    xMax = (nr - 1) * dr * 1000;
                    yMin = theta_start;
                    yMax = theta_start + (ntheta - 1) * dtheta;
                } else {
                    xVals = thetaVals;
                    yVals = rVals;
                    xTitle = 'θ [rad]';
                    yTitle = 'r - r_start [mm]';
                    xMin = theta_start;
                    xMax = theta_start + (ntheta - 1) * dtheta;
                    yMin = 0;
                    yMax = (nr - 1) * dr * 1000;
                }
            } else if (AppState.analysisConditions) {
                // Cartesian coordinates
                const dx = AppState.analysisConditions.dx || 0.001;
                const dy = AppState.analysisConditions.dy || 0.001;
                xVals = Array.from({ length: cols }, (_, i) => i * dx * 1000);
                yVals = Array.from({ length: rows }, (_, i) => i * dy * 1000);
                zVals = azFlipped;
                xTitle = 'X [mm]';
                yTitle = 'Y [mm]';
                xMin = 0;
                xMax = (cols - 1) * dx * 1000;
                yMin = 0;
                yMax = (rows - 1) * dy * 1000;
            } else {
                xVals = Array.from({ length: cols }, (_, i) => i);
                yVals = Array.from({ length: rows }, (_, i) => i);
                zVals = azFlipped;
                xTitle = 'X [pixels]';
                yTitle = 'Y [pixels]';
                xMin = 0;
                xMax = cols - 1;
                yMin = 0;
                yMax = rows - 1;
            }

            const traces = [{
                z: zVals,
                x: xVals,
                y: yVals,
                type: 'contour',
                colorscale: 'Viridis',
                contours: { coloring: 'lines' },
                showscale: false,
                name: 'Az'
            }];

            let layout = {
                width: size.width,
                height: size.height,
                margin: { l: 35, r: 10, t: 10, b: 35 },
                xaxis: {
                    title: xTitle,
                    range: [xMin, xMax]
                },
                yaxis: {
                    title: yTitle,
                    range: [yMin, yMax]
                },
                images: [{
                    source: transparentInputUrl,
                    xref: 'x',
                    yref: 'y',
                    x: xMin,
                    y: yMax,
                    sizex: xMax - xMin,
                    sizey: yMax - yMin,
                    sizing: 'stretch',
                    opacity: 1.0,
                    layer: 'below'
                }],
                dragmode: false
            };

            // Restore saved zoom state if exists
            layout = restoreZoomState(containerId, layout);

            await newPlotForRender(container, traces, layout, { responsive: true, displayModeBar: AppState.showPlotlyModeBar }, renderContext);
            setupZoomTracking(containerId);
        }
    } catch (error) {
        if ((error && error.name === 'AbortError') || !isRenderContextCurrent(renderContext, container)) {
            discardStaleRender(container, renderContext);
            return;
        }
        console.error('Field Lines + Material Image render error:', error);
        showPlotMessage(container, `<p class="plot-message" data-state="error">Error: ${error.message}</p>`, renderContext);
    }
}

/**
 * Render field lines (Az contours) overlaid on edge-detected boundary image
 * Uses Sobel edge detection on input image for clearer boundary visualization
 */
export async function renderAzEdge(containerId, step, renderContext = null) {
    renderContext = ensureDashboardRenderContext(containerId, step, renderContext);
    const resultPath = renderContext.resultPath;
    if (!resultPath) throw new Error('No result selected');

    const container = document.getElementById(containerId);
    if (!container) return;

    try {
        // Load Az data with caching
        const azData = await loadFieldData(
            'Az', step, resultPath, renderContext.controller.signal
        );

        // Get input image URL
        const inputImgUrl = `/api/get-step-input-image?result=${encodeURIComponent(resultPath)}&step=${step}&t=${Date.now()}`;

        preparePlotlyContainer(container, renderContext);
        const size = getContainerSize(container);

        const coordSys = AppState.analysisConditions?.coordinate_system || 'cartesian';

        // Apply Sobel edge detection to input image
        const edgeCanvas = await applySobelEdgeDetection(inputImgUrl, renderContext.controller.signal);
        const edgeImgUrl = edgeCanvas.toDataURL('image/png');

        // Check if polar coordinate transformation is enabled
        if (coordSys === 'polar' && AppState.polarCartesianTransform) {
            // Image-based approach for polar transformation
            console.log('Using edge detection with polar coordinate transformation');

            // Step 1: Draw contour lines to canvas (in polar coordinates)
            const contourCanvas = await contourCanvasInWorker(azData, renderContext);

            // Step 2: Apply dilation to thicken lines
            dilateImage(contourCanvas, 1);

            // Step 3: Transform edge image to cartesian coordinates
            const edgeCartesian = transformPolarImageToCartesian(
                edgeCanvas,
                AppState.analysisConditions,
                AppState.polarFullModel,
                true
            );

            // Step 4: Transform contour to cartesian coordinates
            const contourCartesian = transformPolarImageToCartesian(
                contourCanvas,
                AppState.analysisConditions,
                AppState.polarFullModel,
                false
            );

            // Step 5: Merge images (overlay contour lines on edge image)
            const mergedCanvas = mergeImages(contourCartesian, edgeCartesian);
            const mergedImageUrl = mergedCanvas.toDataURL('image/png');

            const r_o = AppState.analysisConditions.polar?.r_end || AppState.analysisConditions.r_o || 1;
            const xMin = -r_o * 1000;
            const xMax = r_o * 1000;
            const yMin = -r_o * 1000;
            const yMax = r_o * 1000;

            let layout = {
                width: size.width,
                height: size.height,
                margin: { l: 35, r: 10, t: 10, b: 35 },
                xaxis: {
                    title: 'X [mm]',
                    range: [xMin, xMax],
                    ...(AppState.polarAspectLocked && { scaleanchor: 'y', scaleratio: 1 })
                },
                yaxis: {
                    title: 'Y [mm]',
                    range: [yMin, yMax]
                },
                images: [{
                    source: mergedImageUrl,
                    xref: 'x',
                    yref: 'y',
                    x: xMin,
                    y: yMax,
                    sizex: xMax - xMin,
                    sizey: yMax - yMin,
                    sizing: 'stretch',
                    opacity: 1.0,
                    layer: 'above'
                }],
                dragmode: false
            };

            layout = restoreZoomState(containerId, layout);
            await newPlotForRender(container, [], layout, { responsive: true, displayModeBar: AppState.showPlotlyModeBar }, renderContext);
            setupZoomTracking(containerId);

        } else {
            // Original Plotly contour approach with edge-detected background
            const azFlipped = flipVertical(azData);

            const rows = azFlipped.length;
            const cols = azFlipped[0].length;

            let xVals, yVals, zVals, xTitle, yTitle, xMin, xMax, yMin, yMax;

            if (coordSys === 'polar') {
                const theta_start = AppState.analysisConditions.theta_start || 0;
                const dr = AppState.analysisConditions.dr || 0.001;
                const dtheta = AppState.analysisConditions.dtheta || 0.001;
                const r_orientation = AppState.analysisConditions.polar?.r_orientation || 'horizontal';

                let nr, ntheta;
                if (r_orientation === 'horizontal') {
                    nr = cols;
                    ntheta = rows;
                } else {
                    nr = rows;
                    ntheta = cols;
                }

                const rVals = Array.from({ length: nr }, (_, i) => i * dr * 1000);
                const thetaVals = Array.from({ length: ntheta }, (_, i) => theta_start + i * dtheta);
                zVals = azFlipped;

                if (r_orientation === 'horizontal') {
                    xVals = rVals;
                    yVals = thetaVals;
                    xTitle = 'r - r_start [mm]';
                    yTitle = 'θ [rad]';
                    xMin = 0;
                    xMax = (nr - 1) * dr * 1000;
                    yMin = theta_start;
                    yMax = theta_start + (ntheta - 1) * dtheta;
                } else {
                    xVals = thetaVals;
                    yVals = rVals;
                    xTitle = 'θ [rad]';
                    yTitle = 'r - r_start [mm]';
                    xMin = theta_start;
                    xMax = theta_start + (ntheta - 1) * dtheta;
                    yMin = 0;
                    yMax = (nr - 1) * dr * 1000;
                }
            } else if (AppState.analysisConditions) {
                const dx = AppState.analysisConditions.dx || 0.001;
                const dy = AppState.analysisConditions.dy || 0.001;
                xVals = Array.from({ length: cols }, (_, i) => i * dx * 1000);
                yVals = Array.from({ length: rows }, (_, i) => i * dy * 1000);
                zVals = azFlipped;
                xTitle = 'X [mm]';
                yTitle = 'Y [mm]';
                xMin = 0;
                xMax = (cols - 1) * dx * 1000;
                yMin = 0;
                yMax = (rows - 1) * dy * 1000;
            } else {
                xVals = Array.from({ length: cols }, (_, i) => i);
                yVals = Array.from({ length: rows }, (_, i) => i);
                zVals = azFlipped;
                xTitle = 'X [pixels]';
                yTitle = 'Y [pixels]';
                xMin = 0;
                xMax = cols - 1;
                yMin = 0;
                yMax = rows - 1;
            }

            const traces = [{
                z: zVals,
                x: xVals,
                y: yVals,
                type: 'contour',
                colorscale: 'Viridis',
                contours: { coloring: 'lines' },
                showscale: false,
                name: 'Az'
            }];

            let layout = {
                width: size.width,
                height: size.height,
                margin: { l: 35, r: 10, t: 10, b: 35 },
                xaxis: {
                    title: xTitle,
                    range: [xMin, xMax]
                },
                yaxis: {
                    title: yTitle,
                    range: [yMin, yMax]
                },
                images: [{
                    source: edgeImgUrl,
                    xref: 'x',
                    yref: 'y',
                    x: xMin,
                    y: yMax,
                    sizex: xMax - xMin,
                    sizey: yMax - yMin,
                    sizing: 'stretch',
                    opacity: 1.0,
                    layer: 'below'
                }],
                dragmode: false
            };

            layout = restoreZoomState(containerId, layout);
            await newPlotForRender(container, traces, layout, { responsive: true, displayModeBar: AppState.showPlotlyModeBar }, renderContext);
            setupZoomTracking(containerId);
        }
    } catch (error) {
        if ((error && error.name === 'AbortError') || !isRenderContextCurrent(renderContext, container)) {
            discardStaleRender(container, renderContext);
            return;
        }
        console.error('Field Lines + Edge render error:', error);
        showPlotMessage(container, `<p class="plot-message" data-state="error">Error: ${error.message}</p>`, renderContext);
    }
}

async function optionalMaterialCanvas(url, data, context, container) {
    try {
        const canvas = await loadImageToCanvas(url, context.controller.signal);
        delete container.dataset.materialBackground;
        return canvas;
    } catch (error) {
        if (error.name === 'AbortError' || !isRenderContextCurrent(context, container)) throw error;
        const canvas = document.createElement('canvas');
        canvas.width = data[0].length; canvas.height = data.length;
        container.dataset.materialBackground = 'unavailable';
        container.title = 'Material image unavailable. Field lines are calculated from Az; no material background is shown.';
        return canvas;
    }
}

async function contourCanvasInWorker(data, context) {
    const rows=data.length,cols=data[0].length;
    // Charge the cloned rows and worker pixels against the shared working budget.
    const reservation=estimateFieldDataBytes(data)*2+rows*cols*8;
    AppState.fieldWorkerReservedBytes=(AppState.fieldWorkerReservedBytes||0)+reservation;
    const previousReservation=AppState.fieldDecodeReservedBytes;
    try {reserveFieldDecodeWorkspace(0,'Contour worker');}
    catch(error){AppState.fieldWorkerReservedBytes-=reservation;throw error;}
    finally{AppState.fieldDecodeReservedBytes=previousReservation;}
    const started=performance.now();
    const result=await new Promise((resolve,reject)=>{
        const worker=new Worker('/contour-worker.js');
        const signal=context.controller.signal;
        const finish=(error,value)=>{signal.removeEventListener('abort',abort);worker.terminate();error?reject(error):resolve(value);};
        const abort=()=>finish(createAbortError('Contour superseded'));
        if(signal.aborted){abort();return;}
        signal.addEventListener('abort',abort,{once:true});
        worker.onerror=event=>finish(Error(event.message));
        worker.onmessage=event=>event.data.error?finish(Error(event.data.error)):finish(null,event.data);
        worker.postMessage({data,levels:calculateContourLineCount(cols,rows)});
    }).finally(()=>{AppState.fieldWorkerReservedBytes=Math.max(0,AppState.fieldWorkerReservedBytes-reservation);});
    recordMetric('contour-worker',performance.now()-started,{step:context.step,result:context.resultPath});
    const canvas=document.createElement('canvas');canvas.width=cols;canvas.height=rows;
    canvas.getContext('2d').putImageData(new ImageData(result.pixels,cols,rows),0,0);
    return canvas;
}
