// Field lines over the material image or its edges.
import { createAbortError } from '../core/abort.js';
import { recordMetric } from '../core/metrics.js';
import { AppState } from '../core/state.js';
import { axisValues, gridAxes } from './axes.js';
import {
    applySobelEdgeDetection, calculateContourLineCount, clearDark, dilateImage, loadImageToCanvas, mergeImages,
    transformPolarImageToCartesian,
} from './image-tools.js';
import { arcAxes, plotPicture } from './plotly-base.js';
import { estimateFieldDataBytes } from '../results/field-cache.js';
import { loadFieldData, reserveFieldDecodeWorkspace } from '../results/field-data.js';
import { flipVertical } from '../results/field-math.js';
import { polarLookup } from '../results/polar-transform.js';
import {
    discardStaleRender, ensureDashboardRenderContext, isRenderContextCurrent, preparePlotlyContainer, showPlotMessage,
} from '../results/render-context.js';

// On the colours of the materials; dark ones stay white, the lines are black.
export const renderAzBoundary = (containerId, step, renderContext = null) =>
    renderFieldLines(containerId, step, renderContext, async (...given) => clearDark(await optionalMaterialCanvas(...given)));

// On the edges found in the input image.
export const renderAzEdge = (containerId, step, renderContext = null) =>
    renderFieldLines(containerId, step, renderContext, (...given) => optionalMaterialCanvas(...given, applySobelEdgeDetection));

async function renderFieldLines(containerId, step, renderContext, background) {
    renderContext = ensureDashboardRenderContext(containerId, step, renderContext);
    const { resultPath, analysisConditions, polarView } = renderContext;
    if (!resultPath) throw new Error('No result selected');

    const container = document.getElementById(containerId);
    if (!container) return;

    try {
        // the first row is the top one of the image
        const azData = await loadFieldData('Az', step, resultPath, renderContext.controller.signal);
        const inputImgUrl = `/api/get-step-input-image?result=${encodeURIComponent(resultPath)}&step=${step}&t=${Date.now()}`;
        preparePlotlyContainer(container, renderContext, true);
        const picture = await background(inputImgUrl, azData, renderContext, container);

        if (polarView.cartesianTransform) {
            // Contours of Plotly stay in the grid, so the lines are drawn into a picture; thicker ones do not break in the arc.
            const repeats = polarView.fullModel ? polarView.fullModelMultiplier : 1;
            const signsInTurn = repeats > 1 && polarLookup(analysisConditions, 1, 1).antiperiodic;
            const lines = dilateImage(await contourCanvasInWorker(azData, renderContext, signsInTurn), 1);
            if (typeof FieldGPU !== 'undefined' && document.getElementById('fieldRenderer')?.value === 'gpu') {
                if (FieldGPU.renderImage(container, azData, mergeImages(lines, picture), 'Az field lines', renderContext)) return;
            }
            const [arcLines, arcPicture] = [lines, picture].map(canvas => transformPolarImageToCartesian(canvas, analysisConditions, repeats));
            const merged = mergeImages(arcLines, arcPicture).toDataURL('image/png');
            await plotPicture(container, arcAxes(analysisConditions, polarView.aspectLocked !== false), merged, renderContext);
        } else {
            const axes = gridAxes(analysisConditions, azData.length, azData[0].length);
            await plotPicture(container, axes, picture.toDataURL('image/png'), renderContext, { traces: [{
                z: flipVertical(azData), x: axisValues(axes.x), y: axisValues(axes.y), type: 'contour', colorscale: 'Viridis',
                contours: { coloring: 'lines' }, showscale: false, name: 'Az'
            }] });
        }
    } catch (error) {
        if ((error && error.name === 'AbortError') || !isRenderContextCurrent(renderContext, container)) {
            discardStaleRender(container, renderContext);
            return;
        }
        console.error('Field line render error:', error);
        showPlotMessage(container, `<p class="plot-message" data-state="error">Error: ${error.message}</p>`, renderContext);
    }
}

// load(url, signal): the canvas of the image; an empty one where the run did not save an image.
async function optionalMaterialCanvas(url, data, context, container, load = loadImageToCanvas) {
    try {
        const canvas = await load(url, context.controller.signal);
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

// symmetric: levels on both sides of zero, so that the lines go on in the copies of an anti-periodic sector
async function contourCanvasInWorker(data, context, symmetric) {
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
        worker.postMessage({data,levels:calculateContourLineCount(cols,rows),symmetric});
    }).finally(()=>{AppState.fieldWorkerReservedBytes=Math.max(0,AppState.fieldWorkerReservedBytes-reservation);});
    recordMetric('contour-worker',performance.now()-started,{step:context.step,result:context.resultPath});
    const canvas=document.createElement('canvas');canvas.width=cols;canvas.height=rows;
    canvas.getContext('2d').putImageData(new ImageData(result.pixels,cols,rows),0,0);
    return canvas;
}
