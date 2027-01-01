// Plot containers and render tokens: only the newest render may commit.
import { createAbortError } from '../core/abort.js';
import { recordMetric } from '../core/metrics.js';
import { AppState } from '../core/state.js';
import { plotStyle } from '../plots/plot-style.js';
import { getCurrentResultPath } from './field-data.js';
import { calculateFullModelMultiplier } from './polar-transform.js';
import { fluxLinkageState, lineProfileState } from './probe-state.js';
import { ResultsWorkspace } from '../shell/results-workspace.js';

export function isResultLoadCurrent(context) {
    if (!context || context.controller.signal.aborted) return false;
    return AppState.resultLoadGeneration === context.generation &&
           AppState.resultLoadController === context.controller;
}

export function assertResultLoadCurrent(context) {
    if (!isResultLoadCurrent(context)) {
        throw createAbortError('Result load superseded');
    }
}

export function removeZoomTracking(plotDiv) {
    if (!plotDiv || !plotDiv._zoomTrackingHandler) return;
    if (typeof plotDiv.removeListener === 'function') {
        plotDiv.removeListener('plotly_relayout', plotDiv._zoomTrackingHandler);
    }
    delete plotDiv._zoomTrackingHandler;
}

export function purgePlotlyTree(root) {
    if (typeof FieldGPU !== 'undefined') {FieldGPU.remove(root);root?.querySelectorAll?.('[id]').forEach(node=>FieldGPU.remove(node));}
    if (!root || typeof Plotly === 'undefined' || typeof Plotly.purge !== 'function') return;

    const graphDivs = new Set();
    if (root._fullLayout || root.data || root.classList?.contains('js-plotly-plot')) {
        graphDivs.add(root);
    }
    root.querySelectorAll?.('.js-plotly-plot').forEach(div => graphDivs.add(div));
    if (root._lineProfileImageDiv) graphDivs.add(root._lineProfileImageDiv);
    if (root._fluxLinkagePlotDiv) graphDivs.add(root._fluxLinkagePlotDiv);

    for (const graphDiv of graphDivs) {
        try {
            removeZoomTracking(graphDiv);
            if (graphDiv._clickHandler) {
                graphDiv.removeEventListener('click', graphDiv._clickHandler);
                delete graphDiv._clickHandler;
            }
            Plotly.purge(graphDiv);
        } catch (error) {
            console.warn('Failed to purge Plotly graph:', error);
        }
    }

    delete root._lineProfileImageDiv;
    delete root._fluxLinkagePlotDiv;
}

export function preparePlotlyContainer(container, renderContext = null, preserve = false) {
    if (!container) return;
    assertRenderContextCurrent(renderContext, container);
    if (preserve && (container._fullLayout && typeof Plotly.react === 'function' || typeof FieldGPU !== 'undefined' && FieldGPU.has(container))) {
        container._preservePlot = true;
        if (renderContext) container._plotlyRenderToken = renderContext.token;
        return;
    }
    container._preservePlot = false;
    if (typeof FieldGPU !== 'undefined') FieldGPU.remove(container);
    purgePlotlyTree(container);
    container.innerHTML = '';
    // Claim the cleared container for the new render immediately. Otherwise a
    // superseded Plotly.newPlot() may resolve later, still see its old token,
    // and purge a newer no-data/error message from the shared container.
    if (renderContext) {
        container._plotlyRenderToken = renderContext.token;
    } else {
        delete container._plotlyRenderToken;
    }
}

export function showPlotMessage(container, html, renderContext = null) {
    if (!container) return;
    assertRenderContextCurrent(renderContext, container);
    if (container._preservePlot && (container._fullLayout || typeof FieldGPU !== 'undefined' && FieldGPU.has(container))) {
        container.dataset.pendingError = html.replace(/<[^>]*>/g,'');
        container.title = container.dataset.pendingError + ' (previous step retained)';
        ResultsWorkspace.plotStatus(renderContext,'unavailable');
        return;
    }
    preparePlotlyContainer(container, renderContext);
    container.innerHTML = html;
    ResultsWorkspace.plotStatus(renderContext, 'unavailable');
}

export function invalidateDashboardRenders(reason = '') {
    ResultsWorkspace.invalidatePlots();
    AppState.dashboardRenderGeneration++;
    if (AppState.dashboardRenderController) {
        AppState.dashboardRenderController.abort();
        AppState.dashboardRenderController = null;
    }
    for (const control of AppState.containerRenderControllers.values()) {
        control.detachParentAbort?.();
        control.controller.abort();
    }
    AppState.containerRenderControllers.clear();
    if (reason) console.log(`Invalidated dashboard renders (${reason})`);
}

export function createDashboardRenderContext(
    containerId,
    resultPath,
    step,
    generation = AppState.dashboardRenderGeneration,
    requestController = null
) {
    const container = document.getElementById(containerId);
    const previousControl = AppState.containerRenderControllers.get(containerId);
    if (previousControl) {
        previousControl.detachParentAbort?.();
        previousControl.controller.abort();
    }

    const controller = new AbortController();
    let detachParentAbort = null;
    if (requestController) {
        if (requestController.signal.aborted) {
            controller.abort();
        } else {
            const abortFromParent = () => controller.abort();
            requestController.signal.addEventListener('abort', abortFromParent, { once: true });
            detachParentAbort = () => requestController.signal.removeEventListener('abort', abortFromParent);
        }
    }
    AppState.containerRenderControllers.set(containerId, { controller, detachParentAbort });

    const token = {};
    const context = {
        scope: 'dashboard',
        generation,
        resultPath,
        step,
        containerId,
        container,
        token,
        controller,
        requestController,
        analysisConditions: AppState.analysisConditions,
        polarView: snapshotPolarView(AppState.analysisConditions),
    };
    AppState.containerRenderTokens.set(containerId, token);
    if (container) container._activeRenderToken = token;
    ResultsWorkspace.plotStatus(context, 'loading');
    return context;
}

export function createFilePreviewRenderContext(previewContext, container) {
    const token = {};
    const context = {
        scope: 'file-preview',
        generation: previewContext.generation,
        controller: previewContext.controller,
        resultPath: previewContext.resultPath,
        analysisConditions: previewContext.analysisConditions,
        polarView: snapshotPolarView(previewContext.analysisConditions),
        containerId: container.id,
        container,
        token,
    };
    container._activeRenderToken = token;
    return context;
}

export function createBHRenderContext(container) {
    if (AppState.bhRenderController) AppState.bhRenderController.abort();
    const controller = new AbortController();
    const token = {};
    const generation = ++AppState.bhRenderGeneration;
    if (!container.id) container.id = `libBHPlot-${generation}`;
    const context = {
        scope: 'bh-library',
        generation,
        controller,
        containerId: container.id,
        container,
        token,
    };
    AppState.bhRenderController = controller;
    container._activeRenderToken = token;
    return context;
}

export function createResultPreviewRenderContext(loadContext, container) {
    const token = {};
    const context = {
        scope: 'result-load',
        resultLoadContext: loadContext,
        resultPath: loadContext.resultPath,
        analysisConditions: loadContext.analysisConditions || AppState.analysisConditions,
        polarView: snapshotPolarView(loadContext.analysisConditions || AppState.analysisConditions),
        containerId: container.id,
        container,
        token,
    };
    container._activeRenderToken = token;
    return context;
}

export function snapshotPolarView(analysisConditions) {
    const isPolar = analysisConditions?.coordinate_system === 'polar';
    const thetaRange = analysisConditions?.polar?.theta_range
        || analysisConditions?.theta_range
        || 0;
    return Object.freeze({
        isPolar,
        aspectLocked: AppState.polarAspectLocked,
        cartesianTransform: isPolar && AppState.polarCartesianTransform,
        fullModel: isPolar && AppState.polarFullModel,
        fullModelMultiplier: isPolar ? calculateFullModelMultiplier(thetaRange) : 1,
    });
}

export function ensureDashboardRenderContext(containerId, step, renderContext = null) {
    if (renderContext) return renderContext;
    return createDashboardRenderContext(
        containerId,
        getCurrentResultPath(),
        step,
        AppState.dashboardRenderGeneration
    );
}

export function isRenderContextCurrent(renderContext, container = null) {
    if (!renderContext) return true;
    const expectedContainer = renderContext.container;
    const target = container || expectedContainer;
    if (!target || target !== expectedContainer || !target.isConnected ||
        document.getElementById(renderContext.containerId) !== target ||
        target._activeRenderToken !== renderContext.token) {
        return false;
    }

    if (renderContext.scope === 'result-load') {
        return isResultLoadCurrent(renderContext.resultLoadContext) &&
               getCurrentResultPath() === renderContext.resultPath;
    }

    if (renderContext.scope === 'file-preview') {
        return !renderContext.controller.signal.aborted &&
               AppState.filePreviewGeneration === renderContext.generation &&
               AppState.filePreviewController === renderContext.controller &&
               AppState.filePreviewResultPath === renderContext.resultPath;
    }

    if (renderContext.scope === 'bh-library') {
        return !renderContext.controller.signal.aborted &&
               AppState.bhRenderGeneration === renderContext.generation &&
               AppState.bhRenderController === renderContext.controller;
    }

    return renderContext.scope === 'dashboard' &&
           !renderContext.controller.signal.aborted &&
           AppState.dashboardRenderGeneration === renderContext.generation &&
           AppState.containerRenderTokens.get(renderContext.containerId) === renderContext.token &&
           getCurrentResultPath() === renderContext.resultPath &&
           AppState.currentStep === renderContext.step;
}

export function assertRenderContextCurrent(renderContext, container = null) {
    if (!isRenderContextCurrent(renderContext, container)) {
        throw createAbortError('Plot render superseded');
    }
}

function purgeOwnedStaleRender(graphDiv, renderContext) {
    if (!graphDiv || !renderContext) return;
    if (graphDiv._preservePlot) return;
    if (graphDiv._plotlyRenderToken === renderContext.token ||
        graphDiv._activeRenderToken === renderContext.token) {
        purgePlotlyTree(graphDiv);
    }
}

export async function newPlotForRender(graphDiv, traces, layout, config, renderContext = null) {
    const previous=graphDiv._plotlyPending;
    let release;
    const pending=new Promise(resolve=>{release=resolve;});
    graphDiv._plotlyPending=pending;
    try {
        if(previous)await previous;
        // the graph is the container of the render or, where a tile has several, inside it
        if(renderContext&&!renderContext.container.contains(graphDiv))throw createAbortError('Plot container detached before Plotly commit');
        assertRenderContextCurrent(renderContext);
        return await commitPlotForRender(graphDiv,traces,layout,config,renderContext);
    } finally {
        release();
        if(graphDiv._plotlyPending===pending)delete graphDiv._plotlyPending;
    }
}

async function commitPlotForRender(graphDiv, traces, layout, config, renderContext = null) {
    assertRenderContextCurrent(renderContext);
    if (renderContext) graphDiv._plotlyRenderToken = renderContext.token;
    let plot;
    if (typeof FieldGPU !== 'undefined' && FieldGPU.has(graphDiv)) {FieldGPU.remove(graphDiv);graphDiv.replaceChildren();}
    try {
        const renderStarted = Date.now();
        layout = plotStyle(traces, layout, { tile: renderContext?.scope === 'dashboard', sameScale: AppState.polarAspectLocked !== false });
        plot = graphDiv._preservePlot && graphDiv._fullLayout && typeof Plotly.react === 'function'
            ? await Plotly.react(graphDiv, traces, layout, config)
            : await Plotly.newPlot(graphDiv, traces, layout, config);
        if (graphDiv.dataset) {graphDiv.dataset.renderMs = String(Date.now() - renderStarted);graphDiv.dataset.fieldBackend='plotly';delete graphDiv.dataset.pendingError;}
        recordMetric('plotly-commit',Date.now()-renderStarted,{container:graphDiv.id,step:renderContext?.step});
    } catch (error) {
        // Widget cleanup can run while Plotly is still constructing a graph.
        // If that detached graph later rejects, purge it regardless of token
        // ownership because no newer connected render can own this node.
        if (!graphDiv.isConnected) purgePlotlyTree(graphDiv);
        throw error;
    }
    if (!graphDiv.isConnected) {
        // cleanupPlotWidgetElement may already have removed both ownership
        // tokens before Plotly.newPlot resolves. A detached graph is always
        // disposable, so do not gate this purge on the old render token.
        purgePlotlyTree(graphDiv);
        throw createAbortError('Plot container detached during Plotly commit');
    }
    if (!isRenderContextCurrent(renderContext)) {
        purgeOwnedStaleRender(graphDiv, renderContext);
        throw createAbortError('Plot render superseded after Plotly commit');
    }
    ResultsWorkspace.plotStatus(renderContext, 'ready', traces);
    return plot;
}

export function discardStaleRender(container, renderContext) {
    if (!container || !renderContext) return;
    if (container._activeRenderToken === renderContext.token && !container._preservePlot) {
        preparePlotlyContainer(container);
    }
}

export function cleanupPlotWidgetElement(widgetEl) {
    if (!widgetEl) return;
    const content = widgetEl.querySelector('.plot-tile');
    const containerId = content?.dataset.containerId;
    const plotId = widgetEl.dataset.plotId || widgetEl.gridstackNode?.id ||
                   (containerId ? containerId.replace(/^container-/, '') : null);
    const container = containerId ? document.getElementById(containerId) : null;

    if (containerId) {
        AppState.containerRenderTokens.delete(containerId);
        const control = AppState.containerRenderControllers.get(containerId);
        if (control) {
            control.detachParentAbort?.();
            control.controller.abort();
            AppState.containerRenderControllers.delete(containerId);
        }
    }
    purgePlotlyTree(container || widgetEl);
    if (container) {
        delete container._activeRenderToken;
        delete container._plotlyRenderToken;
    }
    if (containerId) {
        delete AppState.plotZoomStates[containerId];
        delete lineProfileState[containerId];
        delete fluxLinkageState[containerId];
    }
    if (plotId) delete AppState.plotConfigs[plotId];
}
