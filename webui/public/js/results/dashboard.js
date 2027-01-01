// Dashboard grid, plot palette and the render queue.
import { recall, remember } from '../core/remember.js';
import { AppState } from '../core/state.js';
import { renderCoarseningMask } from '../plots/coarsening-mask.js';
import { renderEnergyTime, renderVirtualWork } from '../plots/energy.js';
import { renderFemMesh } from '../plots/fem-mesh.js';
import { renderAzBoundary, renderAzEdge } from '../plots/field-lines.js';
import {
    renderAzHeatmap, renderBMagnitude, renderEnergyDensity, renderHMagnitude, renderJzDistribution,
    renderMuDistribution,
} from '../plots/field-maps.js';
import { renderBackEMFTime, renderFluxLinkageTime } from '../plots/flux-linkage.js';
import { renderFluxLinkageInteractive } from '../plots/flux-probe.js';
import { loadForceData, renderForceXTime, renderForceYTime, renderTorqueTime } from '../plots/forces.js';
import { renderStepInputImage } from '../plots/images.js';
import { renderIronLoss, renderIronLossDensity, renderIronLossHarmonics } from '../plots/iron-loss.js';
import { renderLineProfile } from '../plots/line-profile.js';
import { getContainerSize } from '../plots/plotly-base.js';
import { getCurrentResultPath } from './field-data.js';
import { pauseAnimation } from './playback.js';
import {
    assertRenderContextCurrent, cleanupPlotWidgetElement, createDashboardRenderContext,
    discardStaleRender, invalidateDashboardRenders, isRenderContextCurrent, showPlotMessage,
} from './render-context.js';
import { ResultsWorkspace } from '../shell/results-workspace.js';

// Plot definitions
export const plotDefinitions = {
    az_heatmap: { name: 'Vector potential Az', render: renderAzHeatmap },
    jz_distribution: { name: 'Current density Jz', render: renderJzDistribution },
    b_magnitude: { name: 'Flux density |B|', render: renderBMagnitude },
    h_magnitude: { name: 'Field strength |H|', render: renderHMagnitude },
    mu_distribution: { name: 'Permeability', render: renderMuDistribution },
    energy_density: { name: 'Energy density', render: renderEnergyDensity },
    az_boundary: { name: 'Field lines on the materials', render: renderAzBoundary },
    az_edge: { name: 'Field lines on the edges', render: renderAzEdge },
    step_input_image: { name: 'Input image', render: renderStepInputImage },
    coarsening_mask: { name: 'Coarsening mask', render: renderCoarseningMask },
    fem_mesh: { name: 'FEM mesh', render: renderFemMesh },
    line_profile: { name: 'Line profile', render: renderLineProfile },
    flux_linkage_interactive: { name: 'Flux between two points', render: renderFluxLinkageInteractive },
    force_x_time: { name: 'Force X', render: renderForceXTime },
    force_y_time: { name: 'Force Y', render: renderForceYTime },
    torque_time: { name: 'Torque', render: renderTorqueTime },
    energy_time: { name: 'Magnetic energy', render: renderEnergyTime },
    virtual_work: { name: 'Virtual work (dW/dx)', render: renderVirtualWork },
    flux_linkage_time: { name: 'Flux linkage', render: renderFluxLinkageTime },
    back_emf_time: { name: 'Back-EMF', render: renderBackEMFTime },
    iron_loss: { name: 'Iron loss', render: renderIronLoss },
    iron_loss_harmonics: { name: 'Iron loss by harmonic', render: renderIronLossHarmonics },
    iron_loss_density: { name: 'Iron loss density', render: renderIronLossDensity }
};

let plotIdCounter = 0;
const COLUMNS = 12;

export function initializeDashboard() {
    if (AppState.gridStack) return; // Already initialized

    const grid = GridStack.init({
        cellHeight: 150,
        minRow: 2,
        column: COLUMNS,
        oneColumnSize: 560,  // beside the open assistant two plots still fit
        acceptWidgets: true,
        removable: false,
        float: true,
        handle: '.plot-header'  // Only allow dragging from header bar
    }, '#dashboard-grid');

    AppState.gridStack = grid;
    grid.on('change', keepLayout);

    // Setup palette drag and drop
    setupPaletteDragDrop();
}

// A plot follows the size of its tile: after a resize, with the window and with the assistant panel.
const resized = new Set();
let resizeTimer;
const sizeWatch = new ResizeObserver(entries => {
    for (const entry of entries) resized.add(entry.target);
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => {
        for (const container of resized) {
            resized.delete(container);
            const { width, height } = container.getBoundingClientRect();
            if (!container.isConnected) { sizeWatch.unobserve(container); continue; }
            if (width < 50 || height < 50 || !container._fullLayout) continue; // hidden page, or not drawn yet
            const size = getContainerSize(container), { width: drawn, height: drawnHeight } = container._fullLayout;
            if (Math.abs(size.width - drawn) < 2 && Math.abs(size.height - drawnHeight) < 2) continue;
            Plotly.relayout(container, size).catch(error => console.error('Error resizing plot:', error));
        }
    }, 120);
});

// The plots and their places are kept for the next visit, as they are in the full width of the grid. The
// standard plots are not: until someone changes them, they follow the result.
let arranging = false, standard = null;     // standard: the layout of the standard plots nobody has changed
const layout = () => AppState.gridStack.engine.nodes.filter(node => node.el?.dataset.plotType)
    .map(({ el, x, y, w, h }) => ({ type: el.dataset.plotType, x, y, w, h })).sort((a, b) => a.y - b.y || a.x - b.x);
function keepLayout() {
    const grid = AppState.gridStack;
    if (arranging || !grid || grid.getColumn() !== COLUMNS) return;
    const plots = layout();
    if (JSON.stringify(plots) === standard) return;
    standard = null;
    remember('plots', plots);
}
// A plot came or went.
function plotsChanged() {
    standard = null;
    const grid = AppState.gridStack, columns = grid?.getColumn();
    if (!grid || arranging || columns === COLUMNS) keepLayout();
    else {
        // In one column the choice of the plots counts too, with their places in the full width.
        arranging = true;
        try {
            grid.column(COLUMNS);
            remember('plots', layout());
            grid.column(columns);
        } finally { arranging = false; }
    }
    ResultsWorkspace.refresh();
}

// Flux density, field lines and, over several steps, what the machine does: its torque or its force.
async function standardPlots() {
    const result = getCurrentResultPath();
    if (AppState.results.find(entry => entry.path === result)?.steps === 0) return [{ type: 'fem_mesh', x: 0, y: 0, w: 12, h: 4 }];
    const plots = [{ type: 'b_magnitude', x: 0, y: 0, w: 6, h: 3 }, { type: 'az_boundary', x: 6, y: 0, w: 6, h: 3 }];
    if (AppState.totalSteps <= 1) return plots;
    const rows = (await Promise.all([1, AppState.totalSteps].map(step => loadForceData(step, result)))).flatMap(data => data?.materials || []);
    if (!rows.length) return plots;
    const largest = key => Math.max(...rows.map(row => Math.abs(row[key])));
    const type = AppState.isPolarCoordinates ? 'torque_time' : largest('force_x') > largest('force_y') ? 'force_x_time' : 'force_y_time';
    return [...plots, { type, x: 0, y: 3, w: 12, h: 2 }];
}

// Brings the dashboard to these plots; one that is there already stays, with its settings.
function arrange(plots, own) {
    // placed in the full width: a grid of one column then stacks them in the order of reading
    const grid = AppState.gridStack, columns = grid.getColumn();
    const there = grid.engine.nodes.filter(node => node.el?.dataset.plotType), wanted = new Set(plots.map(plot => plot.type));
    arranging = true;
    try {
        if (columns !== COLUMNS) grid.column(COLUMNS);
        for (const { el } of there) if (!wanted.has(el.dataset.plotType)) removeTile(el);
        const present = new Set(there.map(node => node.el.dataset.plotType));
        for (const { type, x, y, w, h } of plots) if (plotDefinitions[type] && !present.has(type)) insertPlot(type, x, y, w, h);
        standard = own ? null : JSON.stringify(layout());
        if (columns !== COLUMNS) grid.column(columns);
    } finally { arranging = false; }
    ResultsWorkspace.refresh();
}

let opened = false;
// The first result of a visit brings the plots of the last one, else the standard ones, which then follow the
// result until someone changes them. The caller draws them.
export async function openPlots() {
    if (!AppState.gridStack || opened && !standard) return;
    const result = getCurrentResultPath(), kept = opened ? null : recall('plots'), own = Array.isArray(kept) && kept.length > 0;
    const plots = own ? kept : await standardPlots();
    if (result !== getCurrentResultPath() || opened && !standard) return;
    if (opened || !AppState.gridStack.engine.nodes.length) arrange(plots, own);
    opened = true;
}

export async function showStandardPlots() {
    if (!ResultsWorkspace.canAddPlot()) return;
    const result = getCurrentResultPath(), plots = await standardPlots();
    if (result !== getCurrentResultPath()) return;
    clearDashboard();
    remember('plots', null);
    arrange(plots, false);
    await updateAllPlots();
}

// Setup drag and drop for palette items
function setupPaletteDragDrop() {
    const paletteItems = document.querySelectorAll('.palette-item');
    const canvas = document.querySelector('#dashboard-grid');

    paletteItems.forEach(item => {
        item.tabIndex = 0;
        item.setAttribute('role', 'button');
        item.setAttribute('aria-label', `Add ${plotDefinitions[item.dataset.plotType]?.name || 'plot'}`);
        item.addEventListener('click', () => addPlotWidget(item.dataset.plotType));
        item.addEventListener('keydown', e => {
            if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault();
                addPlotWidget(item.dataset.plotType);
            }
        });
        item.addEventListener('dragstart', (e) => {
            if (!ResultsWorkspace.canAddPlot()) {
                e.preventDefault();
                return;
            }
            e.dataTransfer.effectAllowed = 'copy';
            e.dataTransfer.setData('text/plain', item.dataset.plotType);
            e.dataTransfer.setData('plot-type', item.dataset.plotType);
            item.classList.add('dragging');
        });

        item.addEventListener('dragend', () => {
            item.classList.remove('dragging');
        });
    });

    // Canvas drop events
    canvas.addEventListener('dragover', (e) => {
        e.preventDefault();
        e.dataTransfer.dropEffect = 'copy';
    });

    canvas.addEventListener('drop', (e) => {
        e.preventDefault();
        const plotType = e.dataTransfer.getData('plot-type') || e.dataTransfer.getData('text/plain');

        if (plotType && plotDefinitions[plotType]) {
            // Calculate drop position
            const rect = canvas.getBoundingClientRect();
            const x = Math.floor((e.clientX - rect.left) / (rect.width / 12));
            const y = Math.floor((e.clientY - rect.top) / 150);

            addPlotWidget(plotType, x, y);
        }
    });
}

// A tile for a plot, still empty; without a place it takes the first free one.
function insertPlot(plotType, x, y, w, h) {
    const plotDef = plotDefinitions[plotType];
    const plotId = `plot-${plotIdCounter++}`;
    const containerId = `container-${plotId}`;

    // Create widget content with control buttons and SVG icons
    const content = `
        <div class="plot-tile" data-plot-type="${plotType}" data-container-id="${containerId}">
            <div class="plot-header">
                <strong>${plotDef.name}</strong>
                <span class="plot-source" data-state="loading">Loading…</span>
                <div class="plot-controls">
                    <button class="interaction-mode-btn" data-plot-id="${plotId}" data-container-id="${containerId}" data-mode="disabled" title="Mode: Move" onclick="toggleInteractionMode('${plotId}', '${containerId}', this)">
                        <img src="/icon/window.svg" alt="Move">
                    </button>
                    <button class="reset-zoom-btn" title="Reset zoom" onclick="resetPlotZoom('${containerId}')">
                        <img src="/icon/reset.svg" alt="Reset">
                    </button>
                    <button class="remove-plot-btn" title="Remove" onclick="removePlot('${plotId}')">
                        <img src="/icon/remove.svg" alt="Remove">
                    </button>
                </div>
            </div>
            <div class="plot-container" id="${containerId}"></div>
        </div>
    `;

    // Add to GridStack
    const widget = AppState.gridStack.addWidget({
        ...(x === undefined ? { autoPosition: true } : { x, y }),
        w: w,
        h: h,
        content: content,
        id: plotId
    });

    // Set data attributes on the grid-stack-item element for Plot Configure
    if (widget) {
        widget.setAttribute('data-plot-id', plotId);
        widget.setAttribute('data-plot-type', plotType);
        // Set initial tile movability (default is move mode, so movable is true)
        AppState.gridStack.movable(widget, true);
    }
    const container = document.getElementById(containerId);
    if (container) sizeWatch.observe(container);
    return containerId;
}

// Add plot widget to dashboard
export async function addPlotWidget(plotType, x, y, w = 6, h = 3) {
    if (!ResultsWorkspace.canAddPlot()) return;
    const plotDef = plotDefinitions[plotType];
    if (!plotDef) {
        console.error(`Unknown plot type: ${plotType}`);
        return;
    }
    const containerId = insertPlot(plotType, x, y, w, h);
    plotsChanged();
    document.getElementById(containerId)?.closest('.grid-stack-item').scrollIntoView({ block: 'nearest' });

    // Render plot after GridStack layout is complete
    setTimeout(async () => {
        const container = document.getElementById(containerId);
        if (!container) {
            console.error(`addPlotWidget: Container not found: ${containerId}`);
            return;
        }

        const rect = container.getBoundingClientRect();
        console.log(`addPlotWidget: Container size: ${rect.width}x${rect.height}`);

        if (rect.width < 50 || rect.height < 50) {
            console.warn(`addPlotWidget: Container size too small, retrying...`);
            setTimeout(async () => {
                const retryContainer = document.getElementById(containerId);
                if (!retryContainer) return;
                const step = AppState.currentStep;
                const renderContext = createDashboardRenderContext(containerId, getCurrentResultPath(), step);
                try {
                    console.log(`addPlotWidget: Rendering ${plotType} in ${containerId} for step ${step}`);
                    await plotDef.render(containerId, step, renderContext);
                    assertRenderContextCurrent(renderContext, retryContainer);
                    console.log(`addPlotWidget: Successfully rendered ${plotType}`);
                } catch (error) {
                    if ((error && error.name === 'AbortError') || !isRenderContextCurrent(renderContext, retryContainer)) {
                        discardStaleRender(retryContainer, renderContext);
                        return;
                    }
                    console.error(`Error rendering ${plotType}:`, error);
                    console.error('Error stack:', error.stack);
                    showPlotMessage(retryContainer, `<p class="plot-message" data-state="error">Error: ${error.message}</p>`, renderContext);
                }
            }, 200);
            return;
        }

        const step = AppState.currentStep;
        const renderContext = createDashboardRenderContext(containerId, getCurrentResultPath(), step);
        try {
            console.log(`addPlotWidget: Rendering ${plotType} in ${containerId} for step ${step}`);
            await plotDef.render(containerId, step, renderContext);
            assertRenderContextCurrent(renderContext, container);
            console.log(`addPlotWidget: Successfully rendered ${plotType}`);
        } catch (error) {
            if ((error && error.name === 'AbortError') || !isRenderContextCurrent(renderContext, container)) {
                discardStaleRender(container, renderContext);
                return;
            }
            console.error(`Error rendering ${plotType}:`, error);
            console.error('Error stack:', error.stack);
            showPlotMessage(container, `<p class="plot-message" data-state="error">Error: ${error.message}</p>`, renderContext);
        }
    }, 100);
}

function removeTile(element) {
    cleanupPlotWidgetElement(element);
    AppState.gridStack.removeWidget(element);
}
export function removePlot(plotId) {
    const item = AppState.gridStack.engine.nodes.find(node => node.id === plotId);
    if (item?.el) removeTile(item.el);
    plotsChanged();
}

async function runDashboardRenderRequest(request) {
    if (request.controller.signal.aborted ||
        request.generation !== AppState.dashboardRenderGeneration ||
        request.resultPath !== getCurrentResultPath() ||
        request.step !== AppState.currentStep) {
        return;
    }

    const contentElements = Array.from(
        document.querySelectorAll('.plot-tile[data-plot-type]')
    );
    console.log(`updateAllPlots: Found ${contentElements.length} plots, currentStep=${request.step}`);

    for (const contentElement of contentElements) {
        if (request.controller.signal.aborted ||
            request.generation !== AppState.dashboardRenderGeneration ||
            request.resultPath !== getCurrentResultPath() ||
            request.step !== AppState.currentStep) break;

        const plotType = contentElement.dataset.plotType;
        const containerId = contentElement.dataset.containerId;
        const container = document.getElementById(containerId);
        const plotDefinition = plotDefinitions[plotType];

        if (!plotDefinition) {
            console.warn(`updateAllPlots: Skipping invalid plot type: ${plotType}`);
            continue;
        }
        if (!container || !container.isConnected ||
            contentElement.dataset.containerId !== container.id) {
            console.warn(`updateAllPlots: Container not available: ${containerId}`);
            continue;
        }

        const renderContext = createDashboardRenderContext(
            containerId,
            request.resultPath,
            request.step,
            request.generation,
            request.controller
        );
        try {
            console.log(`updateAllPlots: Rendering ${plotType} in ${containerId} for step ${request.step}`);
            await plotDefinition.render(containerId, request.step, renderContext);
            if (!isRenderContextCurrent(renderContext, container)) {
                discardStaleRender(container, renderContext);
                if (request.controller.signal.aborted ||
                    request.generation !== AppState.dashboardRenderGeneration ||
                    request.resultPath !== getCurrentResultPath() ||
                    request.step !== AppState.currentStep) break;
                // A removed/re-rendered container is local staleness; it must
                // not prevent the remaining widgets in this request rendering.
                continue;
            }
            console.log(`updateAllPlots: Successfully rendered ${plotType}`);
        } catch (error) {
            if ((error && error.name === 'AbortError') ||
                !isRenderContextCurrent(renderContext, container)) {
                discardStaleRender(container, renderContext);
                if (request.controller.signal.aborted ||
                    request.generation !== AppState.dashboardRenderGeneration ||
                    request.resultPath !== getCurrentResultPath() ||
                    request.step !== AppState.currentStep) break;
                continue;
            }
            console.error(`Error updating ${plotType}:`, error);
            console.error('Error stack:', error.stack);
            showPlotMessage(
                container,
                `<p class="plot-message" data-state="error">Error: ${error.message}</p>`,
                renderContext
            );
        }
    }
}

export function updateAllPlots() {
    const resultPath = getCurrentResultPath();
    if (!resultPath) {
        console.log('updateAllPlots: No result selected');
        return Promise.resolve();
    }

    if (AppState.dashboardRenderController) AppState.dashboardRenderController.abort();
    for (const control of AppState.containerRenderControllers.values()) {
        control.detachParentAbort?.();
        control.controller.abort();
    }
    AppState.containerRenderControllers.clear();

    const controller = new AbortController();
    AppState.dashboardRenderController = controller;
    const request = {
        generation: ++AppState.dashboardRenderGeneration,
        resultPath,
        step: AppState.currentStep,
        controller,
    };
    {
        ResultsWorkspace.invalidatePlots();
        ResultsWorkspace.refresh();
    }
    const queued = AppState.dashboardRenderQueue
        .catch(error => console.error('Previous dashboard render failed:', error))
        .then(() => runDashboardRenderRequest(request))
        .finally(() => {
            if (AppState.dashboardRenderController === controller) {
                AppState.dashboardRenderController = null;
            }
        });
    AppState.dashboardRenderQueue = queued;
    return queued;
}

export function clearDashboard() {
    if (AppState.gridStack) {
        pauseAnimation();
        invalidateDashboardRenders('dashboard cleared');
        document.querySelectorAll('#dashboard-grid .grid-stack-item')
            .forEach(cleanupPlotWidgetElement);
        AppState.containerRenderTokens.clear();
        AppState.gridStack.removeAll();
    }
    plotsChanged();
}
