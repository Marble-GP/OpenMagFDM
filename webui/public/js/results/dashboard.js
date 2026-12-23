// Dashboard grid, plot palette and the render queue.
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
import { renderForceXTime, renderForceYTime, renderTorqueTime } from '../plots/forces.js';
import { renderStepInputImage } from '../plots/images.js';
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
    az_heatmap: { name: 'Az Heatmap', render: renderAzHeatmap },
    jz_distribution: { name: 'Jz Distribution', render: renderJzDistribution },
    b_magnitude: { name: '|B| Distribution', render: renderBMagnitude },
    h_magnitude: { name: '|H| Distribution', render: renderHMagnitude },
    mu_distribution: { name: 'Permeability', render: renderMuDistribution },
    energy_density: { name: 'Energy Density', render: renderEnergyDensity },
    az_boundary: { name: 'Field Lines (on Material)', render: renderAzBoundary },
    az_edge: { name: 'Field Lines (on Edge)', render: renderAzEdge },
    step_input_image: { name: 'Step Input Image', render: renderStepInputImage },
    coarsening_mask: { name: 'Coarsening Mask', render: renderCoarseningMask },
    fem_mesh: { name: 'FEM Mesh', render: renderFemMesh },
    line_profile: { name: 'Line Profile', render: renderLineProfile },
    flux_linkage_interactive: { name: 'Flux Linkage', render: renderFluxLinkageInteractive },
    force_x_time: { name: 'Force X-axis', render: renderForceXTime },
    force_y_time: { name: 'Force Y-axis', render: renderForceYTime },
    torque_time: { name: 'Torque', render: renderTorqueTime },
    energy_time: { name: 'Magnetic Energy', render: renderEnergyTime },
    virtual_work: { name: 'Virtual Work (dW/dx)', render: renderVirtualWork },
    flux_linkage_time: { name: 'Flux Linkage Timeline', render: renderFluxLinkageTime },
    back_emf_time: { name: 'Back-EMF Timeline', render: renderBackEMFTime }
};

let plotIdCounter = 0;

export function initializeDashboard() {
    if (AppState.gridStack) return; // Already initialized

    const grid = GridStack.init({
        cellHeight: 150,
        minRow: 2,
        column: 12,
        acceptWidgets: true,
        removable: false,
        float: true,
        handle: '.plot-header'  // Only allow dragging from header bar
    }, '#dashboard-grid');

    AppState.gridStack = grid;

    // Setup resize event handler for Plotly plots
    grid.on('resizestop', (_event, element) => {
        // Find the plot container inside the resized widget
        const plotContainer = element.querySelector('.plot-container');
        if (plotContainer && plotContainer._fullLayout) {
            // Get new container size
            const newSize = getContainerSize(plotContainer);

            // Update Plotly layout with new dimensions
            try {
                Plotly.relayout(plotContainer, {
                    width: newSize.width,
                    height: newSize.height
                });
                console.log(`Resized plot ${plotContainer.id} to ${newSize.width}x${newSize.height}`);
            } catch (error) {
                console.error('Error resizing plot:', error);
            }
        }
    });

    // Setup palette drag and drop
    setupPaletteDragDrop();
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

            addPlotWidget(plotType, x, y, 4, 3);
        }
    });
}

// Add plot widget to dashboard
export async function addPlotWidget(plotType, x = 0, y = 0, w = 4, h = 3) {
    if (!ResultsWorkspace.canAddPlot()) return;
    const plotDef = plotDefinitions[plotType];
    if (!plotDef) {
        console.error(`Unknown plot type: ${plotType}`);
        return;
    }

    const plotId = `plot-${plotIdCounter++}`;
    const containerId = `container-${plotId}`;

    // Create widget content with control buttons and SVG icons
    const content = `
        <div class="grid-stack-item-content" data-plot-type="${plotType}" data-container-id="${containerId}">
            <div class="plot-header">
                <span>${plotDef.name}</span>
                <div class="plot-controls">
                    <button class="interaction-mode-btn" data-plot-id="${plotId}" data-container-id="${containerId}" data-mode="disabled" title="Mode: Move" onclick="toggleInteractionMode('${plotId}', '${containerId}', this)">
                        <img src="/icon/window.svg" alt="Move" style="width: 14px; height: 14px; vertical-align: middle; filter: brightness(0) invert(1);">
                    </button>
                    <button class="reset-zoom-btn" title="Reset Zoom" onclick="resetPlotZoom('${containerId}')">
                        <img src="/icon/reset.svg" alt="Reset" style="width: 14px; height: 14px; vertical-align: middle; filter: brightness(0) invert(1);">
                    </button>
                    <button class="remove-plot-btn" title="Remove" onclick="removePlot('${plotId}')">
                        <img src="/icon/remove.svg" alt="Remove" style="width: 14px; height: 14px; vertical-align: middle; filter: brightness(0) invert(1);">
                    </button>
                </div>
            </div>
            <div class="plot-source" data-state="loading">Waiting for data…</div>
            <div class="plot-container" id="${containerId}">
                <div style="text-align: center; padding: 20px; color: #999;">Loading...</div>
            </div>
        </div>
    `;

    // Add to GridStack
    const widget = AppState.gridStack.addWidget({
        x: x,
        y: y,
        w: w,
        h: h,
        content: content,
        id: plotId
    });

    // Set data attributes on the grid-stack-item element for Plot Configure
    if (widget) {
        widget.setAttribute('data-plot-id', plotId);
        widget.setAttribute('data-plot-type', plotType);
    }
    ResultsWorkspace.refresh();

    // Set initial tile movability (default is move mode, so movable is true)
    if (widget && AppState.gridStack) {
        AppState.gridStack.movable(widget, true);
        console.log(`Widget ${plotId} added with tile movable: true`);
    }

    // Check if result is selected
    if (!AppState.resultsData.currentResult) {
        console.error('addPlotWidget: No result selected');
        const container = document.getElementById(containerId);
        if (container) {
            showPlotMessage(container, '<p style="color:red; padding:20px;">Please select a result first</p>');
        }
        return;
    }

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
                    showPlotMessage(retryContainer, `<p style="color:red; padding:20px;">Error: ${error.message}</p>`, renderContext);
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
            showPlotMessage(container, `<p style="color:red; padding:20px;">Error: ${error.message}</p>`, renderContext);
        }
    }, 100);
}

export function removePlot(plotId) {
    const items = AppState.gridStack.engine.nodes;
    const item = items.find(n => n.id === plotId);
    if (item && item.el) {
        cleanupPlotWidgetElement(item.el);
        AppState.gridStack.removeWidget(item.el);
    }
    ResultsWorkspace.refresh();
}

async function runDashboardRenderRequest(request) {
    if (request.controller.signal.aborted ||
        request.generation !== AppState.dashboardRenderGeneration ||
        request.resultPath !== getCurrentResultPath() ||
        request.step !== AppState.currentStep) {
        return;
    }

    const contentElements = Array.from(
        document.querySelectorAll('.grid-stack-item-content[data-plot-type]')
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
                `<p style="color:red; padding:20px;">Error: ${error.message}</p>`,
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
    ResultsWorkspace.refresh();
}
