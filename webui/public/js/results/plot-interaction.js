// Plot tools: zoom, pan, reset and the Plotly mode bar.
import { AppState } from '../core/state.js';
import { plotDefinitions } from './dashboard.js';
import { refreshAllPlots } from './polar-view.js';
import { fluxLinkageState, lineProfileState } from './probe-state.js';

export function toggleInteractionMode(plotId, containerId, button) {
    const container = document.getElementById(containerId);
    if (!container) {
        console.warn('Container not found');
        return;
    }

    // Find the actual Plotly container (may be in sub-container for special plots)
    let plotlyContainers = [];
    if (container.data && container.layout) {
        // Direct Plotly plot
        plotlyContainers.push(container);
    } else {
        // Check for special plots with sub-containers
        if (container._lineProfileImageDiv) {
            plotlyContainers.push(container._lineProfileImageDiv);
        }
        if (container._fluxLinkagePlotDiv) {
            plotlyContainers.push(container._fluxLinkagePlotDiv);
        }
        // Also check for sub-divs with Plotly data
        const subDivs = container.querySelectorAll('div[id]');
        subDivs.forEach(div => {
            if (div.data && div.layout && !plotlyContainers.includes(div)) {
                plotlyContainers.push(div);
            }
        });
    }

    if (plotlyContainers.length === 0) {
        console.warn('No Plotly plot found in container');
        return;
    }

    const currentMode = button.dataset.mode;
    let newMode, newIcon, newTitle, dragmode, tileMovable;

    if (currentMode === 'zoom') {
        // Zoom -> Pan
        newMode = 'pan';
        newIcon = '/icon/pan.svg';
        newTitle = 'Mode: Pan';
        dragmode = 'pan';
        tileMovable = false;
    } else if (currentMode === 'pan') {
        // Pan -> Move (disabled)
        newMode = 'disabled';
        newIcon = '/icon/window.svg';
        newTitle = 'Mode: Move';
        dragmode = false;
        tileMovable = true;
    } else {
        // Move -> Zoom
        newMode = 'zoom';
        newIcon = '/icon/zoom.svg';
        newTitle = 'Mode: Zoom';
        dragmode = 'zoom';
        tileMovable = false;
    }

    button.dataset.mode = newMode;
    button.title = newTitle;

    // Update button icon
    const img = button.querySelector('img');
    if (img) {
        img.src = newIcon;
    }

    // Update Plotly dragmode for all found containers
    plotlyContainers.forEach(plotContainer => {
        Plotly.relayout(plotContainer, { dragmode: dragmode }).catch(err => {
            console.error('Failed to update drag mode:', err);
        });
    });

    // Update GridStack tile movability
    const widgetEl = container.closest('.grid-stack-item');
    if (widgetEl && AppState.gridStack) {
        AppState.gridStack.movable(widgetEl, tileMovable);
    }
}

function resetInteractionMode(containerId) {
    const container = document.getElementById(containerId);
    if (!container) return;

    // Find the interaction mode button
    const contentElement = container.closest('.grid-stack-item-content');
    if (!contentElement) return;

    const button = contentElement.querySelector('.interaction-mode-btn');
    if (!button) return;

    // Reset to Move mode (disabled)
    button.dataset.mode = 'disabled';
    button.title = 'Mode: Move';

    // Update button icon
    const img = button.querySelector('img');
    if (img) {
        img.src = '/icon/window.svg';
    }

    // Update Plotly dragmode to false (allows tile movement)
    if (container._fullLayout || container.layout) {
        Plotly.relayout(container, { dragmode: false }).catch(err => {
            console.error('Failed to reset drag mode:', err);
        });
    }

    // Enable GridStack tile movability
    const widgetEl = container.closest('.grid-stack-item');
    if (widgetEl && AppState.gridStack) {
        AppState.gridStack.movable(widgetEl, true);
    }
}

export function resetPlotZoom(containerId) {
    const container = document.getElementById(containerId);
    if (!container) return;

    // Clear saved zoom state
    delete AppState.plotZoomStates[containerId];

    // Reset interaction mode to Move
    resetInteractionMode(containerId);

    // Find plot type from parent element and re-render to reset
    const contentElement = container.closest('.grid-stack-item-content');
    if (contentElement) {
        const plotType = contentElement.dataset.plotType;
        const plotDef = plotDefinitions[plotType];

        // Reset special widget states
        if (plotType === 'line_profile' && lineProfileState[containerId]) {
            lineProfileState[containerId].startPoint = null;
            lineProfileState[containerId].endPoint = null;
            lineProfileState[containerId].selectingStart = true;
            lineProfileState[containerId].zoomRange = null;  // Reset zoom
        }
        if (plotType === 'flux_linkage_interactive' && fluxLinkageState[containerId]) {
            fluxLinkageState[containerId].startPoint = null;
            fluxLinkageState[containerId].endPoint = null;
            fluxLinkageState[containerId].selectingStart = true;
            fluxLinkageState[containerId].fluxValue = null;
            fluxLinkageState[containerId].zoomRange = null;  // Reset zoom
        }

        if (plotDef && plotDef.render) {
            // Re-render the plot to reset to initial state
            plotDef.render(containerId, AppState.currentStep).catch(err => {
                console.error('Plot re-render error:', err);
            });
            return;
        }
    }

    // Fallback to relayout method (for plots without render function)
    if (container._fullLayout || container.layout) {
        Plotly.relayout(container, {
            'xaxis.autorange': true,
            'yaxis.autorange': true
        }).catch(err => {
            console.error('Plotly reset zoom error:', err);
        });
    }
}

export function resetAllPlots() {
    const containers = document.querySelectorAll('.plot-container[id^="container-"]');
    containers.forEach(container => {
        // Clear saved zoom state
        if (container.id) {
            delete AppState.plotZoomStates[container.id];
        }

        // Reset interaction mode to Move
        resetInteractionMode(container.id);

        // Find plot type from parent element and re-render to reset
        const contentElement = container.closest('.grid-stack-item-content');
        if (contentElement) {
            const plotType = contentElement.dataset.plotType;
            const plotDef = plotDefinitions[plotType];

            if (plotDef && plotDef.render) {
                // Re-render the plot to reset to initial state
                plotDef.render(container.id, AppState.currentStep).catch(err => {
                    console.error('Plot re-render error:', err);
                });
                return;
            }
        }

        // Fallback to relayout method (for plots without render function)
        if (container._fullLayout || container.layout) {
            Plotly.relayout(container, {
                'xaxis.autorange': true,
                'yaxis.autorange': true
            }).catch(err => {
                console.error('Plotly reset zoom error:', err);
            });
        }
    });
}

export function togglePlotlyModeBar(show) {
    AppState.showPlotlyModeBar = show;
    // Re-render through the same serialized generation/controller pipeline as
    // step and result changes. Direct relayout().then(react) can otherwise
    // recreate Plotly resources after a widget has already been removed.
    refreshAllPlots();
}
