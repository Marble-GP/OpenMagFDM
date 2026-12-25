// Page "Results".
import { initCustomSelect } from '../core/custom-select.js';
import { loadLibraries } from '../core/libraries.js';
import { recall } from '../core/remember.js';
import { AppState } from '../core/state.js';
import { updateFluxFilterInputs } from '../plots/flux-linkage.js';
import { setLineProfileField } from '../plots/line-profile.js';
import {
    addPlotWidget, clearDashboard, initializeDashboard, removePlot, showStandardPlots,
} from '../results/dashboard.js';
import { FieldMetrics } from '../results/field-metrics.js';
import { loadSelectedResult, reloadLoadedResult } from '../results/load-result.js';
import { pauseAnimation, playAnimation, preloadAllSteps, setStep } from '../results/playback.js';
import {
    applyPlotConfigs, closePlotConfigModal, openPlotConfigModal, resetAllPlotConfigs, selectPlotColor,
    toggleRangeInputs,
} from '../results/plot-config.js';
import {
    resetAllPlots, resetPlotZoom, toggleInteractionMode, togglePlotlyModeBar,
} from '../results/plot-interaction.js';
import {
    initPolarView, refreshAllPlots, toggleCartesianTransform, toggleFullModel,
    togglePolarAspectLock,
} from '../results/polar-view.js';
import { ResultImprovements } from '../results/result-notes.js';
import { resultsListed, updateCustomSelectDisplay } from '../shell/result-list.js';
import { ResultsWorkspace } from '../shell/results-workspace.js';

export const handlers = {
    FieldMetrics, ResultImprovements, addPlotWidget, applyPlotConfigs, clearDashboard,
    closePlotConfigModal, loadSelectedResult, openPlotConfigModal, pauseAnimation, playAnimation,
    preloadAllSteps, refreshAllPlots, reloadLoadedResult, removePlot, resetAllPlotConfigs,
    resetAllPlots, resetPlotZoom, selectPlotColor, setLineProfileField, setStep, showStandardPlots, togglePalette,
    toggleCartesianTransform, toggleFullModel, toggleInteractionMode, togglePlotlyModeBar,
    togglePolarAspectLock, toggleRangeInputs, updateFluxFilterInputs,
};

export async function init() {
    await loadLibraries('plotly', 'gridstack', 'geotiff', 'colorThemes', 'fluxFilter');
    const select = document.getElementById('resultSelect');
    initCustomSelect('result', select, {
        sync: () => updateCustomSelectDisplay(select.value),
        // While another result is loading, choosing the shown one again takes its place.
        choose: () => { if (ResultsWorkspace.isLoading() || select.value !== AppState.resultsData.currentResult) return loadSelectedResult(); },
    });
    initPolarView();
    initializeDashboard();
    FieldMetrics.mount();
    ResultsWorkspace.refresh();
}

export function enter() {
    ResultsWorkspace.address();
    void showSomeResult();
}

// Go on where the user left off: the result of the address, the last one, or else the newest.
async function showSomeResult() {
    const nothingChosen = () => !AppState.resultsData.currentResult && !ResultsWorkspace.isLoading() && !document.getElementById('resultSelect').value;
    if (!nothingChosen()) return;
    const asked = new URLSearchParams(location.search).get('result');
    await resultsListed();
    if (!nothingChosen()) return;
    const named = folder => folder && AppState.results.find(result => result.name === folder);
    if (asked && !named(asked)) { ResultsWorkspace.missing(asked); return; }
    const result = named(asked) || named(recall('result')) || AppState.results[0];
    if (!result) return;
    document.getElementById('resultSelect').value = result.path;
    updateCustomSelectDisplay(result.path);
    await loadSelectedResult();
}

// On a narrow screen the list of plots opens on demand.
function togglePalette(button) {
    const open = document.querySelector('.widget-palette').classList.toggle('open');
    button.setAttribute('aria-expanded', String(open));
}
