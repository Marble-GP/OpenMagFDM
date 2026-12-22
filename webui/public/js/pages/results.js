// Page "Results".
import { initCustomSelect } from '../core/custom-select.js';
import { loadLibraries } from '../core/libraries.js';
import { updateFluxFilterInputs } from '../plots/flux-linkage.js';
import { setLineProfileField } from '../plots/line-profile.js';
import { addPlotWidget, clearDashboard, initializeDashboard, removePlot } from '../results/dashboard.js';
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
    initPolarAspectLock, refreshAllPlots, toggleCartesianTransform, toggleFullModel,
    togglePolarAspectLock,
} from '../results/polar-view.js';
import { ResultImprovements } from '../results/result-notes.js';
import { updateCustomSelectDisplay } from '../shell/result-list.js';
import { ResultsWorkspace } from '../shell/results-workspace.js';

export const handlers = {
    FieldMetrics, ResultImprovements, addPlotWidget, applyPlotConfigs, clearDashboard,
    closePlotConfigModal, loadSelectedResult, openPlotConfigModal, pauseAnimation, playAnimation,
    preloadAllSteps, refreshAllPlots, reloadLoadedResult, removePlot, resetAllPlotConfigs,
    resetAllPlots, resetPlotZoom, selectPlotColor, setLineProfileField, setStep,
    toggleCartesianTransform, toggleFullModel, toggleInteractionMode, togglePlotlyModeBar,
    togglePolarAspectLock, toggleRangeInputs, updateFluxFilterInputs,
};

export async function init() {
    await loadLibraries('plotly', 'gridstack', 'geotiff', 'colorThemes', 'fluxFilter');
    const select = document.getElementById('resultSelect');
    initCustomSelect('result', select, {
        sync: () => updateCustomSelectDisplay(select.value),
        choose: () => select.dispatchEvent(new Event('change')),
    });
    initPolarAspectLock();
    initializeDashboard();
    FieldMetrics.mount();
    ResultsWorkspace.refresh();
}
