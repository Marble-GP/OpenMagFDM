// Load the selected result: metadata, quick preview, log and plots.
import { resultLabel } from '../core/names.js';
import { remember } from '../core/remember.js';
import { AppState } from '../core/state.js';
import { showStatus } from '../core/ui.js';
import { clearCoarseningMaskCache, getCoarseningMaskArray } from '../plots/coarsening-mask.js';
import { plotHeatmap } from '../plots/plotly-base.js';
import { openPlots, updateAllPlots } from './dashboard.js';
import { clearFieldDataCache, invalidateFieldLoads } from './field-cache.js';
import { loadFieldData, updateExportFormatBadge } from './field-data.js';
import { calculateMagneticField, flipVertical } from './field-math.js';
import { pauseAnimation } from './playback.js';
import { updatePolarControls } from './polar-view.js';
import {
    assertResultLoadCurrent, createResultPreviewRenderContext, invalidateDashboardRenders,
    isResultLoadCurrent, showPlotMessage,
} from './render-context.js';
import { ResultImprovements } from './result-notes.js';
import { updateCustomSelectDisplay } from '../shell/result-list.js';
import { ResultsWorkspace } from '../shell/results-workspace.js';

export async function loadSelectedResult({ refreshData = false, preserveStep = false } = {}) {
    const select = document.getElementById('resultSelect');
    const resultPath = select.value;

    if (!resultPath) {
        ResultsWorkspace.chooseResult();
        return;
    }

    if (AppState.resultLoadController) {
        AppState.resultLoadController.abort();
    }
    const controller = new AbortController();
    const loadContext = {
        generation: ++AppState.resultLoadGeneration,
        controller,
        resultPath,
    };
    AppState.resultLoadController = controller;

    ResultsWorkspace.beginLoad(loadContext);

    const previousResult = AppState.resultsData.currentResult;
    const previousStep = AppState.currentStep;
    // Also stop on same-result reload: an animation must not advance the step
    // while refreshed metadata and plots are being committed.
    pauseAnimation();
    invalidateDashboardRenders(`result load requested: ${resultPath}`);

    try {
        const defaultConditions = { coordinate_system: 'cartesian', dx: 0.001, dy: 0.001 };
        const stepsPromise = fetch(
            `/api/detect-steps?result=${encodeURIComponent(resultPath)}`,
            { signal: controller.signal }
        ).then(async response => {
            if (!response.ok) throw new Error('Failed to detect steps');
            return await response.json();
        });
        const conditionsPromise = fetch(
            `/api/load-conditions?result=${encodeURIComponent(resultPath)}`,
            { signal: controller.signal }
        ).then(async response => {
            if (!response.ok) {
                console.warn('conditions.json not found, assuming default (cartesian)');
                return defaultConditions;
            }
            return await response.json();
        }).catch(error => {
            if (error && error.name === 'AbortError') throw error;
            console.warn('Failed to load conditions.json:', error);
            return defaultConditions;
        });

        const [stepsData, analysisConditions] = await Promise.all([stepsPromise, conditionsPromise]);
        assertResultLoadCurrent(loadContext);

        // Commit result-dependent state atomically only after both requests
        // have completed and this selection is still the newest request.
        if (previousResult !== resultPath || refreshData) {
            invalidateFieldLoads(`result switch: ${previousResult || '(none)'} -> ${resultPath}`);
            clearFieldDataCache('result switch');
            clearCoarseningMaskCache();
        }
        AppState.totalSteps = stepsData.steps || 1;
        AppState.currentStep = preserveStep && previousResult === resultPath
            ? Math.max(1, Math.min(previousStep, AppState.totalSteps)) : 1;
        AppState.resultsData.currentResult = resultPath;
        remember('result', resultPath.split(/[\\/]/).pop());
        AppState.analysisConditions = analysisConditions;
        loadContext.analysisConditions = analysisConditions;
        ResultsWorkspace.refresh();
        console.log('Analysis conditions loaded:', AppState.analysisConditions);

        updateExportFormatBadge();

        // Update polar coordinate controls
        updatePolarControls();

        // Update dashboard controls
        const stepSlider = document.getElementById('stepSlider');
        const totalStepsDisplay = document.getElementById('totalStepsDisplay');
        const currentStepDisplay = document.getElementById('currentStep');

        if (stepSlider) {
            stepSlider.max = AppState.totalSteps;
            stepSlider.value = AppState.currentStep;
        }
        if (totalStepsDisplay) {
            totalStepsDisplay.textContent = AppState.totalSteps;
        }
        if (currentStepDisplay) {
            currentStepDisplay.textContent = AppState.currentStep;
        }

        await finalizeCommittedResult(loadContext);
    } catch (error) {
        if (error && error.name === 'AbortError') return;
        if (isResultLoadCurrent(loadContext)) {
            ResultsWorkspace.loadFailed(loadContext, error);
            const committedResult = AppState.resultsData.currentResult;
            controller.abort();
            if (committedResult) {
                await restoreCommittedResultAfterValidationFailure(
                    loadContext,
                    committedResult,
                    error
                );
            }
        }
    } finally {
        if (AppState.resultLoadController === controller) {
            controller.abort();
            AppState.resultLoadController = null;
        }
        ResultsWorkspace.finishLoad(loadContext);
    }
}

// Read the loaded result again; the step stays.
export async function reloadLoadedResult() {
    const loaded = AppState.resultsData.currentResult;
    if (!loaded || ResultsWorkspace.isLoading()) return;
    const select = document.getElementById('resultSelect');
    // A running result can temporarily disappear from a refreshed list.
    if (!Array.from(select.options).some(option => option.value === loaded)) {
        const option = document.createElement('option');
        option.value = loaded;
        option.textContent = resultLabel(loaded);
        select.appendChild(option);
    }
    select.value = loaded;
    updateCustomSelectDisplay(loaded);
    return loadSelectedResult({ refreshData: true, preserveStep: true });
}

async function finalizeCommittedResult(loadContext) {
    previewed = null; // read again, the same result may have other data
    if (AppState.resultsData.currentResult) void ResultImprovements.description(AppState.resultsData.currentResult.split(/[\\/]/).pop());
    assertResultLoadCurrent(loadContext);
    // The plots are what the user waits for.
    await openPlots();
    assertResultLoadCurrent(loadContext);
    await updateAllPlots();
    assertResultLoadCurrent(loadContext);
    await loadResultLog(loadContext.resultPath, loadContext);
    assertResultLoadCurrent(loadContext);
    if (AppState.currentTab === 'run') await showResultPreview(loadContext);
}

// The run page of a 2D configuration shows the first step of the loaded result; drawn when that page is on the screen.
let previewed = null;
export async function showResultPreview(loadContext = null) {
    const result = AppState.resultsData.currentResult;
    if (!result || document.body.dataset.dimension === '3' || (!loadContext && (previewed === result || AppState.resultLoadController))) return;
    previewed = result;
    document.getElementById('previewTitle').textContent = `Result: ${resultLabel(result)}`;
    document.getElementById('resultPreview').hidden = false;
    await loadQuickPreviewFromResult(result, loadContext);
}

async function restoreCommittedResultAfterValidationFailure(failedContext, committedResult, validationError) {
    const select = document.getElementById('resultSelect');
    if (select) select.value = committedResult;
    updateCustomSelectDisplay(committedResult);

    const controller = new AbortController();
    const recoveryContext = {
        generation: ++AppState.resultLoadGeneration,
        controller,
        resultPath: committedResult,
        analysisConditions: AppState.analysisConditions,
    };
    AppState.resultLoadController = controller;
    invalidateDashboardRenders(`restoring committed result: ${committedResult}`);

    const failureMessage = `${resultLabel(failedContext.resultPath)} could not be loaded: ${validationError.message}`;
    try {
        // A failed superseding validation may have interrupted the plots or the
        // log of the last committed result. Do them again under a fresh result
        // generation instead of leaving a partial UI.
        await finalizeCommittedResult(recoveryContext);
    } catch (error) {
        if (!error || error.name !== 'AbortError') {
            console.error('Failed to restore committed result UI:', error);
            if (isResultLoadCurrent(recoveryContext)) {
                showStatus(
                    'solverStatus',
                    `${failureMessage}. Showing ${resultLabel(committedResult)} again failed too: ${error.message}`,
                    'error'
                );
            }
        }
    } finally {
        if (AppState.resultLoadController === controller) {
            controller.abort();
            AppState.resultLoadController = null;
        }
    }
}

async function loadResultLog(resultPath, loadContext = null) {
    try {
        const response = await fetch(
            `/api/get-log?result=${encodeURIComponent(resultPath)}`,
            loadContext ? { signal: loadContext.controller.signal } : undefined
        );
        if (response.ok) {
            const logContent = await response.text();
            if (loadContext) assertResultLoadCurrent(loadContext);
            const logOutput = document.getElementById('logOutput');
            const logPanel = document.getElementById('logPanel');

            if (logOutput) logOutput.textContent = logContent;
            if (logPanel) logPanel.hidden = false;
        } else {
            // Log file not found, hide panel
            if (loadContext) assertResultLoadCurrent(loadContext);
            const logPanel = document.getElementById('logPanel');
            if (logPanel) logPanel.hidden = true;
        }
    } catch (error) {
        if ((error && error.name === 'AbortError') ||
            (loadContext && !isResultLoadCurrent(loadContext))) return;
        console.error('Error loading log:', error);
        const logPanel = document.getElementById('logPanel');
        if (logPanel) logPanel.hidden = true;
    }
}

async function loadQuickPreviewFromResult(resultPath, loadContext = null) {
    const step = 1; // Always show first step in preview
    const previewB = document.getElementById('previewPlot2');
    const previewH = document.getElementById('previewPlot3');
    const bContext = loadContext
        ? createResultPreviewRenderContext(loadContext, previewB)
        : null;
    const hContext = loadContext
        ? createResultPreviewRenderContext(loadContext, previewH)
        : null;

    try {
        if (loadContext) assertResultLoadCurrent(loadContext);
        // Load Input Image (step_0001.png from InputImg folder)
        const inputImgContainer = document.getElementById('previewPlot1');
        inputImgContainer.innerHTML = `
            <h4>Input image (step 1)</h4>
            <img src="/api/get-step-input-image?result=${encodeURIComponent(resultPath)}&step=1" alt="Input image of step 1"
                 onerror="this.parentElement.innerHTML='<p>Input image not available</p>'">
        `;

        // Use grid spacing from analysis conditions
        // For polar coordinates: use dr/dtheta, for Cartesian: use dx/dy
        const dx = AppState.analysisConditions ?
            (AppState.analysisConditions.dx || AppState.analysisConditions.dr || 0.001) : 0.001;
        const dy = AppState.analysisConditions ?
            (AppState.analysisConditions.dy || AppState.analysisConditions.dtheta || 0.001) : 0.001;

        // Load Az and Mu data via the shared loader (handles TIFF/CSV
        // and populates the cache for the rest of the session).
        let azFlat = null, muFlat = null;
        try {
            [azFlat, muFlat] = await Promise.all([
                loadFieldData('Az', 1, resultPath, loadContext?.controller.signal || null),
                loadFieldData('Mu', 1, resultPath, loadContext?.controller.signal || null),
            ]);
        } catch (e) {
            if ((e && e.name === 'AbortError') || (loadContext && !isResultLoadCurrent(loadContext))) throw e;
            console.warn('Quick preview load failed:', e.message);
        }

        if (azFlat && muFlat) {
            // Flip data from analysis coordinate system (y-up) to image coordinate system (y-down)
            const azFlipped = flipVertical(azFlat);
            const muFlipped = flipVertical(muFlat);

            console.log('Az data dimensions:', azFlipped.length, 'x', azFlipped[0]?.length);
            console.log('Mu data dimensions:', muFlipped.length, 'x', muFlipped[0]?.length);
            console.log('Grid spacing: dx =', dx, ', dy =', dy);

            // Load coarsening mask for coarsening-aware B/H computation
            const maskResult = await getCoarseningMaskArray(
                resultPath,
                1,
                loadContext?.controller.signal || null
            ).catch(error => {
                if ((error && error.name === 'AbortError') ||
                    error?.code === 'FIELD_MEMORY_BUDGET') throw error;
                return null;
            });
            if (loadContext) assertResultLoadCurrent(loadContext);
            const activeMask = maskResult ? maskResult.mask : null;

            const { Bx, By, B, Hx, Hy, H } = calculateMagneticField(
                azFlipped,
                muFlipped,
                dx,
                dy,
                activeMask,
                loadContext?.analysisConditions || AppState.analysisConditions
            );
            console.log('B field calculated, Bx dimensions:', Bx.length, 'x', Bx[0]?.length);
            console.log('B magnitude dimensions:', B.length, 'x', B[0]?.length);
            console.log('H magnitude dimensions:', H.length, 'x', H[0]?.length);
            console.log('B magnitude sample values:', B[0]?.slice(0, 3));

            // Plot |B| and |H|
            await Promise.all([
                plotHeatmap(previewB, B, '|B| [T]', true, false, bContext),
                plotHeatmap(previewH, H, '|H| [A/m]', true, false, hContext),
            ]);
        } else {
            if (loadContext) assertResultLoadCurrent(loadContext);
            showPlotMessage(
                previewB,
                '<p class="plot-message">Az/Mu data not available</p>',
                bContext
            );
            showPlotMessage(
                previewH,
                '<p class="plot-message">Az/Mu data not available</p>',
                hContext
            );
        }

    } catch (error) {
        if ((error && error.name === 'AbortError') || (loadContext && !isResultLoadCurrent(loadContext))) return;
        console.error('Preview error:', error);
        showPlotMessage(
            previewB,
            '<p class="plot-message">Error loading preview</p>',
            bContext
        );
        showPlotMessage(
            previewH,
            '<p class="plot-message">Error loading preview</p>',
            hContext
        );
    }
}
