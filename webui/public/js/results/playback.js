// Step slider, animation and preloading of all steps.
import { awaitWithAbortSignal } from '../core/abort.js';
import {
    AppState, FIELD_UNKNOWN_DECODE_RESERVATION_BYTES, FIELD_WORKING_MEMORY_BUDGET_BYTES,
} from '../core/state.js';
import { updateAllPlots } from './dashboard.js';
import {
    cacheFieldPairAtomically, estimateFieldDataBytes, formatFieldCacheBytes, pinFieldDataForSignal,
} from './field-cache.js';
import { getCurrentResultPath, loadFieldDataForPreload } from './field-data.js';
import { NeighborPreload } from './neighbor-preload.js';

export function playAnimation() {
    if (AppState.isAnimating || AppState.totalSteps <= 1) return;

    AppState.isAnimating = true;
    const runId = ++AppState.animationRunId;
    document.getElementById('playBtn').style.display = 'none';
    document.getElementById('pauseBtn').style.display = 'inline-block';

    const scheduleNext = (delay) => {
        AppState.animationTimer = setTimeout(async () => {
            if (!AppState.isAnimating || AppState.animationRunId !== runId) return;
            const startedAt = performance.now();

            AppState.currentStep++;
            if (AppState.currentStep > AppState.totalSteps) {
                AppState.currentStep = 1; // Loop
            }

            document.getElementById('stepSlider').value = AppState.currentStep;
            document.getElementById('currentStep').textContent = AppState.currentStep;

            try {
                // Schedule the next frame only after this render completes, so
                // full-grid calculations and Plotly updates never overlap.
                await updateAllPlots();
            } catch (error) {
                if (!error || error.name !== 'AbortError') {
                    console.error('Animation render failed:', error);
                }
                pauseAnimation();
            } finally {
                if (!AppState.isAnimating || AppState.animationRunId !== runId) return;
                const speed = Math.max(16, parseInt(document.getElementById('animSpeed').value, 10) || 1000);
                const elapsed = performance.now() - startedAt;
                scheduleNext(Math.max(0, speed - elapsed));
            }
        }, delay);
    };

    const initialSpeed = Math.max(16, parseInt(document.getElementById('animSpeed').value, 10) || 1000);
    scheduleNext(initialSpeed);
}

export function pauseAnimation() {
    AppState.animationRunId++;
    if (AppState.animationTimer) {
        clearTimeout(AppState.animationTimer);
        AppState.animationTimer = null;
    }

    AppState.isAnimating = false;
    document.getElementById('playBtn').style.display = 'inline-block';
    document.getElementById('pauseBtn').style.display = 'none';
}

export async function preloadAllSteps() {
    NeighborPreload.cancel();
    const currentResult = AppState.resultsData.currentResult;
    if (!currentResult || AppState.totalSteps <= 0) {
        alert('Please select analysis results first');
        return;
    }
    const preloadGeneration = AppState.fieldLoadGeneration;
    const preloadResultLoadGeneration = AppState.resultLoadGeneration;
    AppState.fieldPreloadController?.abort();
    const preloadController = new AbortController();
    AppState.fieldPreloadController = preloadController;
    AppState.preloadOutcome = 'Loading Az + Mu';

    const btn = document.getElementById('preloadBtn');
    if (!btn) return;

    btn.disabled = true;
    const originalText = btn.textContent;

    try {
        console.log(
            `Starting preload of ${AppState.totalSteps} steps with ` +
            `${formatFieldCacheBytes(AppState.dataCacheBudgetBytes)} cache budget`
        );
        let previousStepBytes = 0;
        let loadedSteps = 0;
        let stoppedForBudget = false;
        let stoppedForError = false;

        for (let step = 1; step <= AppState.totalSteps; step++) {
            if (preloadGeneration !== AppState.fieldLoadGeneration ||
                preloadResultLoadGeneration !== AppState.resultLoadGeneration ||
                preloadController.signal.aborted ||
                getCurrentResultPath() !== currentResult) {
                const error = new Error('Preload invalidated');
                error.name = 'AbortError';
                throw error;
            }
            btn.textContent = `Loading ${step}/${AppState.totalSteps}`;
            const azKey = `${currentResult}:Az:${step}`;
            const muKey = `${currentResult}:Mu:${step}`;
            const pairAlreadyCached =
                Object.prototype.hasOwnProperty.call(AppState.dataCache, azKey) &&
                Object.prototype.hasOwnProperty.call(AppState.dataCache, muKey);

            // Field dimensions are stable within a result. Once one step has
            // been measured, stop before the next step would force LRU
            // eviction; decoding every step only to evict earlier ones wastes
            // both I/O and peak memory.
            if (!pairAlreadyCached && previousStepBytes > 0 &&
                AppState.dataCacheBytes + previousStepBytes > AppState.dataCacheBudgetBytes) {
                stoppedForBudget = true;
                break;
            }

            // Decode missing halves sequentially to limit simultaneous TIFF
            // decode pressure, then commit Az+Mu as one cache transaction.
            let azLease = null;
            let muLease = null;
            let cachedAzPinController = null;
            try {
                const azWasCached = Object.prototype.hasOwnProperty.call(AppState.dataCache, azKey);
                if (!azWasCached) {
                    azLease = await loadFieldDataForPreload(
                        'Az',
                        step,
                        currentResult,
                        preloadController.signal
                    );
                }
                const azEntry = azWasCached
                    ? { data: AppState.dataCache[azKey], meta: AppState.dataMeta[azKey] }
                    : azLease.payload;
                const azPendingBytes = azWasCached ? 0 : estimateFieldDataBytes(azEntry.data);
                const muWasCached = Object.prototype.hasOwnProperty.call(AppState.dataCache, muKey);
                if (azWasCached && !muWasCached) {
                    // The next decode may evict Az from the LRU, but this
                    // step-local reference remains live until the pair commit.
                    // Charge it explicitly so eviction cannot hide it from the
                    // working-memory decision.
                    cachedAzPinController = new AbortController();
                    pinFieldDataForSignal(
                        azKey,
                        azEntry.data,
                        cachedAzPinController.signal
                    );
                }
                // Az and Mu share one grid shape, so Az's measured decoded size
                // is a conservative predictor for a missing Mu field. Reserve
                // one additional Mu-sized block for its decode workspace. This
                // prevents preload from retaining Az and only then discovering
                // that Mu pushes the browser far beyond the cache budget.
                const projectedMuBytes = muWasCached
                    ? 0
                    : (AppState.dataCacheSizes[azKey] || azPendingBytes);
                const projectedMuPeakBytes = muWasCached
                    ? 0
                    : Math.max(
                        FIELD_UNKNOWN_DECODE_RESERVATION_BYTES,
                        projectedMuBytes * 3
                    );
                const pairWouldExceedCache =
                    AppState.dataCacheBytes +
                    azPendingBytes +
                    projectedMuBytes >
                    AppState.dataCacheBudgetBytes;
                const decodeWouldExceedWorkingBudget =
                    AppState.dataCacheBytes +
                    AppState.fieldPayloadStagingBytes +
                    AppState.fieldViewPinnedBytes +
                    projectedMuPeakBytes >
                    FIELD_WORKING_MEMORY_BUDGET_BYTES;
                if (pairWouldExceedCache || decodeWouldExceedWorkingBudget) {
                    stoppedForBudget = true;
                    break;
                }
                if (!muWasCached) {
                    muLease = await loadFieldDataForPreload(
                        'Mu',
                        step,
                        currentResult,
                        preloadController.signal
                    );
                }
                const muEntry = muWasCached
                    ? { data: AppState.dataCache[muKey], meta: AppState.dataMeta[muKey] }
                    : muLease.payload;

                const committed = cacheFieldPairAtomically([
                    { cacheKey: azKey, ...azEntry },
                    { cacheKey: muKey, ...muEntry },
                ]);
                if (!committed) {
                    stoppedForBudget = true;
                    break;
                }
                azLease?.markCached();
                muLease?.markCached();
                previousStepBytes = (AppState.dataCacheSizes[azKey] || 0) +
                                    (AppState.dataCacheSizes[muKey] || 0);
                loadedSteps++;
            } catch (e) {
                if (e && e.name === 'AbortError') throw e;
                if (e && e.code === 'FIELD_MEMORY_BUDGET') {
                    console.warn(`Preload stopped at step ${step}: ${e.message}`);
                    stoppedForBudget = true;
                    break;
                }
                console.warn(`Preload failed at step ${step}:`, e.message);
                stoppedForError = true;
                break;
            } finally {
                // Keep decoded payloads leased through the pair commit so a
                // normal widget requesting the same field reuses them instead
                // of starting a duplicate fetch/decode in the staging window.
                muLease?.release();
                azLease?.release();
                cachedAzPinController?.abort();
            }

            // Small delay to prevent overwhelming the server
            if (step < AppState.totalSteps) {
                await awaitWithAbortSignal(
                    new Promise(resolve => setTimeout(resolve, 10)),
                    preloadController.signal,
                    'Preload invalidated'
                );
            }
        }

        const cacheEntries = AppState.dataCacheLru.size;
        console.log(
            `Preload complete: ${loadedSteps}/${AppState.totalSteps} steps, ` +
            `${cacheEntries} fields / ${formatFieldCacheBytes(AppState.dataCacheBytes)}`
        );
        btn.textContent = stoppedForBudget
            ? `Cached ${loadedSteps}/${AppState.totalSteps} (memory limit)`
            : stoppedForError
                ? `Stopped ${loadedSteps}/${AppState.totalSteps}`
                : 'Preloaded ✓';
        AppState.preloadOutcome = btn.textContent;
        setTimeout(() => {
            btn.textContent = originalText;
        }, (stoppedForBudget || stoppedForError) ? 3000 : 2000);

    } catch (error) {
        if (error && error.name === 'AbortError') {
            AppState.preloadOutcome = 'Cancelled';
            console.log('Preload cancelled because the field-data context changed');
        } else {
            AppState.preloadOutcome = error.message;
            console.error('Preload error:', error);
            alert(`Preload failed: ${error.message}`);
        }
        btn.textContent = originalText;
    } finally {
        if (AppState.fieldPreloadController === preloadController) {
            AppState.fieldPreloadController = null;
        }
        btn.disabled = false;
    }
}

export function setStep(step) {
    pauseAnimation();
    AppState.currentStep = step;
    const slider = document.getElementById('stepSlider');
    if (slider) slider.value = step;
    document.getElementById('currentStep').textContent = step;
    const result=updateAllPlots();
    Promise.resolve(result).then(()=>NeighborPreload.schedule(step)).catch(()=>{});
    return result;
}
