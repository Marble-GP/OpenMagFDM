// What the results page says about its state. Never owns field arrays or Plotly traces.
import { resultLabel } from '../core/names.js';
import { AppState } from '../core/state.js';
import { switchTab } from '../router.js';
import { Workbench } from './workbench.js';

export const ResultsWorkspace = (() => {
    let pending = null;
    let loadError = '';
    let listState = { loading: false, count: null, error: '' };
    const byId = id => document.getElementById(id);
    const leaf = path => String(path || '').split(/[\\/]/).pop();
    const timelineTypes = new Set(['force_x_time', 'force_y_time', 'torque_time',
        'energy_time', 'virtual_work', 'flux_linkage_time', 'back_emf_time']);
    const periodTypes = new Set(['iron_loss', 'iron_loss_harmonics', 'iron_loss_density']); // they belong to no step
    // Avoid repeated live-region announcements while only the field step changes.
    const text = (id, value) => { const el = byId(id); if (el && el.textContent !== value) el.textContent = value; };
    const hidden = (id, value) => { const el = byId(id); if (el) el.hidden = value; };

    function refresh() {
        const loaded = AppState.resultsData.currentResult || '';
        const busy = !!pending;
        const empty = listState.count === 0 && !loaded;

        let message = '';
        if (listState.error) message = `The list of results could not be read: ${listState.error}.`;
        if (loadError) message = loadError;
        if (pending) message = `Loading ${resultLabel(pending.resultPath)}…`;
        text('resultLoadStatus', message);
        if (byId('resultLoadStatus')) byId('resultLoadStatus').dataset.state = busy ? 'loading' : (loadError || listState.error ? 'error' : 'ready');
        hidden('resultListRetry', busy || !listState.error);
        if (byId('reloadResultBtn')) byId('reloadResultBtn').disabled = !loaded || busy;
        if (byId('refreshResultListBtn')) byId('refreshResultListBtn').disabled = listState.loading;

        const controls = document.querySelector('.dashboard-controls');
        if (controls) {
            controls.inert = !loaded || busy;
            controls.setAttribute('aria-disabled', String(!loaded || busy));
        }
        hidden('stepControls', AppState.totalSteps <= 1);
        document.querySelectorAll('.palette-item').forEach(item => item.setAttribute('aria-disabled', String(!loaded || busy)));
        const hasPlots = !!document.querySelector('#dashboard-grid .grid-stack-item');
        hidden('emptyCanvas', hasPlots);
        text('resultsEmptyTitle', busy || (listState.loading && !loaded) ? 'Loading…' : loaded ? 'No plots' : empty ? 'No results yet' : 'No result chosen');
        text('resultsEmptyHint', busy || listState.loading ? '' : loaded ? 'Add plots from the list, or show the standard ones.'
            : empty ? 'Run an analysis, or import a backup under Files.' : 'Choose one of the saved results above.');
        hidden('resultsEmptyLoad', !!loaded || busy || empty || listState.loading);
        hidden('resultsEmptyAdd', !loaded || busy);
        hidden('resultsEmptyRun', !empty || listState.loading);
        hidden('resultsEmptyImport', !empty || listState.loading);
        Workbench.schedule();
    }

    async function chooseResult() {
        if (!await switchTab('dashboard')) return;
        const trigger = byId('resultSelectTrigger');
        trigger?.scrollIntoView({ block: 'center', behavior: 'auto' });
        trigger?.focus();
    }

    // The address names the shown result, so that it can be opened again.
    function address() {
        const loaded = AppState.resultsData.currentResult;
        if (loaded && AppState.currentTab === 'dashboard') history.replaceState(null, '', `/results?result=${encodeURIComponent(leaf(loaded))}`);
    }

    function canAddPlot() {
        if (AppState.resultsData.currentResult && !pending) return true;
        chooseResult();
        refresh();
        return false;
    }

    function seriesSummary(traces) {
        let count = 0, min = Infinity, max = -Infinity;
        for (const trace of traces || []) {
            let n = 0;
            for (let i = 0; i < (trace.x?.length || 0); i++) {
                if (!Number.isFinite(trace.x[i]) || !Number.isFinite(trace.y?.[i])) continue;
                n++;
                min = Math.min(min, trace.x[i]); max = Math.max(max, trace.x[i]);
            }
            count = Math.max(count, n);
        }
        if (!count) return 'All steps';
        const range = min === max ? `Step ${min}` : `Steps ${min}–${max}`;
        return count === max - min + 1 ? range : `${range}, ${count} with values`;
    }

    // The step and the view a plot shows; its tooltip also names the result.
    function plotStatus(context, status, traces = null) {
        if (context?.scope !== 'dashboard') return;
        const container = context.container;
        // Also guard here: stale completions must not relabel a newer graph.
        if (!container || container._activeRenderToken !== context.token) return;
        const content = container.closest('.plot-tile');
        const label = content?.querySelector('.plot-source');
        if (!label) return;
        const timeline = timelineTypes.has(content.dataset.plotType), period = periodTypes.has(content.dataset.plotType), view = !timeline && context.polarView?.isPolar ? context.polarView : {};
        const parts = [timeline ? seriesSummary(status === 'ready' ? traces : null) : period ? 'One period' : `Step ${context.step}`];
        if (view.cartesianTransform) parts.push('arc view');
        if (view.fullModel) parts.push('full machine');
        label.textContent = status === 'ready' ? parts.join(', ') : status === 'loading' ? 'Loading…' : 'Not available';
        label.title = `${parts.join(', ')} of ${resultLabel(context.resultPath)}\n${leaf(context.resultPath)}, ${context.analysisConditions?.coordinate_system || 'unknown'} coordinates`;
        label.dataset.state = status;
        container.setAttribute('aria-busy', String(status === 'loading'));
    }

    function invalidatePlots() {
        document.querySelectorAll('#dashboard-grid .plot-source').forEach(label => {
            label.textContent = 'Loading…';
            label.dataset.state = 'loading';
        });
    }

    return {
        refresh, address, chooseResult, canAddPlot, plotStatus, invalidatePlots, seriesSummary,
        listLoading() { listState.loading = true; listState.error = ''; refresh(); },
        listReady(count) { listState = { loading: false, count, error: '' }; refresh(); },
        listFailed(error) { listState.loading = false; listState.error = error.message; refresh(); },
        isLoading: () => !!pending,
        beginLoad(context) { pending = context; loadError = ''; refresh(); },
        loadFailed(context, error) {
            if (pending === context) loadError = `${resultLabel(context.resultPath)} could not be loaded: ${error.message}.`;
        },
        missing(folder) {
            if (listState.error) return; // the list could not be read: nobody knows whether the result is there
            loadError = `There is no result ${folder} in this workspace.${AppState.results.length ? ' Choose another one.' : ''}`;
            refresh();
        },
        finishLoad(context) { if (pending === context) { pending = null; refresh(); address(); } },
    };
})();
