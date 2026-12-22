// Start an analysis.
import { AppState } from '../core/state.js';
import { showStatus } from '../core/ui.js';
import { JobsPanel } from '../shell/jobs-panel.js';
import { Workbench } from '../shell/workbench.js';

export async function runSolver() {
    if (AppState.runPreparing) return;
    AppState.runPreparing = true;
    const button = document.getElementById('solverBtn'); button.disabled = true;
    try {
        const request = await Workbench.prepareRun();
        if (request) await JobsPanel.submit(request);
    } catch(error) { showStatus('solverStatus', error.message + '. Trying again does not start the analysis twice.', 'error'); }
    finally { AppState.runPreparing = false; button.disabled = false; }
}
