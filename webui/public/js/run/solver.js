// Start an analysis.
import { AppState } from '../core/state.js';
import { showStatus } from '../core/ui.js';
import { JobsPanel } from '../shell/jobs-panel.js';
import { Workbench } from '../shell/workbench.js';

async function start(options) {
    if (AppState.runPreparing) return;
    AppState.runPreparing = true;
    const buttons = ['solverBtn', 'meshOnlyBtn'].map(id => document.getElementById(id));
    for (const button of buttons) button.disabled = true;
    try {
        const request = await Workbench.prepareRun(options);
        if (request) await JobsPanel.submit(request);
    } catch(error) { showStatus('solverStatus', error.message + '. Trying again does not start the analysis twice.', 'error'); }
    finally { AppState.runPreparing = false; for (const button of buttons) button.disabled = false; }
}
export const runSolver = () => start({ action: 'run' });
// 3D: build and check the mesh, no fields
export const runMeshOnly = () => start({ action: 'mesh' });
