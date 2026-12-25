// Start of the application: login session, the parts shown on every page, then the
// page of the current URL.
import { ApiSession } from './core/api-session.js';
import { initializeUserId } from './core/session.js';
import { AppState } from './core/state.js';
import { ensurePage, startRouter, switchTab } from './router.js';
import { HelperButton } from './shell/helper-button.js';
import { JobsPanel } from './shell/jobs-panel.js';
import { MCPPanel } from './shell/mcp-panel.js';
import { mountMenus } from './core/menu.js';
import { watchRoom } from './shell/room.js';
import { refreshResultsList, resultsListed } from './shell/result-list.js';
import { ResultsWorkspace } from './shell/results-workspace.js';

// Called by inline event handlers on more than one page.
const handlers = { AppState, JobsPanel, ResultsWorkspace, refreshResultsList, switchTab };

async function start() {
    const identity = await ApiSession.ready;
    ApiSession.mount();
    if (identity.mode === 'shared' && !identity.workspace) {
        document.getElementById('pageNotice').textContent = 'No workspace assigned.';
        return;
    }
    initializeUserId();
    Object.assign(window, handlers);
    JobsPanel.mount();
    MCPPanel.mount();
    void HelperButton.mount();
    mountMenus();
    watchRoom();
    void resultsListed();
    await startRouter();
    // The header shows the state of the configuration on every page.
    await ensurePage('config');
}

start().catch(error => {
    console.error('Startup failed:', error);
    const notice = document.getElementById('pageNotice');
    notice.textContent = `Startup failed: ${error.message}. Reload the browser page to try again.`;
    notice.dataset.state = 'error';
    notice.hidden = false;
});
