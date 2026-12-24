// Page "Help & Integrations": the manuals, and the connections of local agents. The panel of the connections
// itself belongs to the shell: it also reports files changed by agents on every page.
import { mountManuals, showManual } from '../shell/manuals.js';
import { MCPPanel } from '../shell/mcp-panel.js';

export function init() {
    mountManuals();
}

export function enter() {
    void showManual();
    void MCPPanel.refresh();
}
