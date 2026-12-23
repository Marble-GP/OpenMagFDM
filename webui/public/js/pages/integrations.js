// Page "Help & Integrations". The panel itself belongs to the shell: it also reports
// files changed by agents on every page.
import { MCPPanel } from '../shell/mcp-panel.js';

export function enter() {
    void MCPPanel.refresh();
}
