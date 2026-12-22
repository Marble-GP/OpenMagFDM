// Page "Jobs". The panel itself belongs to the shell: it also feeds the run page and the header.
import { JobsPanel } from '../shell/jobs-panel.js';

export function enter() {
    void JobsPanel.refresh();
}
