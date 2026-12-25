// What this browser keeps of a workspace, to go on where the user left off: the last configuration,
// image, result and plots.
import { AppState } from './state.js';

const key = name => `omfdm.last.${AppState.userId}.${name}`;

export function recall(name) {
    try { return JSON.parse(localStorage.getItem(key(name))); } catch { return null; }
}
export function remember(name, value) {
    try {
        if (value === null || value === undefined) localStorage.removeItem(key(name));
        else localStorage.setItem(key(name), JSON.stringify(value));
    } catch { /* private window: nothing is kept */ }
}
