// Times and result names in words, the same on every page.
import { AppState } from './state.js';

/** Today "23:28", else "24 Dec 23:28", with the year when it is another one. */
export function when(time) {
    const date = new Date(time);
    if (time === null || time === undefined || Number.isNaN(date.getTime())) return '';
    const now = new Date(), clock = { hour: '2-digit', minute: '2-digit' };
    if (date.toDateString() === now.toDateString()) return date.toLocaleTimeString('en-GB', clock);
    return date.toLocaleString('en-GB', { ...(date.getFullYear() === now.getFullYear() ? {} : { year: 'numeric' }), month: 'short', day: 'numeric', ...clock }).replace(', ', ' ');
}

// Folder names made by the program: they say nothing to the user.
const GIVEN = /^output_(?:(?:webui|mcp)_[0-9a-f-]{36}|\d{8}_\d{6}(?:_\d+)?)$/;

/** "motor.yaml, 23:28, 6 steps"; a folder that the user has renamed keeps its name. */
export function resultName({ name, config, finished, steps }, { count = true } = {}) {
    const parts = [GIVEN.test(name) && config ? config : name, when(finished)];
    if (count) parts.push(steps ? `${steps} step${steps === 1 ? '' : 's'}` : 'no fields');
    return parts.filter(Boolean).join(', ');
}
const folderOf = path => String(path || '').split(/[\\/]/).pop();
/** The name of a result in the list (shell/result-list.js), else of its folder. */
export function resultLabel(path, options) {
    const known = AppState.results.find(result => result.path === path);
    return known ? resultName(known, options) : folderOf(path);
}
