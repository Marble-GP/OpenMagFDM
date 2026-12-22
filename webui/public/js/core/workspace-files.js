// Metadata (revision) of one workspace file.
import { AppState } from './state.js';

export async function workspaceFileMeta(id) {
    const response = await fetch(`/api/workspace/file?userId=${encodeURIComponent(AppState.userId)}&id=${encodeURIComponent(id)}`);
    const data = await response.json();
    if (!response.ok || !data.file) throw new Error(data.error || 'File no longer exists; refresh the list');
    return data.file;
}
