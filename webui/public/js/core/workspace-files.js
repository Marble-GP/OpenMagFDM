// Metadata (revision) of one workspace file, and the upload of 3D model files.
import { AppState } from './state.js';

export async function workspaceFileMeta(id) {
    const response = await fetch(`/api/workspace/file?userId=${encodeURIComponent(AppState.userId)}&id=${encodeURIComponent(id)}`);
    const data = await response.json();
    if (!response.ok || !data.file) throw new Error(data.error || 'File no longer exists; refresh the list');
    return data.file;
}

// Upload a 3D model file (File) into models/ and return its ID; null when the user keeps the file that is there.
export async function uploadModel(file) {
    const id = `models/${file.name}`;
    const meta = await fetch(`/api/workspace/file?userId=${encodeURIComponent(AppState.userId)}&id=${encodeURIComponent(id)}`).then(r => r.json());
    if (!meta.success) throw new Error(meta.error || 'The file name is not accepted');
    if (meta.file && !confirm(`${file.name} exists and will be permanently replaced. Continue?`)) return null;
    const body = new FormData();
    body.append('userId', AppState.userId);
    body.append('name', file.name);
    if (meta.file) body.append('expectedRevision', meta.file.revision);
    body.append('model', file, file.name);
    const response = await fetch('/api/models', { method: 'POST', body });
    const data = await response.json().catch(() => ({}));
    if (!response.ok || !data.success) throw new Error(data.error || `HTTP ${response.status}`);
    return id;
}
