// Starter configurations of 3D analyses: a new file, never a change of the one in the editor.
import { AppState } from '../core/state.js';
import { showStatus } from '../core/ui.js';
import { post, request, url } from '../fem3d/api.js';
import { Workbench } from '../shell/workbench.js';
import { loadConfig, refreshConfigList } from './documents.js';

export async function newFrom3dTemplate(select) {
    const kind = select.value;
    select.value = '';
    if (!kind || AppState.configSaving || AppState.configLoadPending) return;
    if (Workbench.dirty() && !confirm('Discard unsaved configuration changes and open a new file?')) return;
    const draft = AppState.aceEditor.getValue();
    let name = prompt('Name of the new configuration:', kind === 'machine' ? 'machine_3d.yaml' : 'cad_3d.yaml');
    if (!name) return;
    if (!/\.ya?ml$/.test(name)) name += '.yaml';
    try {
        const { content, model } = await request(url('/api/fem3d/template', { kind }));
        if (model) {
            const body = new FormData(), file = model.id.split('/').pop();
            body.append('userId', AppState.userId);
            body.append('name', file);
            body.append('model', new Blob([model.content]), file);
            const response = await fetch('/api/models', { method: 'POST', body });
            const answer = await response.json().catch(() => ({}));
            // the file of an earlier starter stays as it is; a full workspace is a 409 too
            if (!response.ok && answer.code !== 'REVISION_CONFLICT') throw new Error(answer.error || `HTTP ${response.status}`);
        }
        await post('/api/config', { file: name, content, expectedRevision: null });
        await refreshConfigList();
        document.getElementById('configFileSelect').value = name;
        await loadConfig({ discard: draft }); // confirmed above; edits made since then are asked about
    } catch (error) { showStatus('configStatus', `The new configuration was not created: ${error.message}`, 'error'); }
}
