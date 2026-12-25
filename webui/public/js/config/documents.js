// Load, save and choose configuration files.
import { remember } from '../core/remember.js';
import { AppState } from '../core/state.js';
import { clearProblem, showStatus } from '../core/ui.js';
import { workspaceFileMeta } from '../core/workspace-files.js';
import { Workbench } from '../shell/workbench.js';

// Refresh the list of config files
export async function refreshConfigList() {
    try {
        const response = await fetch(`/api/config/list?userId=${AppState.userId}`);
        if (!response.ok) throw new Error('Failed to load config list');

        const result = await response.json();
        const select = document.getElementById('configFileSelect');
        const currentValue = select.value;

        // Clear existing options
        select.innerHTML = '';

        // Add all files
        result.files.forEach(file => {
            const option = document.createElement('option');
            option.value = file;
            option.textContent = file;
            select.appendChild(option);
        });

        // Restore previous selection if it still exists
        if (result.files.includes(currentValue)) {
            select.value = currentValue;
        } else if (result.files.length > 0) {
            select.value = result.files[0];
        }
    } catch (error) {
        showStatus('configStatus', `The list of configurations could not be read: ${error.message}`, 'error');
    } finally {
        syncConfigPicker(true);
    }
}

// Keep the existing native select as the source of truth for save/import/run.
export function syncConfigPicker(rebuild = false) {
    const select = document.getElementById('configFileSelect');
    const options = document.getElementById('configSelectOptions');
    const display = document.getElementById('configSelectDisplay');
    if (rebuild) {
        options.replaceChildren();
        for (const entry of select.options) {
            const option = document.createElement('div');
            option.className = 'custom-select-option';
            option.setAttribute('data-value', entry.value);
            option.setAttribute('role', 'option');
            option.tabIndex = -1;
            option.title = entry.textContent;
            const name = document.createElement('div');
            name.className = 'custom-select-option-main';
            name.textContent = entry.textContent;
            option.appendChild(name);
            options.appendChild(option);
        }
    }
    display.textContent = select.selectedOptions[0]?.textContent || 'No configurations';
    display.title = display.textContent;
    for (const option of options.querySelectorAll('.custom-select-option')) {
        const selected = option.getAttribute('data-value') === select.value;
        option.classList.toggle('selected', selected);
        option.setAttribute('aria-selected', String(selected));
    }
}

// Load selected config from dropdown
export async function loadSelectedConfig() {
    await loadConfig();
}

// discard: the unsaved text the user already agreed to lose; any other unsaved text is asked about.
export async function loadConfig({ discard = null } = {}) {
    const select = document.getElementById('configFileSelect');
    const fileName = select.value || 'sample_config.yaml';
    if (AppState.configSaving || (Workbench.dirty() && AppState.aceEditor?.getValue() !== discard && !confirm('Discard unsaved configuration changes and load another file?'))) {
        select.value = AppState.loadedConfigFile || fileName;
        syncConfigPicker();
        return false;
    }
    const generation = ++AppState.configLoadGeneration;
    const priorText = AppState.aceEditor?.getValue();
    AppState.configLoadPending = true;
    Workbench.refresh();
    try {
        const response = await fetch(`/api/config?file=${encodeURIComponent(fileName)}&userId=${AppState.userId}`);
        if (!response.ok) throw new Error('Failed to load configuration');
        const config = await response.text();
        if (generation !== AppState.configLoadGeneration) return false;
        if (AppState.aceEditor?.getValue() !== priorText) throw new Error('Loading cancelled: the editor changed while the file was loading.');
        AppState.configData = config;
        AppState.configRevision = response.headers?.get('X-File-Revision') || null;
        AppState.loadedConfigFile = fileName;
        if (AppState.aceEditor) AppState.aceEditor.setValue(config, -1);
        remember('config', fileName);
        clearProblem('configStatus');
        return true;
    } catch (error) {
        if (generation === AppState.configLoadGeneration) {
            select.value = AppState.loadedConfigFile || '';
            showStatus('configStatus', `${fileName} was not loaded: ${error.message}`, 'error');
        }
        return false;
    } finally {
        if (generation === AppState.configLoadGeneration) AppState.configLoadPending = false;
        syncConfigPicker();
        Workbench.refresh();
    }
}

export async function saveConfig() {
    const fileName = AppState.loadedConfigFile;
    if (!AppState.aceEditor || !fileName || AppState.configSaving || AppState.configLoadPending) return false;
    const yamlContent = AppState.aceEditor.getValue();
    AppState.configSaving = true;
    Workbench.refresh();
    try {
        const response = await fetch('/api/config', {
            method: 'POST', headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({file: fileName, userId: AppState.userId, content: yamlContent, expectedRevision: AppState.configRevision ?? null})
        });
        const result = await response.json();
        if (!response.ok) throw new Error(result.error || 'Failed to save configuration');
        AppState.configRevision = result.revision || null;
        AppState.configData = yamlContent;
        showStatus('configStatus', `${fileName} is saved.`, 'success');
        return true;
    } catch (error) {
        showStatus('configStatus', `${fileName} was not saved: ${error.message}`, 'error');
        return false;
    } finally {
        AppState.configSaving = false;
        Workbench.refresh();
    }
}

export async function saveConfigAs() {
    if (AppState.configSaving || AppState.configLoadPending) return;
    let newFileName = prompt('Name of the copy:', `${(AppState.loadedConfigFile || 'my_config').replace(/\.ya?ml$/, '')}_copy.yaml`);
    if (!newFileName) return;

    // Ensure .yaml extension
    if (!newFileName.endsWith('.yaml') && !newFileName.endsWith('.yml')) {
        newFileName += '.yaml';
    }

    if (!AppState.aceEditor) {
        showStatus('configStatus', 'The editor is not ready yet.', 'error');
        return;
    }

    const yamlContent = AppState.aceEditor.getValue();

    AppState.configSaving = true;
    Workbench.refresh();
    try {
        const response = await fetch('/api/config', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                file: newFileName,
                userId: AppState.userId,
                content: yamlContent,
                expectedRevision: null
            })
        });

        const result = await response.json();

        if (!response.ok) {
            throw new Error(result.error || 'Failed to save configuration');
        }

        AppState.configData = yamlContent;
        AppState.loadedConfigFile = newFileName;
        AppState.configRevision = result.revision || null;
        remember('config', newFileName);
        showStatus('configStatus', `${newFileName} is saved.`, 'success');

        // Refresh file list and select the new file
        await refreshConfigList();
        document.getElementById('configFileSelect').value = newFileName;
    } catch (error) {
        showStatus('configStatus', `${newFileName} was not saved: ${error.message}`, 'error');
    } finally {
        AppState.configSaving = false;
        syncConfigPicker();
        Workbench.refresh();
    }
}

export async function deleteConfig() {
    const select = document.getElementById('configFileSelect');
    const filename = select.value;
    if (!filename) {
        showStatus('configStatus', 'There is no configuration to delete.', 'error');
        return;
    }

    if (!confirm(`Delete ${filename}? This cannot be undone.`)) return;

    try {
        const response = await fetch(`/api/config/${filename}?userId=${AppState.userId}`, {
            method: 'DELETE', headers: {'If-Match': AppState.configRevision || (await workspaceFileMeta(`configs/${filename}`)).revision}
        });

        if (!response.ok) throw new Error((await response.json().catch(() => ({}))).error || `HTTP ${response.status}`);

        showStatus('configStatus', `${filename} is deleted.`, 'success');
        await refreshConfigList();
        await loadConfig();
    } catch (error) {
        showStatus('configStatus', `${filename} was not deleted: ${error.message}`, 'error');
    }
}
