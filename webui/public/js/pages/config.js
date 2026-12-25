// Page "Configuration".
import { onLibBHAxisChange } from '../config/bh-curves.js';
import {
    deleteConfig, loadConfig, loadSelectedConfig, refreshConfigList, saveConfig, saveConfigAs,
    syncConfigPicker,
} from '../config/documents.js';
import { initializeConfigEditor } from '../config/editor.js';
import {
    clearActiveLibrary, closeLibraryManager, deleteLibrary, handleLibraryUpload, newLibrary,
    openLibraryManager, restoreActiveLibrary, saveLibrary, setActiveLibrary, switchLibTab,
    uploadLibrary,
} from '../config/material-library.js';
import { newFrom3dTemplate } from '../config/template3d.js';
import { setEditorColours } from '../config/yaml-editor.js';
import { initCustomSelect } from '../core/custom-select.js';
import { loadLibraries } from '../core/libraries.js';
import { recall } from '../core/remember.js';
import { AppState } from '../core/state.js';
import { Workbench } from '../shell/workbench.js';

export const handlers = {
    clearActiveLibrary, closeLibraryManager, deleteConfig, deleteLibrary, handleLibraryUpload,
    loadSelectedConfig, newFrom3dTemplate, newLibrary, onLibBHAxisChange, openLibraryManager, saveConfig, saveConfigAs,
    saveLibrary, setActiveLibrary, setEditorColours, switchLibTab, uploadLibrary,
};

export async function init() {
    await loadLibraries('ace', 'jsyaml', 'workspaceCore');
    await initializeConfigEditor();
    initCustomSelect('config', document.getElementById('configFileSelect'),
        { sync: () => syncConfigPicker(), choose: loadSelectedConfig });
    syncConfigPicker(true);
    await refreshConfigList();
    const select = document.getElementById('configFileSelect'), last = recall('config');
    if ([...select.options].some(option => option.value === last)) select.value = last;
    await loadConfig();
    Workbench.mount();
    await restoreActiveLibrary();
}

export function enter() {
    // Ace measures its container, which was hidden until now.
    requestAnimationFrame(() => AppState.aceEditor?.resize());
}
