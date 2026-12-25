// Workspace files: list, open, edit, rename, delete.
import { loadSelectedConfig, refreshConfigList, syncConfigPicker } from '../config/documents.js';
import { resultName, when } from '../core/names.js';
import { recall, remember } from '../core/remember.js';
import { setCookie } from '../core/session.js';
import { recordMetric } from '../core/metrics.js';
import { AppState } from '../core/state.js';
import { escapeHtml, fmtBytes, showStatus } from '../core/ui.js';
import { uploadModel, workspaceFileMeta } from '../core/workspace-files.js';
import { clearFilePreview, showOutputPreview } from './preview.js';
import { ResultImprovements } from '../results/result-notes.js';
import { ensurePage, switchTab } from '../router.js';
import { refreshImageList } from '../run/image-list.js';
import { openView3d } from '../shell/open-view3d.js';
import { refreshResultsList, updateCustomSelectDisplay } from '../shell/result-list.js';
import { Workbench } from '../shell/workbench.js';

/**
 * Initialize file manager tab
 */
export function initializeFileManager() {
    // Load every user-owned file, not only completed analysis outputs.
    refreshUserFiles();
}

export function fileManagerStatus(message, type = 'info') {
    const target = document.getElementById('fileManagerStatus');
    if (target) {
        target.className = `status-${type}`;
        target.textContent = message;
    } else {
        showStatus('solverStatus', message, type);
    }
}

export function fileOperationProgress(label, completed, total) {
    const panel = document.getElementById('fileOperationProgress');
    if (!panel) return;
    panel.hidden = !label;
    if (!label) return;
    document.getElementById('fileOperationLabel').textContent = label;
    const bar = document.getElementById('fileOperationBar');
    if (Number.isFinite(total) && total > 0) {
        bar.max = total;
        bar.value = Math.min(total, Math.max(0, completed || 0));
    } else bar.removeAttribute('value');
}

const USER_FILE_CATEGORY_LABEL = {
    configs: 'Configurations',
    images: 'Input images',
    libraries: 'Material libraries',
    models: '3D models',
    results: 'Results',
};

function userFileKey(file) {
    return `${file.category}\u0000${file.name}`;
}

function visibleUserFiles() {
    const files = AppState.userFiles || [];
    const filter = document.getElementById('fileManagerFilter')?.value || 'all';
    const categoryFiles = filter === 'all' ? files : files.filter(file => file.category === filter);
    return WorkspaceCore.files(categoryFiles, document.getElementById('fileManagerSearch')?.value || '',
        document.getElementById('fileManagerSort')?.value || 'modified');
}

export function updateUserFileSelectionControls() {
    const visible = visibleUserFiles();
    const selected = AppState.userFileSelection;
    const visibleSelected = visible.filter(file => selected.has(userFileKey(file))).length;
    const totalSelected = (AppState.userFiles || [])
        .filter(file => selected.has(userFileKey(file))).length;
    const selectAll = document.getElementById('selectAllUserFiles');
    if (selectAll) {
        selectAll.checked = visible.length > 0 && visibleSelected === visible.length;
        selectAll.indeterminate = visibleSelected > 0 && visibleSelected < visible.length;
        selectAll.disabled = visible.length === 0;
    }
    const deleteButton = document.getElementById('deleteSelectedUserFilesBtn');
    if (deleteButton) {
        deleteButton.hidden = totalSelected === 0;
        deleteButton.disabled = totalSelected === 0 || !!AppState.fileDeleteBusy || !!AppState.fileImportBusy;
    }
    document.querySelectorAll('.user-file-actions .btn-danger').forEach(button => { button.disabled = !!AppState.fileDeleteBusy || !!AppState.fileImportBusy; });
    for (const id of ['importBackupButton', 'uploadModelButton']) {
        const importButton = document.getElementById(id);
        if (importButton) importButton.disabled = !!AppState.fileDeleteBusy || !!AppState.fileImportBusy;
    }
    const count = document.getElementById('userFileSelectedCount');
    if (count) count.textContent = totalSelected ? `${totalSelected} selected` : '';
}

export function userFileSelectionChanged(checkbox) {
    const file = fileManagerRow(checkbox);
    if (!file) return;
    const key = userFileKey(file);
    if (checkbox.checked) AppState.userFileSelection.add(key);
    else AppState.userFileSelection.delete(key);
    updateUserFileSelectionControls();
}

export function toggleAllUserFiles(checked) {
    for (const file of visibleUserFiles()) {
        const key = userFileKey(file);
        if (checked) AppState.userFileSelection.add(key);
        else AppState.userFileSelection.delete(key);
    }
    document.querySelectorAll('.user-file-checkbox').forEach(checkbox => {
        checkbox.checked = checked;
    });
    updateUserFileSelectionControls();
}

function userFileHtml(file) {
    const category = escapeHtml(file.category);
    const name = escapeHtml(file.name);
    const result = file.category === 'results', size = fmtBytes(Number(file.size) || 0);
    const title = result ? escapeHtml(resultName(file)) : name;
    const detail = result ? [file.kind === 'result3d' ? '3D' : '', size, title === name ? '' : file.name].filter(Boolean).join(', ') : `${size}, ${when(file.modified)}`;
    const in3d = file.category === 'models' || file.kind === 'result3d';
    const open = `<button class="btn-secondary btn-small" onclick="fileManagerOpen(this)">${in3d ? 'Show in 3D' : result ? 'Preview' : 'Open'}</button>`;
    const download = result ? '' : '<button onclick="fileManagerDownload(this)">Download</button>';
    const checked = AppState.userFileSelection.has(userFileKey(file)) ? ' checked' : '';
    return `<div class="user-file-item" data-category="${category}" data-name="${name}">
        <input type="checkbox" class="user-file-checkbox"${checked}
               aria-label="Select ${title}" onchange="userFileSelectionChanged(this)">
        <div class="user-file-info">
            <div class="user-file-name">${title}</div>
            <div class="user-file-meta">${escapeHtml(detail)}</div>
        </div>
        <div class="user-file-actions">
            ${open}
            <details class="menu menu-right"><summary class="btn-small" aria-label="More for ${title}">More</summary>
                <div class="menu-panel">
                    ${download}
                    <button onclick="fileManagerEdit(this)">${result ? 'Name and notes…' : 'Rename…'}</button>
                    <button class="btn-danger" onclick="fileManagerDelete(this)">Delete…</button>
                </div>
            </details>
        </div>
    </div>`;
}

export function renderUserFiles() {
    const list = document.getElementById('userFilesList');
    if (!list) return;
    const visible = visibleUserFiles();
    if (visible.length === 0) {
        list.innerHTML = `<p class="page-intro">${(AppState.userFiles || []).length ? 'No file matches the search and the filter.' : 'No files yet. They appear here as you save configurations, upload images and run analyses.'}</p>`;
        updateUserFileSelectionControls();
        return;
    }
    const order = ['configs', 'images', 'libraries', 'models', 'results'];
    let html = '';
    for (const category of order) {
        const group = visible.filter(file => file.category === category);
        if (!group.length) continue;
        html += `<h3 class="file-category-heading">${USER_FILE_CATEGORY_LABEL[category]} <span>${group.length}</span></h3>`;
        html += group.map(userFileHtml).join('');
    }
    list.innerHTML = html;
    updateUserFileSelectionControls();
}

export async function refreshUserFiles({ preserveStatus = false } = {}) {
    const list = document.getElementById('userFilesList');
    if (!list) return;
    // the list stays while it is read again, so that the page does not jump
    if (!AppState.userFiles?.length) list.innerHTML = '<p class="page-intro">Loading…</p>';
    try {
        const response = await fetch(`/api/user-files?userId=${encodeURIComponent(AppState.userId)}`);
        const result = await response.json();
        if (!response.ok || !result.success) throw new Error(result.error || 'Failed to load files');
        AppState.userFiles = result.files || [];
        const availableKeys = new Set(AppState.userFiles.map(userFileKey));
        AppState.userFileSelection = new Set(
            [...AppState.userFileSelection].filter(key => availableKeys.has(key))
        );
        renderUserFiles();
        if (!preserveStatus) fileManagerStatus('');
    } catch (error) {
        list.innerHTML = '<p class="page-intro">The files could not be listed.</p>';
        const previous = preserveStatus ? document.getElementById('fileManagerStatus')?.textContent : '';
        fileManagerStatus(previous ? `${previous}\nList refresh failed: ${error.message}` : error.message, 'error');
    }
}

function fileManagerRow(button) {
    const row = button && button.closest('.user-file-item');
    return row ? { category: row.dataset.category, name: row.dataset.name } : null;
}

export async function fileManagerOpen(button) {
    const file = fileManagerRow(button);
    if (!file) return;
    try {
        if (file.category === 'configs') {
            if (!await switchTab('config')) return;
            await refreshConfigList();
            const select = document.getElementById('configFileSelect');
            select.value = file.name;
            await loadSelectedConfig();
        } else if (file.category === 'images') {
            if (!await switchTab('run')) return;
            document.getElementById('inputImagePanel')?.classList.add('opened'); // also beside a 3D configuration
            await refreshImageList();
            const select = document.getElementById('imageSelect');
            select.value = file.name;
            (await import('../run/images.js')).loadSelectedImage();
        } else if (file.category === 'libraries') {
            // The dialog and its editor belong to the configuration page.
            await ensurePage('config');
            const library = await import('../config/material-library.js');
            await library.openLibraryManager();
            await library.selectLibraryFile(file.name);
        } else if (file.category === 'models' || AppState.userFiles.some(f => f.kind === 'result3d' && f.name === file.name)) {
            await openView3d(`${file.category}/${file.name}`);
        } else if (file.category === 'results') {
            await showOutputPreview(file.name);
        }
    } catch (error) {
        fileManagerStatus(`Open failed: ${error.message}`, 'error');
    }
}

export async function fileManagerDownload(button) {
    const file = fileManagerRow(button);
    if (!file || file.category === 'results') return;
    let url;
    if (file.category === 'configs') {
        url = `/api/config?file=${encodeURIComponent(file.name)}&userId=${encodeURIComponent(AppState.userId)}`;
    } else if (file.category === 'libraries') {
        url = `/api/material-libraries/${encodeURIComponent(file.name)}?userId=${encodeURIComponent(AppState.userId)}`;
    } else if (file.category === 'models') {
        url = `/api/models/${encodeURIComponent(file.name)}?userId=${encodeURIComponent(AppState.userId)}`;
    } else {
        url = `/uploads/${encodeURIComponent(AppState.userId)}/${encodeURIComponent(file.name)}`;
    }
    try {
        const response = await fetch(url);
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        const blob = await response.blob();
        const link = document.createElement('a');
        link.href = URL.createObjectURL(blob);
        link.download = file.name;
        document.body.appendChild(link); link.click(); link.remove();
        URL.revokeObjectURL(link.href);
    } catch (error) {
        fileManagerStatus(`Download failed: ${error.message}`, 'error');
    }
}

export async function uploadModelFile(input) {
    const file = input && input.files && input.files[0];
    if (input) input.value = '';   // re-selecting the same file fires change again
    if (!file || AppState.fileImportBusy || AppState.fileDeleteBusy) return;
    if (!AppState.userId) { fileManagerStatus('No user session yet', 'error'); return; }
    AppState.fileImportBusy = true;
    updateUserFileSelectionControls();
    let message = '', type = 'success';
    try {
        fileOperationProgress(`Uploading ${file.name}…`);
        if (!await uploadModel(file)) return;
        message = `Uploaded ${file.name}. A 3D configuration names it as models/${file.name}.`;
    } catch (error) {
        message = `Upload failed: ${error.message}`; type = 'error';
    } finally {
        AppState.fileImportBusy = false;
        fileOperationProgress();
        updateUserFileSelectionControls();
        if (message) { if (type === 'success') await refreshUserFiles(); fileManagerStatus(message, type); }
    }
}

// One editor shell for both file names and result notes. A target captures the
// workspace and revision at open time, so a stale dialog cannot overwrite edits.
let fileEditorTarget = null, fileEditorGeneration = 0;

function fileEditorDirty(target = fileEditorTarget) {
    return !!target?.ready && (document.getElementById('fileEditNewName').value !== target.originalName ||
        (target.category === 'results' && document.getElementById('fileEditDescription').value !== target.originalDescription));
}

function fileEditorStatus(message, error = false) {
    const status = document.getElementById('fileEditStatus');
    status.textContent = message; status.dataset.state = error ? 'error' : 'info';
}

export function fileEditorChanged() {
    const target = fileEditorTarget; if (!target || target.busy) return;
    document.getElementById('fileEditNewName').setAttribute('aria-invalid', 'false');
    fileEditorStatus(''); document.getElementById('fileEditDiscard').hidden = true;
    document.getElementById('fileEditSave').disabled = !fileEditorDirty();
}

export function keepFileEditorChanges() {
    document.getElementById('fileEditDiscard').hidden = true;
    document.getElementById('fileEditNewName').focus();
}

export function closeFileEditor(discard = false) {
    const target = fileEditorTarget; if (target?.busy) return;
    if (!discard && fileEditorDirty()) {
        document.getElementById('fileEditDiscard').hidden = false;
        document.querySelector('#fileEditDiscard button').focus(); return;
    }
    ++fileEditorGeneration; fileEditorTarget = null;
    document.getElementById('fileEditDialog').close();
    if (target?.opener?.isConnected) target.opener.focus();
    else document.getElementById('fileManagerSearch')?.focus();
}

export async function fileManagerEdit(button) {
    const file = fileManagerRow(button); if (!file) return;
    const dialog = document.getElementById('fileEditDialog'); if (dialog.open) return;
    if (file.category === 'configs' && file.name === AppState.loadedConfigFile && (AppState.configSaving || AppState.configLoadPending)) {
        fileManagerStatus('Wait for the configuration operation to finish before editing.', 'error'); return;
    }
    const generation = ++fileEditorGeneration;
    const target = fileEditorTarget = {...file, workspace:AppState.userId, opener:button, ready:false, busy:false};
    const name = document.getElementById('fileEditNewName'), notes = document.getElementById('fileEditDescription');
    document.getElementById('fileEditTitle').textContent = file.category === 'results' ? 'Edit result' : 'Edit file';
    document.getElementById('fileEditCategory').textContent = USER_FILE_CATEGORY_LABEL[file.category] || file.category;
    document.getElementById('fileEditName').textContent = file.name;
    document.getElementById('fileEditDescriptionField').hidden = file.category !== 'results';
    document.getElementById('fileEditHelp').textContent = 'References in YAML are not updated when you rename a file.' +
        (file.category === 'images' ? ' Keep the original image extension.' : file.category === 'models' ? ' Keep the original model extension.' : ['configs','libraries'].includes(file.category) ? ' Keep a .yaml or .yml extension.' : '');
    document.getElementById('fileEditSave').textContent = 'Save changes';
    document.getElementById('fileEditSave').disabled = true;
    document.getElementById('fileEditCancel').disabled = false;
    document.getElementById('fileEditClose').disabled = false;
    document.getElementById('fileEditDiscard').hidden = true;
    dialog.setAttribute('aria-busy', 'true');
    name.value = file.name; notes.value = ''; name.disabled = notes.disabled = true; name.setAttribute('aria-invalid','false');
    fileEditorStatus('Loading file details…'); dialog.showModal();
    try {
        const [meta, description] = await Promise.all([
            workspaceFileMeta(file.category + '/' + file.name),
            file.category === 'results' ? (async () => {
                const response = await fetch('/api/user-outputs/' + encodeURIComponent(file.name) + '/description?userId=' + encodeURIComponent(target.workspace));
                const data = await response.json(); if (!response.ok || !data.success) throw Error(data.error || 'The notes could not be read');
                return data;
            })() : null
        ]);
        if (generation !== fileEditorGeneration || !dialog.open) return;
        if (target.workspace !== AppState.userId) throw Error('Workspace changed. Close this dialog and reopen the file.');
        target.revision = meta.revision; target.descriptionRevision = description?.revision;
        target.originalName = file.name; target.originalDescription = description?.description || ''; target.ready = true;
        notes.value = target.originalDescription; name.disabled = notes.disabled = false; fileEditorStatus(''); name.focus();
        name.setSelectionRange(0, file.category === 'results' ? name.value.length : (name.value.lastIndexOf('.') > 0 ? name.value.lastIndexOf('.') : name.value.length));
    } catch(error) { if (generation === fileEditorGeneration) fileEditorStatus(error.message, true); }
    finally { if (generation === fileEditorGeneration) dialog.setAttribute('aria-busy','false'); }
}

function fileRenameError(target, value) {
    if (!value.trim()) return 'Enter a file name.';
    if (value !== value.trim()) return 'Remove spaces at the beginning or end of the name.';
    if (value.length > 100 || /[\\/<>:"|?*\x00-\x1f]/.test(value) || /[. ]$/.test(value)) return 'Use a name of up to 100 characters without path separators or reserved filename characters.';
    if (['configs','libraries'].includes(target.category) && !/\.(yaml|yml)$/.test(value)) return 'Use a .yaml or .yml extension.';
    if (target.category === 'images' && value.slice(value.lastIndexOf('.')).toLowerCase() !== target.name.slice(target.name.lastIndexOf('.')).toLowerCase()) return 'Keep the original image filename extension.';
    if (target.category === 'models' && value.slice(value.lastIndexOf('.')).toLowerCase() !== target.name.slice(target.name.lastIndexOf('.')).toLowerCase()) return 'Keep the original model filename extension.';
    return '';
}

export async function saveFileEditor() {
    const target = fileEditorTarget;
    if (!target?.ready || target.busy || !fileEditorDirty()) return;
    const name = document.getElementById('fileEditNewName'), notes = document.getElementById('fileEditDescription');
    const newName = name.value, description = notes.value;
    if (target.workspace !== AppState.userId) { fileEditorStatus('Workspace changed. Close this dialog and reopen the file.',true); return; }
    const validation = newName !== target.originalName ? fileRenameError(target,newName) : '';
    if (validation) { fileEditorStatus(validation,true); name.setAttribute('aria-invalid','true'); name.focus(); return; }
    target.busy = true; name.disabled = notes.disabled = true;
    const dialog = document.getElementById('fileEditDialog'), save = document.getElementById('fileEditSave');
    save.disabled = true; save.textContent = 'Saving…';
    document.getElementById('fileEditCancel').disabled = true; document.getElementById('fileEditClose').disabled = true;
    document.getElementById('fileEditDiscard').hidden = true; dialog.setAttribute('aria-busy','true'); fileEditorStatus('Saving changes…');
    let renamed = false, warning = '';
    try {
        if (newName !== target.originalName) {
            warning = await renameWorkspaceFile(target,newName) || '';
            renamed = true;
            document.getElementById('fileEditName').textContent = newName;
        }
        if (target.category === 'results' && description !== target.originalDescription) {
            const response = await fetch('/api/user-outputs/' + encodeURIComponent(target.name) + '/description', {method:'PUT',headers:{'Content-Type':'application/json'},
                body:JSON.stringify({userId:target.workspace,description,expectedRevision:target.descriptionRevision})});
            const data = await response.json(); if (!response.ok || !data.success) throw Error(data.error || 'The notes were not saved');
            target.descriptionRevision = data.revision; target.originalDescription = description;
            if (target.workspace === AppState.userId) {
                ResultImprovements.syncDescription?.(target.name,description,data.revision);
                await refreshResultsList().catch(()=>{ warning='Changes saved, but the results list could not be refreshed.'; });
            }
        }
        target.busy = false; closeFileEditor(true);
        if (target.workspace === AppState.userId) fileManagerStatus(warning || 'Changes saved for ' + target.name + '.',warning ? 'error' : 'success');
    } catch(error) {
        fileEditorStatus((renamed ? 'The name is saved, the notes are not. ' : '') + error.message.replace(/[.\s]*$/, '.') + ' Your unsaved input has been kept.',true);
    } finally {
        target.busy = false;
        if (fileEditorTarget === target) {
            name.disabled = notes.disabled = false; save.disabled = !fileEditorDirty(); save.textContent = 'Save changes';
            document.getElementById('fileEditCancel').disabled = false; document.getElementById('fileEditClose').disabled = false;
            dialog.setAttribute('aria-busy','false'); (renamed ? notes : name).focus();
        }
    }
}

async function renameWorkspaceFile(target, newName) {
    const file = {...target}, workspace = target.workspace;
    const response = await fetch('/api/user-files/rename', {method:'PUT', headers:{'Content-Type':'application/json'},
        body:JSON.stringify({userId:workspace,category:file.category,name:file.name,newName,revision:target.revision})});
    const data = await response.json();
    if (!response.ok || !data.success) throw Error(data.error || 'Rename failed');
    target.name = newName; target.originalName = newName; target.revision = data.file?.revision || target.revision;
    if (workspace !== AppState.userId) return;
    const complete = await followRename(file, newName);
    return data.warning || (complete ? '' : 'The file was renamed, but a list could not be refreshed.');
}

/** The pages go on with a file {category, name} under its new name. False: a list could not be refreshed. */
export async function followRename(file, newName) {
    const configActive = file.category === 'configs' && AppState.loadedConfigFile === file.name;
    const imageActive = file.category === 'images' && AppState.uploadedImageFilename === file.name;
    const resultPath = AppState.resultsData?.currentResult;
    const resultActive = file.category === 'results' && resultPath && resultPath.split('/').pop() === file.name;
    const kept = { configs: 'config', images: 'image', results: 'result' }[file.category]; // what the next visit opens
    if (kept && recall(kept) === file.name) remember(kept, newName);
    if (configActive) AppState.loadedConfigFile = newName;
    if (imageActive) AppState.uploadedImageFilename = newName;
    if (file.category === 'libraries') {
        if (AppState.selectedLibrary === file.name) {
            AppState.selectedLibrary = newName;
            setCookie('magfdm_last_library', newName, 365);
            document.getElementById('activeLibraryName').textContent = newName;
        }
        if (AppState.currentLibraryFile === file.name) {
            AppState.currentLibraryFile = newName;
            AppState.libraryLoadGeneration = (AppState.libraryLoadGeneration || 0) + 1;
            document.getElementById('libEditFilename').textContent = newName;
        }
        if (AppState.detectLibraryName === file.name) AppState.detectLibraryName = newName;
    }
    if (resultActive) {
        AppState.resultsData.currentResult = resultPath.slice(0, resultPath.lastIndexOf('/') + 1) + newName;
        ResultImprovements.rename(file.name, newName);
    }
    if (AppState.userFileSelection.delete(userFileKey(file))) AppState.userFileSelection.add(userFileKey({...file,name:newName}));
    await refreshUserFiles({preserveStatus:true});
    const refreshed = await Promise.allSettled([refreshConfigList(), refreshImageList(), refreshResultsList()]);
    if (configActive) { const select=document.getElementById('configFileSelect'); select.value=newName; syncConfigPicker(); }
    if (imageActive) { const select=document.getElementById('imageSelect'); select.value=newName; (await import('../run/images.js')).loadSelectedImage(); }
    if (resultActive) { const select=document.getElementById('resultSelect'); select.value=AppState.resultsData.currentResult; updateCustomSelectDisplay(select.value); }
    Workbench.refresh();
    return refreshed.every(r => r.status === 'fulfilled');
}

export async function fileManagerDelete(button) {
    const file = fileManagerRow(button);
    if (file) return deleteUserFiles([file]);
}

export async function deleteSelectedUserFiles() {
    if (AppState.fileDeleteBusy || AppState.fileImportBusy) return;
    const selected = (AppState.userFiles || []).filter(file => AppState.userFileSelection.has(userFileKey(file)));
    return deleteUserFiles(selected);
}

async function deleteUserFiles(selected) {
    if (AppState.fileDeleteBusy || AppState.fileImportBusy || !selected.length || !confirm(`Delete ${selected.length} selected item(s)? This action cannot be undone.`)) return;
    selected.forEach(file=>AppState.userFileSelection.add(userFileKey(file)));
    AppState.fileDeleteBusy = true;
    updateUserFileSelectionControls();
    let submitted = false, operationId = null;
    try {
        const files = [], metadataStarted=performance.now();
        fileOperationProgress(`Checking 0/${selected.length} item(s)…`, 0, selected.length);
        for (const file of selected) {
            fileManagerStatus(`Checking ${files.length + 1}/${selected.length}: ${file.name}`, 'info');
            fileOperationProgress(`Checking ${files.length + 1}/${selected.length}: ${file.name}`, files.length, selected.length);
            const response = await fetch(`/api/workspace/file?userId=${encodeURIComponent(AppState.userId)}&id=${encodeURIComponent(`${file.category}/${file.name}`)}`, {signal:AbortSignal.timeout(30000)});
            const data = await response.json();
            if (!response.ok || !data.file) throw Error(data.error || 'File metadata unavailable');
            files.push({id:`${file.category}/${file.name}`, revision:data.file.revision});
        }
        recordMetric('delete-metadata',performance.now()-metadataStarted,{count:files.length});
        fileOperationProgress(`Deleting 0/${files.length} item(s)…`, 0, files.length);
        const outcomes = []; let interruptionMessage = '';
        // The server accepts at most 100 targets per durable operation. Keep
        // Select all usable for larger lists without losing earlier outcomes.
        for (let offset = 0; offset < files.length; offset += 100) {
            submitted = true; operationId = null;
            const response = await fetch('/api/file-operations', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({userId:AppState.userId, files:files.slice(offset,offset+100)}), signal:AbortSignal.timeout(30000)});
            const data = await response.json();
            if (!response.ok || !data.success) throw Error(data.error || 'Delete request failed');
            operationId = data.operation.id;
            const operation = await watchFileOperation(data.operation, offset, files.length);
            if (!operation) return;
            outcomes.push(...operation.results);
            if (operation.status !== 'complete') { interruptionMessage = operation.message || 'Refresh files before retrying.'; break; }
        }
        showFileOperationOutcome(outcomes, outcomes.length === files.length ? 'complete' : 'interrupted', interruptionMessage);
    } catch (error) {
        fileManagerStatus(submitted ? `${error.message}. Check ${operationId ? `operation ${operationId}` : 'operation status'} before retrying.` : `Deletion was not submitted: ${error.message}`, 'error');
    } finally {
        AppState.fileDeleteBusy = false;
        const refreshStarted=performance.now();
        try {await refreshUserFiles({preserveStatus:true});}
        finally {fileOperationProgress();updateUserFileSelectionControls();recordMetric('delete-list-refresh',performance.now()-refreshStarted);}
    }
}

async function watchFileOperation(operation, offset = 0, total = operation.total) {
    const user = AppState.userId;
    while (operation.status === 'running') {
        fileManagerStatus(`${operation.id}: ${operation.results.length}/${operation.total} ${operation.current || ''}`, 'info');
        fileOperationProgress(`Deleting ${offset + operation.results.length}/${total}: ${operation.current || 'Preparing…'}`, offset + operation.results.length, total);
        await new Promise(resolve => setTimeout(resolve, 750));
        if (AppState.userId !== user) return;
        const response = await fetch(`/api/file-operations/${operation.id}?userId=${encodeURIComponent(user)}`, {signal:AbortSignal.timeout(30000)});
        const data = await response.json();
        if (!response.ok || !data.success) throw Error(data.error || 'Operation status unavailable');
        operation = data.operation;
    }
    fileOperationProgress(`Deleted ${offset + operation.results.length}/${total} item(s)`, offset + operation.results.length, total);
    for (const result of operation.results) if (result.success) {
        const file = (AppState.userFiles || []).find(f => `${f.category}/${f.name}` === result.id);
        if (file) AppState.userFileSelection.delete(userFileKey(file));
    }
    for(const result of operation.results)recordMetric('delete-server',result.elapsedMs||0,{operation:operation.id,id:result.id,success:result.success});
    showFileOperationOutcome(operation.results, operation.status, operation.message);
    await Promise.allSettled([refreshResultsList(), refreshConfigList(), refreshImageList()]);
    clearFilePreview({hide:true});
    return operation;
}

function showFileOperationOutcome(results, status, message = '') {
    const succeeded = results.filter(result => result.success).length;
    const failures = results.filter(result => !result.success);
    const details = failures.map(result => `${result.id}: ${result.error || 'Deletion failed'}${result.code ? ` (${result.code})` : ''}`).join('\n');
    const title = status !== 'complete' ? 'Deletion interrupted' : failures.length ? 'Deletion failed for some items' : 'Deletion succeeded';
    fileManagerStatus(`${title}: ${succeeded} ${status === 'complete' ? 'deleted' : 'confirmed deleted'}, ${failures.length} failed.${details ? '\n'+details : ''}${message ? '\n'+message : ''}`, failures.length || status !== 'complete' ? 'error' : 'success');
}

// Follow a deletion that is still running on the server. The page is already in use here,
// so finished operations must not touch its status, preview or busy state.
export async function restoreFileOperations() {
    let following = false;
    try {
        const response = await fetch(`/api/file-operations?userId=${encodeURIComponent(AppState.userId)}`);
        const data = await response.json();
        if (!response.ok || !data.success) return;
        const pending = data.operations.find(op => op.status === 'running');
        if (!pending || AppState.fileDeleteBusy) return;
        following = true;
        AppState.fileDeleteBusy = true; updateUserFileSelectionControls();
        await watchFileOperation(pending);
        // The list on the page was read while files were still being deleted.
        await refreshUserFiles({preserveStatus:true});
    } catch(error) { fileManagerStatus(error.message,'error'); }
    finally {if(following){AppState.fileDeleteBusy=false;fileOperationProgress();updateUserFileSelectionControls();}}
}
