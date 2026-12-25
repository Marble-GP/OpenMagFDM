// Backup export and import.
import { refreshConfigList } from '../config/documents.js';
import { ApiSession } from '../core/api-session.js';
import { AppState } from '../core/state.js';
import { resultName } from '../core/names.js';
import { escapeHtml, fmtBytes } from '../core/ui.js';
import {
    fileManagerStatus, fileOperationProgress, refreshUserFiles, updateUserFileSelectionControls,
} from './file-manager.js';
import { refreshImageList } from '../run/image-list.js';
import { refreshResultsList } from '../shell/result-list.js';

// Your configs, uploaded images, and material libraries live server-side keyed
// by a browser cookie, and are pruned after long inactivity. Export downloads
// them all as one JSON file; Import restores them into the current browser's
// session (useful after clearing the cache or moving to a new device).
// ---- Export modal: pick individual files (configs / images / libraries /
// results) to include in a .zip backup, with per-file sizes, a running total,
// and incremental rendering so a large results tree stays responsive. ----
const BACKUP_CAT_LABEL = {
    configs: 'Configurations', images: 'Input images',
    libraries: 'Material libraries', models: '3D models', results: 'Results',
};

const BACKUP_RENDER_BATCH = 150;

export async function openBackupModal() {
    if (!AppState.userId) { fileManagerStatus('No user session yet', 'error'); return; }
    const modal = document.getElementById('backupModal');
    const list = document.getElementById('backupModalList');
    list.innerHTML = '<p class="page-intro">Loading…</p>';
    modal.style.display = 'flex';
    let manifest;
    try {
        manifest = await fetch(`/api/backup-manifest?userId=${encodeURIComponent(AppState.userId)}`).then(r => r.json());
        if (!manifest.success) throw new Error(manifest.error || 'failed');
    } catch (err) {
        list.innerHTML = `<p class="page-intro">The files could not be listed: ${escapeHtml(err.message)}</p>`;
        return;
    }
    // Build the flat model: ordered rows (category headers + items), a size map,
    // per-category entry lists, and a selection Set (default = all but results).
    const rows = [], sizeByEntry = new Map(), catItems = {}, folderItems = {};
    const selected = new Set();
    let totalSize = 0, totalCount = 0;
    for (const cat of Object.keys(BACKUP_CAT_LABEL)) {
        const files = (manifest.categories && manifest.categories[cat]) || [];
        catItems[cat] = [];
        if (!files.length) continue;
        rows.push({ type: 'header', cat });
        for (const f of files) {
            const entry = `${cat}/${f.path}`;
            // the files of a result, under its name; one beside the results is of none of them
            const folder = cat === 'results' && f.path.includes('/') ? f.path.split('/')[0] : null;
            if (folder && !Object.hasOwn(folderItems, folder)) {
                const result = (AppState.userFiles || []).find(file => file.category === 'results' && file.name === folder);
                folderItems[folder] = [];
                rows.push({ type: 'folder', folder, title: result ? resultName(result) : folder });
            }
            rows.push({ type: 'item', cat, entry, size: f.size });
            sizeByEntry.set(entry, f.size);
            catItems[cat].push(entry);
            if (folder) folderItems[folder].push(entry);
            totalSize += f.size; totalCount++;
            if (cat !== 'results') selected.add(entry);   // results default OFF (large)
        }
    }
    AppState.backup = { rows, sizeByEntry, catItems, folderItems, selected, totalSize, totalCount, rendered: 0 };
    list.innerHTML = '';
    list.onscroll = () => {
        if (list.scrollTop + list.clientHeight >= list.scrollHeight - 120) backupRenderMore();
    };
    if (totalCount === 0) {
        list.innerHTML = '<p class="page-intro">There is nothing to export yet.</p>';
    } else {
        backupRenderMore();
    }
    backupUpdateSummary();
}

export function closeBackupModal() { document.getElementById('backupModal').style.display = 'none'; }

function backupRenderMore() {
    const b = AppState.backup; if (!b) return;
    const list = document.getElementById('backupModalList');
    const end = Math.min(b.rendered + BACKUP_RENDER_BATCH, b.rows.length);
    const frag = document.createDocumentFragment();
    for (let i = b.rendered; i < end; i++) {
        const row = b.rows[i];
        if (row.type === 'header') {
            const items = b.catItems[row.cat];
            const catSize = items.reduce((s, e) => s + (b.sizeByEntry.get(e) || 0), 0);
            const h = document.createElement('label');
            h.className = 'backup-group';
            h.innerHTML =
                `<input type="checkbox" data-cat-header="${row.cat}" onchange="backupToggleCategory('${row.cat}', this.checked)"> ` +
                `${BACKUP_CAT_LABEL[row.cat]} <span>${items.length} file${items.length === 1 ? '' : 's'}, ${fmtBytes(catSize)}</span>`;
            frag.appendChild(h);
        } else if (row.type === 'folder') {
            const items = b.folderItems[row.folder];
            const label = document.createElement('label');
            label.className = 'backup-group backup-folder';
            label.innerHTML =
                `<input type="checkbox" data-folder="${escapeHtml(row.folder)}" onchange="backupToggleFolder(this)"> ` +
                `${escapeHtml(row.title)} <span>${items.length} file${items.length === 1 ? '' : 's'}, ${fmtBytes(items.reduce((s, e) => s + (b.sizeByEntry.get(e) || 0), 0))}</span>`;
            frag.appendChild(label);
        } else {
            const label = document.createElement('label');
            label.className = 'backup-item';
            const path = row.entry.slice(row.cat.length + 1);
            const shown = row.cat === 'results' ? path.slice(path.indexOf('/') + 1) : path;
            label.innerHTML =
                `<input type="checkbox" data-entry="${escapeHtml(row.entry)}" ${b.selected.has(row.entry) ? 'checked' : ''} onchange="backupToggleItem(this)"> ` +
                `<span>${escapeHtml(shown)}</span>` +
                `<span>${fmtBytes(row.size)}</span>`;
            frag.appendChild(label);
        }
    }
    list.appendChild(frag);
    b.rendered = end;
    backupSyncHeaderChecks();
}

export function backupToggleItem(cb) {
    const b = AppState.backup; if (!b) return;
    const entry = cb.getAttribute('data-entry');
    if (cb.checked) b.selected.add(entry); else b.selected.delete(entry);
    backupSyncHeaderChecks();
    backupUpdateSummary();
}

export function backupToggleFolder(cb) {
    const b = AppState.backup; if (!b) return;
    for (const e of b.folderItems[cb.dataset.folder]) { if (cb.checked) b.selected.add(e); else b.selected.delete(e); }
    document.querySelectorAll('#backupModalList input[data-entry]').forEach(item => {
        if (item.dataset.entry.startsWith(`results/${cb.dataset.folder}/`)) item.checked = cb.checked;
    });
    backupSyncHeaderChecks();
    backupUpdateSummary();
}

export function backupToggleCategory(cat, on) {
    const b = AppState.backup; if (!b) return;
    for (const e of b.catItems[cat]) { if (on) b.selected.add(e); else b.selected.delete(e); }
    // Update any rendered item checkboxes for this category.
    document.querySelectorAll(`#backupModalList input[data-entry]`).forEach(cb => {
        const entry = cb.getAttribute('data-entry');
        if (entry.startsWith(cat + '/')) cb.checked = on;
    });
    backupSyncHeaderChecks();
    backupUpdateSummary();
}

export function backupSelectAll(on) {
    const b = AppState.backup; if (!b) return;
    b.selected.clear();
    if (on) for (const row of b.rows) if (row.type === 'item') b.selected.add(row.entry);
    document.querySelectorAll('#backupModalList input[data-entry]').forEach(cb => { cb.checked = on; });
    backupSyncHeaderChecks();
    backupUpdateSummary();
}

export function backupSelectAllExceptResults() {
    const b = AppState.backup; if (!b) return;
    b.selected.clear();
    for (const row of b.rows) if (row.type === 'item' && row.cat !== 'results') b.selected.add(row.entry);
    document.querySelectorAll('#backupModalList input[data-entry]').forEach(cb => {
        const entry = cb.getAttribute('data-entry');
        cb.checked = !entry.startsWith('results/');
    });
    backupSyncHeaderChecks();
    backupUpdateSummary();
}

// Reflect the selection of each category and result on the (rendered) header checkboxes:
// checked = all selected, unchecked = none, indeterminate = partial.
function backupSyncHeaderChecks() {
    const b = AppState.backup; if (!b) return;
    document.querySelectorAll('#backupModalList input[data-cat-header], #backupModalList input[data-folder]').forEach(h => {
        const items = h.dataset.folder ? b.folderItems[h.dataset.folder] : b.catItems[h.getAttribute('data-cat-header')] || [];
        const sel = items.filter(e => b.selected.has(e)).length;
        h.checked = sel === items.length && items.length > 0;
        h.indeterminate = sel > 0 && sel < items.length;
    });
}

function backupUpdateSummary() {
    const b = AppState.backup; if (!b) return;
    let selSize = 0;
    for (const e of b.selected) selSize += (b.sizeByEntry.get(e) || 0);
    document.getElementById('backupModalSummary').textContent =
        `${b.selected.size} of ${b.totalCount} files selected, ${fmtBytes(selSize)} of ${fmtBytes(b.totalSize)}`;
    const btn = document.getElementById('backupDownloadBtn');
    if (btn) btn.disabled = b.selected.size === 0;
}

export async function downloadBackup() {
    const b = AppState.backup; if (!b) return;
    const entries = [...b.selected];
    if (!entries.length) { fileManagerStatus('Select at least one item', 'error'); return; }
    const btn = document.getElementById('backupDownloadBtn');
    const old = btn.textContent; btn.disabled = true; btn.textContent = 'Preparing…';
    try {
        const resp = await fetch('/api/export', {
            method: 'POST', headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ userId: AppState.userId, entries }),
        });
        if (!resp.ok) throw new Error('HTTP ' + resp.status);
        const blob = await resp.blob();
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `omfdm-backup-${new Date().toISOString().slice(0, 10)}.zip`;
        document.body.appendChild(a); a.click(); document.body.removeChild(a);
        URL.revokeObjectURL(url);
        closeBackupModal();
        fileManagerStatus(`Backup downloaded (${entries.length} file(s), ${fmtBytes(blob.size)}).`, 'success');
    } catch (err) {
        fileManagerStatus(`Export failed: ${err.message}`, 'error');
    } finally {
        btn.disabled = false; btn.textContent = old;
    }
}

async function uploadBackupWithProgress(file, userId) {
    const session = await ApiSession.ready;
    return new Promise((resolve, reject) => {
        const request = new XMLHttpRequest();
        request.open('POST', '/api/import');
        if (session.mode === 'shared') request.setRequestHeader('X-CSRF-Token', session.csrf);
        request.upload.onprogress = event => {
            if (event.lengthComputable) {
                fileOperationProgress(`Uploading backup: ${Math.round(event.loaded / event.total * 100)}%`, event.loaded, event.total);
                if (event.loaded === event.total) fileOperationProgress('Upload complete; inspecting ZIP…');
            }
        };
        request.onload = () => {
            let data;
            try { data = JSON.parse(request.responseText); }
            catch { reject(Error('Backup inspection returned an invalid response')); return; }
            if (request.status === 401 && session.mode === 'shared') location.replace('/login.html');
            resolve(data);
        };
        request.onerror = () => reject(Error('Backup upload failed; check the connection'));
        request.onabort = () => reject(Error('Backup upload was interrupted'));
        const body = new FormData();
        body.append('backup', file, file.name);
        body.append('userId', userId);
        request.send(body);
    });
}

export async function importUserData(input) {
    if (AppState.fileImportBusy || AppState.fileDeleteBusy) return;
    const file = input && input.files && input.files[0];
    input.value = '';   // reset so re-selecting the same file fires change again
    if (!file) return;
    if (!AppState.userId) { fileManagerStatus('No user session yet', 'error'); return; }
    AppState.fileImportBusy = true;
    updateUserFileSelectionControls();
    try {
        fileOperationProgress('Checking available storage…');
        const admission = await fetch('/api/import/check', {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({userId:AppState.userId,size:file.size})}).then(r=>r.json());
        if (!admission.success) throw new Error(admission.error || 'Backup exceeds available storage');
        fileOperationProgress('Uploading backup…');
        const preview = await uploadBackupWithProgress(file, AppState.userId);
        if (!preview.success) throw new Error(preview.error || 'Backup inspection failed');
        const replacements = preview.files.filter(f => f.expectedRevision !== null).length;
        fileOperationProgress('Waiting for import confirmation…');
        if (!preview.files.length || !confirm(`Import ${preview.files.length} file(s)?\n${replacements} existing file(s) will be permanently replaced.\n\nUnsaved editor contents will not be changed.`)) {
            await fetch(`/api/import/${preview.transferId}?userId=${encodeURIComponent(AppState.userId)}`, {method:'DELETE'});
            return;
        }
        fileOperationProgress(`Importing ${preview.files.length} file(s)…`);
        const res = await fetch('/api/import/commit', {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({userId:AppState.userId,transferId:preview.transferId,files:preview.files.map(f=>({id:f.id,revision:f.expectedRevision}))})}).then(r=>r.json());
        if (!res.success) {
            const error = new Error(`${res.error || 'Import failed'} (${res.applied?.length || 0} file(s) applied)`);
            error.applied = res.applied || [];
            throw error;
        }
        const w = res.written || {};
        const nSkip = (res.skipped || []).filter(Boolean).length;
        // Refresh the lists so the restored content shows up immediately.
        try { await refreshConfigList(); } catch (_) {}
        try { await refreshImageList(); } catch (_) {}
        try { await refreshResultsList(); } catch (_) {}
        try { await refreshUserFiles(); } catch (_) {}
        fileManagerStatus(
            `Imported ${w.configs || 0} config(s), ${w.images || 0} image(s), ` +
            `${w.libraries || 0} library file(s), ${w.models || 0} 3D model(s), ${w.results || 0} result file(s)` +
            (nSkip ? ` (${nSkip} skipped)` : '') +
            `. Material libraries appear in the Library Manager.`,
            'success');
    } catch (err) {
        if (err.applied?.length) await Promise.allSettled([refreshConfigList(),refreshImageList(),refreshResultsList(),refreshUserFiles({preserveStatus:true})]);
        fileManagerStatus(`Import failed: ${err.message}`, 'error');
    } finally {
        AppState.fileImportBusy = false;
        fileOperationProgress();
        updateUserFileSelectionControls();
    }
}
