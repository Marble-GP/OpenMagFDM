// Material library manager.
import { loadBHMaterialList } from './bh-curves.js';
import { createLibraryCompleter } from './completers.js';
import { getCookie, setCookie } from '../core/session.js';
import { AppState } from '../core/state.js';
import { showStatus } from '../core/ui.js';
import { workspaceFileMeta } from '../core/workspace-files.js';

// Material Library Manager

const LIB_TEMPLATE = `# OpenMagFDM Material Library
# Reference presets in analysis configs via:
#   materials:
#     iron_core:
#       rgb: [128, 128, 128]
#       preset: pure_iron_model
#
# -----------------------------------------------------------------------
# Key formats:
#   mu_r: table    mu_r: [[H1,H2,...],[mur1,mur2,...]]  (PCHIP interpolated)
#   mu_r: formula  mu_r: "5000 / (1 + ($H/200)^2)"
#   B-H:  table    B-H:  [[H1,H2,...],[B1,B2,...]]      (PCHIP interpolated)
#   B-H:  formula  B-H:  "expression with $H"
#
# Permanent magnets: specify Br [T] + magnetization block.
# Formula constants available: mu0 (4pi*1e-7 H/m), pi, exp, sin, cos, ...
# -----------------------------------------------------------------------

material_presets:

  # =========================================================================
  # Soft magnetic materials
  # =========================================================================

  # Silicon steel M19 — example using mu_r point table
  silicon_steel_m19:
    mu_r:
      - [0,    200,  500,  1000, 2000, 5000, 10000]  # H [A/m]
      - [5000, 4500, 3000, 2000, 1000,  500,   200]  # mu_r

  # Pure Iron — continuous function model (~2.1 T saturation)
  pure_iron_model:
    B-H: ($H/(40 + 0.52*$H) + 4*pi*1e-7*$H) * (1.0/(1.0 + exp(-0.1*($H - 40))))

  # Permendur (Fe-Co 49/49) — highest saturation of common soft magnetics (~2.4 T)
  permendur_model:
    B-H: ($H/(14.5 + 0.45*$H) + 4*pi*1e-7*$H) * (1.0/(1.0 + exp(-0.1*($H - 25))))

  # Structural steel (SS400 equivalent) — moderate permeability
  structural_steel_model:
    B-H: ($H/(97.0 + 0.625*$H) + 4*pi*1e-7*$H) * (1.0/(1.0 + exp(-0.1*($H - 20))))

  # =========================================================================
  # Permanent magnets — IEC 60404-8-1 / JIS C 2502 typical values
  #   Br: residual flux density [T]  mu_r: reversible permeability (~1.05 for NdFeB)
  #   angle: 0 = +X direction  (90 = +Y, 180 = -X, 270 = -Y)
  # =========================================================================

  # NdFeB sintered N35  Br=1.19T  Hcb>=764kA/m  Hcj>=955kA/m  BHmax~35MGOe
  NdFeB_N35:
    mu_r: 1.05
    magnetization:
      Br: 1.19
      pattern: parallel
      angle: 0

  # NdFeB sintered N40  Br=1.27T  Hcb>=836kA/m  Hcj>=955kA/m  BHmax~40MGOe
  NdFeB_N40:
    mu_r: 1.05
    magnetization:
      Br: 1.27
      pattern: parallel
      angle: 0

  # NdFeB sintered N45  Br=1.34T  Hcb>=836kA/m  Hcj>=876kA/m  BHmax~45MGOe
  NdFeB_N45:
    mu_r: 1.05
    magnetization:
      Br: 1.34
      pattern: parallel
      angle: 0

  # NdFeB sintered N50  Br=1.42T  Hcb>=796kA/m  Hcj>=876kA/m  BHmax~50MGOe
  NdFeB_N50:
    mu_r: 1.05
    magnetization:
      Br: 1.42
      pattern: parallel
      angle: 0

  # Ferrite sintered high-Br (FB9B equivalent)  Br=0.44T  Hcb>=255kA/m  Hcj>=280kA/m
  ferrite_high_B:
    mu_r: 1.05
    magnetization:
      Br: 0.44
      pattern: parallel
      angle: 0
`;

// Restore the last active material library from its cookie.
export async function restoreActiveLibrary() {
    const lastLibrary = getCookie('magfdm_last_library');
    if (!lastLibrary) return;
    try {
        // Verify the library file still exists on server
        const resp = await fetch(
            `/api/material-libraries/${encodeURIComponent(lastLibrary)}?userId=${AppState.userId}`
        );
        if (resp.ok) {
            AppState.selectedLibrary = lastLibrary;
            document.getElementById('activeLibraryName').textContent = lastLibrary;
            document.getElementById('activeLibraryBadge').style.display = 'inline-flex';
            console.log('Restored material library from cookie:', lastLibrary);
        } else {
            // File no longer exists — clear stale cookie
            setCookie('magfdm_last_library', '', -1);
        }
    } catch (e) {
        console.warn('Failed to restore material library:', e);
        setCookie('magfdm_last_library', '', -1);
    }
}

export async function openLibraryManager() {
    if (!AppState.libraryAceEditor) {
        const editor = ace.edit('libraryAceEditor');
        editor.setTheme('ace/theme/monokai');
        editor.session.setMode('ace/mode/yaml');
        editor.setOptions({
            enableBasicAutocompletion: true,
            enableLiveAutocompletion: true,
            enableSnippets: false,
            fontSize: '13px',
            showPrintMargin: false,
            tabSize: 2,
            useSoftTabs: true
        });
        ace.require('ace/ext/language_tools');
        editor.completers = [createLibraryCompleter()];
        AppState.libraryAceEditor = editor;
    }
    await refreshLibraryList();
    document.getElementById('libraryManagerModal').style.display = 'flex';
    // Ace editor needs an explicit resize after the modal becomes visible,
    // otherwise it renders as only a few lines tall (container had 0 height while hidden).
    requestAnimationFrame(() => {
        if (AppState.libraryAceEditor) AppState.libraryAceEditor.resize();
    });
}

export function closeLibraryManager() {
    document.getElementById('libraryManagerModal').style.display = 'none';
}

async function refreshLibraryList() {
    const listEl = document.getElementById('libraryFileList');
    const statusEl = document.getElementById('libraryListStatus');
    listEl.innerHTML = '';
    statusEl.textContent = 'Loading...';
    try {
        const response = await fetch(`/api/material-libraries?userId=${AppState.userId}`);
        if (!response.ok) throw new Error('Failed to load library list');
        const result = await response.json();

        statusEl.textContent = '';
        if (result.libraries.length === 0) {
            listEl.innerHTML = '<div style="color:#aaa; font-size:0.8125rem; padding:5px;">No files yet</div>';
            return;
        }

        result.libraries.forEach(lib => {
            const item = document.createElement('div');
            item.className = 'lib-file-item' + (AppState.currentLibraryFile === lib.filename ? ' active' : '');
            item.textContent = lib.filename;
            item.title = `${(lib.size / 1024).toFixed(1)} KB  ${new Date(lib.modified).toLocaleString()}`;
            item.onclick = () => selectLibraryFile(lib.filename);
            listEl.appendChild(item);
        });
    } catch (e) {
        statusEl.textContent = `Error: ${e.message}`;
    }
}

function libraryDirty() {
    return !!AppState.currentLibraryFile && AppState.libraryAceEditor?.getValue() !== AppState.librarySavedContent;
}

export async function selectLibraryFile(filename) {
    if (AppState.librarySaving || (libraryDirty() && !confirm('Discard unsaved material-library changes and reload?'))) return false;
    const generation = AppState.libraryLoadGeneration = (AppState.libraryLoadGeneration || 0) + 1;
    const priorText = AppState.libraryAceEditor?.getValue();
    try {
        const response = await fetch(`/api/material-libraries/${encodeURIComponent(filename)}?userId=${AppState.userId}`);
        if (!response.ok) throw new Error('Failed to load file');
        const content = await response.text();
        if (generation !== AppState.libraryLoadGeneration) return false;
        if (priorText !== AppState.libraryAceEditor?.getValue()) throw new Error('Loading cancelled: material editor changed while loading.');
        AppState.currentLibraryFile = filename;
        AppState.librarySavedContent = content;
        AppState.libraryRevision = response.headers?.get('X-File-Revision') || null;
        if (AppState.libraryAceEditor) {
            AppState.libraryAceEditor.setValue(content, -1);
        }
        document.getElementById('libEditFilename').textContent = filename;
        document.getElementById('libDeleteBtn').style.display = 'inline-block';
        document.getElementById('libSaveBtn').style.display = 'inline-block';
        document.getElementById('libUseBtn').style.display = 'inline-block';

        document.querySelectorAll('.lib-file-item').forEach(el => {
            el.classList.toggle('active', el.textContent === filename);
        });

        // B-H Curves tab sources from the active library, not the editor — no update needed here
    } catch (e) {
        document.getElementById('libraryListStatus').textContent = `Error: ${e.message}`;
    }
}

export function switchLibTab(tab) {
    const editPane  = document.getElementById('libPaneEdit');
    const bhPane    = document.getElementById('libPaneBH');
    const leftPanel = document.getElementById('libLeftPanel');
    const editBtn   = document.getElementById('libTabEdit');
    const bhBtn     = document.getElementById('libTabBH');

    if (tab === 'edit') {
        editPane.style.display  = 'flex';
        bhPane.style.display    = 'none';
        leftPanel.style.display = 'flex';
        editBtn.classList.add('lib-tab-active');
        bhBtn.classList.remove('lib-tab-active');
        if (AppState.libraryAceEditor) AppState.libraryAceEditor.resize();
    } else {
        editPane.style.display  = 'none';
        bhPane.style.display    = 'flex';
        leftPanel.style.display = 'none';
        editBtn.classList.remove('lib-tab-active');
        bhBtn.classList.add('lib-tab-active');
        // Defer so the pane is fully laid out before Plotly measures the container
        requestAnimationFrame(() => loadBHMaterialList());
    }
}

export function uploadLibrary() {
    document.getElementById('libraryUpload').click();
}

export async function newLibrary() {
    if (AppState.librarySaving || (libraryDirty() && !confirm('Discard unsaved material-library changes?'))) return;
    const name = prompt('New library filename (must end with .yaml):');
    if (!name) return;
    const filename = (name.endsWith('.yaml') || name.endsWith('.yml')) ? name : name + '.yaml';

    AppState.currentLibraryFile = filename;
    AppState.libraryRevision = null;
    AppState.librarySavedContent = null;
    AppState.libraryLoadGeneration = (AppState.libraryLoadGeneration || 0) + 1;
    if (AppState.libraryAceEditor) {
        AppState.libraryAceEditor.setValue(LIB_TEMPLATE, -1);
    }
    document.getElementById('libEditFilename').textContent = filename + '  (unsaved)';
    document.getElementById('libDeleteBtn').style.display = 'none';
    document.getElementById('libSaveBtn').style.display = 'inline-block';
    document.getElementById('libUseBtn').style.display = 'none';
}

export async function handleLibraryUpload(event) {
    const file = event.target.files[0];
    if (!file) return;
    event.target.value = '';

    const formData = new FormData();
    formData.append('library', file);
    formData.append('userId', AppState.userId);

    try {
        const response = await fetch('/api/material-libraries', {
            method: 'POST',
            body: formData
        });
        const result = await response.json();
        if (!result.success) throw new Error(result.error);
        await refreshLibraryList();
        await selectLibraryFile(result.filename);
        document.getElementById('libraryListStatus').textContent = 'Uploaded successfully';
    } catch (e) {
        document.getElementById('libraryListStatus').textContent = `Upload error: ${e.message}`;
    }
}

export async function saveLibrary() {
    if (!AppState.libraryAceEditor || AppState.librarySaving) return;

    let filename = AppState.currentLibraryFile;
    if (!filename) {
        filename = prompt('Save as (must end with .yaml):');
        if (!filename) return;
        if (!filename.endsWith('.yaml') && !filename.endsWith('.yml')) filename += '.yaml';
        AppState.currentLibraryFile = filename;
    }

    const content = AppState.libraryAceEditor.getValue();
    AppState.librarySaving = true;
    AppState.libraryLoadGeneration = (AppState.libraryLoadGeneration || 0) + 1;
    try {
        const response = await fetch(`/api/material-libraries/${encodeURIComponent(filename)}`, {
            method: 'PUT',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ content, userId: AppState.userId, expectedRevision: AppState.libraryRevision ?? null })
        });
        const result = await response.json();
        if (!result.success) throw new Error(result.error);
        document.getElementById('libEditFilename').textContent = filename;
        document.getElementById('libDeleteBtn').style.display = 'inline-block';
        document.getElementById('libUseBtn').style.display = 'inline-block';
        document.getElementById('libraryListStatus').textContent = 'Saved';
        AppState.libraryRevision = result.revision || null;
        AppState.librarySavedContent = content;
        await refreshLibraryList();
    } catch (e) {
        document.getElementById('libraryListStatus').textContent = `Save error: ${e.message}`;
    } finally { AppState.librarySaving = false; }
}

export async function deleteLibrary() {
    const filename = AppState.currentLibraryFile;
    if (!filename) return;
    if (!confirm(`Delete "${filename}"?`)) return;

    try {
        const response = await fetch(`/api/material-libraries/${encodeURIComponent(filename)}?userId=${AppState.userId}`, {
            method: 'DELETE', headers: {'If-Match': AppState.libraryRevision || (await workspaceFileMeta(`libraries/${filename}`)).revision}
        });
        const result = await response.json();
        if (!result.success) throw new Error(result.error);

        AppState.currentLibraryFile = null;
        if (AppState.libraryAceEditor) AppState.libraryAceEditor.setValue('', -1);
        document.getElementById('libEditFilename').textContent = 'No file selected';
        document.getElementById('libDeleteBtn').style.display = 'none';
        document.getElementById('libSaveBtn').style.display = 'none';
        document.getElementById('libUseBtn').style.display = 'none';

        if (AppState.selectedLibrary === filename) {
            clearActiveLibrary();
        }
        await refreshLibraryList();
    } catch (e) {
        document.getElementById('libraryListStatus').textContent = `Delete error: ${e.message}`;
    }
}

export function setActiveLibrary() {
    const filename = AppState.currentLibraryFile;
    if (!filename) return;
    AppState.selectedLibrary = filename;
    document.getElementById('activeLibraryName').textContent = filename;
    document.getElementById('activeLibraryBadge').style.display = 'inline-flex';
    // Persist to cookie so it auto-loads on next visit
    setCookie('magfdm_last_library', filename, 365);
    showStatus('configStatus', `Material library set: ${filename}`, 'success');
}

export function clearActiveLibrary() {
    AppState.selectedLibrary = null;
    document.getElementById('activeLibraryBadge').style.display = 'none';
    // Clear cookie
    setCookie('magfdm_last_library', '', -1);
}
