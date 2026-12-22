// Result folders in the file list.
import { AppState } from '../core/state.js';
import { workspaceFileMeta } from '../core/workspace-files.js';
import { refreshUserFiles } from './file-manager.js';
import { clearFilePreview, showOutputPreview } from './preview.js';
import { ResultImprovements } from '../results/result-notes.js';
import { switchTab } from '../router.js';
import { refreshResultsList } from '../shell/result-list.js';

/**
 * Refresh the list of output folders
 */
async function refreshOutputsList() {
    const outputsList = document.getElementById('outputsList');
    if (!outputsList) return refreshUserFiles();

    try {
        outputsList.innerHTML = '<p style="color: #666;">Loading...</p>';

        const response = await fetch(`/api/user-outputs?userId=${AppState.userId}`);

        if (!response.ok) {
            throw new Error('Failed to load outputs');
        }

        const result = await response.json();

        if (!result.success) {
            throw new Error(result.error || 'Failed to load outputs');
        }

        if (result.outputs.length === 0) {
            outputsList.innerHTML = '<p style="color: #666;">No analysis results found.</p>';
            clearFilePreview({ hide: true });
            return;
        }

        // Render incrementally: keep the full list in state and append rows in
        // batches as the panel scrolls, so a user with hundreds of result
        // folders doesn't build (and lay out) every row at once.
        AppState.fileManager = { outputs: result.outputs, rendered: 0 };
        outputsList.innerHTML = '';
        fileManagerRenderMore();
        const panel = outputsList.closest('.file-list-panel');
        if (panel) {
            panel.onscroll = () => {
                if (panel.scrollTop + panel.clientHeight >= panel.scrollHeight - 150) fileManagerRenderMore();
            };
        }

        // Reset selection count
        updateSelectedCount();

    } catch (error) {
        console.error('Error loading outputs:', error);
        outputsList.innerHTML = `<p style="color: #dc3545;">Error: ${error.message}</p>`;
    }
}

// One output-folder row's HTML (extracted so the incremental renderer and any
// future re-render share the same markup).
const FILE_MANAGER_BATCH = 60;

function fileManagerOutputHtml(output) {
    const date = new Date(output.created).toLocaleString('en-US');
    const escapedName = output.name.replace(/'/g, "\\'");
    return `
        <div class="output-item" data-folder="${escapedName}" onclick="selectOutput('${escapedName}', event)">
            <input type="checkbox" class="output-checkbox"
                   data-folder="${escapedName}"
                   onclick="event.stopPropagation(); updateSelectedCount()">
            <div class="output-info">
                <div class="output-name">${output.name}</div>
                <div class="output-details">
                    Created: ${date} | Size: ${output.sizeFormatted} | Steps: ${output.steps}
                </div>
            </div>
            <div class="output-actions">
                <button class="btn-secondary btn-small" onclick="event.stopPropagation(); renameOutput('${escapedName}')">Rename</button>
                <button class="btn-secondary btn-small" onclick="event.stopPropagation(); editDescription('${escapedName}')">Memo</button>
                <button class="btn-delete btn-small" onclick="event.stopPropagation(); deleteOutput('${escapedName}')">Delete</button>
            </div>
        </div>
    `;
}

// Append the next batch of output rows (or all remaining) to #outputsList.
function fileManagerRenderMore() {
    const fm = AppState.fileManager;
    if (!fm) return;
    const list = document.getElementById('outputsList');
    if (!list) return;
    const end = Math.min(fm.rendered + FILE_MANAGER_BATCH, fm.outputs.length);
    if (end <= fm.rendered) return;
    let html = '';
    for (let i = fm.rendered; i < end; i++) html += fileManagerOutputHtml(fm.outputs[i]);
    list.insertAdjacentHTML('beforeend', html);
    fm.rendered = end;
}

/**
 * Delete an output folder
 * @param {string} folderName - Name of the folder to delete
 */
export async function deleteOutput(folderName) {
    // Confirmation dialog
    const confirmMsg = `Delete output folder: ${folderName}?\n\nThis action cannot be undone.`;
    if (!confirm(confirmMsg)) {
        return;
    }

    try {
        const response = await fetch(`/api/user-outputs/${folderName}?userId=${AppState.userId}`, {
            method: 'DELETE', headers: {'If-Match': (await workspaceFileMeta(`results/${folderName}`)).revision}
        });

        const result = await response.json();

        if (!response.ok || !result.success) {
            throw new Error(result.error || 'Failed to delete output folder');
        }

        // Show success message
        alert('Output folder deleted successfully');

        // Refresh the list
        refreshOutputsList();
        clearFilePreview({ hide: true });

    } catch (error) {
        console.error('Error deleting output:', error);
        alert(`Error: ${error.message}`);
    }
}

/**
 * Select an output and show preview
 * @param {string} folderName - Folder name
 * @param {Event} event - Click event
 */
export async function selectOutput(folderName, event) {
    console.log('selectOutput called:', folderName);

    // Skip if clicking checkbox or button
    if (event && event.target) {
        const tagName = event.target.tagName.toLowerCase();
        if (event.target.type === 'checkbox' || tagName === 'button') {
            return;
        }
    }

    // Highlight selected item
    document.querySelectorAll('.output-item').forEach(el => el.classList.remove('active'));

    // Find the clicked item and highlight it
    const clickedItem = event && event.currentTarget ? event.currentTarget :
                        document.querySelector(`.output-item[data-folder="${folderName}"]`);
    if (clickedItem) {
        clickedItem.classList.add('active');
    }

    // Show preview panel
    await showOutputPreview(folderName);
}

/**
 * Update selected count display
 */
export function updateSelectedCount() {
    const checkboxes = document.querySelectorAll('.output-checkbox:checked');
    const count = checkboxes.length;
    const countSpan = document.getElementById('selectedCount');
    const deleteBtn = document.getElementById('bulkDeleteBtn');

    if (countSpan) {
        countSpan.textContent = count;
    }

    if (deleteBtn) {
        deleteBtn.disabled = count === 0;
    }
}

/**
 * Rename an output folder
 * @param {string} folderName - Current folder name
 */
export async function renameOutput(folderName) {
    const newName = prompt('Enter new folder name:', folderName);
    if (!newName || newName === folderName) return;

    try {
        const response = await fetch(`/api/user-outputs/${encodeURIComponent(folderName)}/rename`, {
            method: 'PUT',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ userId: AppState.userId, newName, revision: (await workspaceFileMeta(`results/${folderName}`)).revision })
        });

        const result = await response.json();

        if (!response.ok || !result.success) {
            throw new Error(result.error || 'Failed to rename');
        }

        alert('Folder renamed successfully');
        refreshOutputsList();
        refreshResultsList();  // Update Run & Preview tab list
        clearFilePreview({ hide: true });

    } catch (error) {
        console.error('Error renaming:', error);
        alert(`Error: ${error.message}`);
    }
}

/**
 * Edit description for an output folder
 * @param {string} folderName - Folder name
 */
export async function editDescription(folderName) {
    if (!await switchTab('dashboard')) return;
    await ResultImprovements.description(folderName);
    document.getElementById('resultMemoEditor').scrollIntoView({block: 'nearest'});
}
