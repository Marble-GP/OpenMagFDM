// The notes of the loaded result: a button in the bar of the page opens them. No field data is retained here.
import { resultLabel } from '../core/names.js';
import { AppState } from '../core/state.js';
import { refreshResultsList } from '../shell/result-list.js';

export const ResultImprovements = (() => {
    let generation = 0, current = null, shown = null; // shown: the folder that the panel is about
    const drafts = new Map();
    const draftKey = (user, folder) => JSON.stringify([user, folder]);
    const el = id => document.getElementById(id);
    function dirty() { return !!current && el('resultMemoText').value !== current.saved; }
    function status(message, error = false) {
        el('resultMemoStatus').textContent = message;
        el('resultMemoStatus').dataset.state = error ? 'error' : 'info';
    }
    function changed() {
        if (!current || current.busy) return;
        el('resultMemoSave').disabled = !dirty();
        el('resultMemoBadge').textContent = dirty() ? 'Unsaved changes' : 'Saved';
        el('resultMemoBadge').dataset.state = dirty() ? 'dirty' : 'saved';
        el('resultMemoDiscard').hidden = true; status('');
        mark();
    }
    // The button says whether there is something to read.
    function mark() {
        const button = el('resultNotes');
        button.dataset.state = !current ? '' : dirty() ? 'dirty' : current.saved ? 'written' : '';
        button.title = !current ? '' : dirty() ? 'The notes have unsaved changes' : current.saved ? current.saved.slice(0, 300) : 'No notes yet';
    }
    function toggle(open = el('resultMemoEditor').hidden) {
        el('resultMemoEditor').hidden = !open;
        el('resultNotes').setAttribute('aria-expanded', String(open));
        if (open) el('resultMemoText').focus();
    }
    function keepEditing() { el('resultMemoDiscard').hidden = true; el('resultMemoText').focus(); }
    function requestReload(discard = false) {
        if (current?.busy) return;
        if (!discard && dirty()) { el('resultMemoDiscard').hidden = false; return; }
        return description(shown, {discard});
    }
    async function description(folder, {discard = false} = {}) {
        const user = AppState.userId, key = draftKey(user, folder);
        // Result data may be reloaded while notes are being edited or saved.
        // Only the explicit description reload may discard this editor's draft.
        if (!discard && current?.user === user && current.folder === folder && (dirty() || current.busy)) return;
        if (current && (dirty() || current.busy)) {
            current.value = el('resultMemoText').value;
            drafts.set(draftKey(current.user, current.folder), current);
        }
        if (discard) drafts.delete(key);
        const token = ++generation;
        current = null; shown = folder;
        el('resultNotes').hidden = false;
        el('resultMemoTitle').textContent = resultLabel(`outputs/${user}/${folder}`);
        el('resultMemoTitle').title = folder;
        el('resultOriginalInput').href = '/api/get-original-input?result=' + encodeURIComponent('outputs/'+user+'/'+folder);
        el('resultOriginalInput').textContent = 'Original input image (initial state)';
        el('resultMemoText').value = '';
        el('resultMemoText').disabled = true;
        el('resultMemoSave').disabled = true; el('resultMemoSave').textContent = 'Save notes';
        el('resultMemoReload').disabled = true;
        el('resultMemoDiscard').hidden = true;
        el('resultMemoBadge').textContent = 'Loading'; el('resultMemoBadge').dataset.state = '';
        mark(); status('Loading the notes…');
        try {
            const response = await fetch('/api/user-outputs/' + encodeURIComponent(folder) + '/description?userId=' + encodeURIComponent(user));
            const data = await response.json();
            if (!response.ok || !data.success) throw Error(data.error || 'The notes could not be read');
            if (token !== generation || user !== AppState.userId) return;
            const draft = drafts.get(key);
            current = draft || {folder, user, revision: data.revision, saved:data.description || '', busy:false};
            el('resultMemoText').value = draft ? draft.value : current.saved;
            el('resultMemoText').disabled = current.busy;
            changed();
            if (current.busy) {
                el('resultMemoBadge').textContent = 'Saving';
                el('resultMemoSave').textContent = 'Saving…';
                status('Saving changes…');
            } else if (draft) {
                status(data.revision === draft.revision ? 'Your unsaved notes are back.'
                    : 'Your unsaved notes are back, but the saved ones have changed since. Reload the notes before you replace them.', data.revision !== draft.revision);
            }
            const image=await fetch(el('resultOriginalInput').href,{method:'HEAD'});
            if(token===generation&&!image.ok){
                el('resultOriginalInput').removeAttribute('href');
                el('resultOriginalInput').textContent=image.status===404?'The input image was not saved with this result.':'The input image could not be read.';
            }
        } catch (error) {
            if (token === generation) { status(error.message,true); if (!current) el('resultMemoBadge').textContent = 'Unavailable'; }
        } finally { if (token === generation) el('resultMemoReload').disabled = !!current?.busy; }
    }
    async function save() {
        if (!current || current.busy || !dirty() || current.user !== AppState.userId) return;
        const target = current, token = generation, value = el('resultMemoText').value;
        target.busy = true;
        el('resultMemoSave').disabled = true; el('resultMemoText').disabled = true; el('resultMemoReload').disabled = true;
        el('resultMemoSave').textContent = 'Saving…'; el('resultMemoBadge').textContent = 'Saving';
        el('resultMemoDiscard').hidden = true; status('Saving changes…');
        try {
            const response = await fetch('/api/user-outputs/' + encodeURIComponent(target.folder) + '/description', {
                method: 'PUT', headers: {'Content-Type':'application/json'},
                body: JSON.stringify({userId:target.user, description:value, expectedRevision:target.revision})
            });
            const data = await response.json();
            if (!response.ok || !data.success) throw Error(data.error || 'The notes were not saved. Reload them before you try again.');
            target.revision = data.revision; target.saved = value;
            const key = draftKey(target.user, target.folder);
            if (drafts.get(key) === target) drafts.delete(key);
            if (current !== target || target.user !== AppState.userId) return;
            status('Notes saved.');
            void refreshResultsList().catch(()=>{ if (token === generation) status('Notes saved. The list of results could not be refreshed.',true); });
        } catch (error) { if (current === target && target.user === AppState.userId) status(error.message.replace(/[.\s]*$/, '.') + ' Your input has been kept.',true); }
        finally {
            target.busy = false;
            if (current === target && target.user === AppState.userId) {
                el('resultMemoText').disabled = false; el('resultMemoReload').disabled = false;
                el('resultMemoSave').textContent = 'Save notes'; el('resultMemoSave').disabled = !dirty();
                el('resultMemoBadge').textContent = dirty() ? 'Unsaved changes' : 'Saved';
                el('resultMemoBadge').dataset.state = dirty() ? 'dirty' : 'saved';
                mark();
            }
        }
    }
    function syncDescription(folder, value, revision) {
        if (!current || current.user !== AppState.userId || current.folder !== folder) return;
        // Never replace a draft from Results when the same notes were edited in Files.
        if (dirty() || current.busy) { status('The notes were changed in Files. Reload to use the saved ones; your draft is still here.',true); return; }
        current.saved = value; current.revision = revision; el('resultMemoText').value = value; changed();
    }
    function rename(oldName, newName) {
        const oldKey = draftKey(AppState.userId, oldName), draft = drafts.get(oldKey);
        if (draft) { drafts.delete(oldKey); draft.folder = newName; drafts.set(draftKey(AppState.userId, newName), draft); }
        if (!current || current.user !== AppState.userId || current.folder !== oldName) return;
        current.folder = shown = newName;
        el('resultMemoTitle').textContent = el('resultMemoTitle').title = newName;
        const link = el('resultOriginalInput');
        if (link.hasAttribute('href')) link.href = `/api/get-original-input?result=${encodeURIComponent('outputs/'+AppState.userId+'/'+newName)}`;
    }
    return {description, save, rename, changed, requestReload, keepEditing, syncDescription, toggle};
})();
