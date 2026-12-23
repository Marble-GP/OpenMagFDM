// Header context, editor problems, execution review and the checks before a run.
import { saveConfig } from '../config/documents.js';
import { AppState } from '../core/state.js';
import { showStatus } from '../core/ui.js';
import { switchTab } from '../router.js';

export const Workbench = (() => {
    let mounted = false, refreshTimer, summary = null;
    const listeners = new Set();
    const el = id => document.getElementById(id);
    const text = (id, value) => { if (el(id) && el(id).textContent !== value) el(id).textContent = value; };
    function dirty() { return WorkspaceCore.dirty(AppState.aceEditor?.getValue() ?? '', AppState.configData); }
    function inspect(content) { return WorkspaceCore.inspect(content, AppState.yamlSchema || {keywords: {}}, jsyaml); }
    function refresh() {
        if (!mounted) return;
        text('workspaceConfig', AppState.loadedConfigFile || 'No configuration');
        text('workspaceSaved', AppState.configSaving ? 'Saving…' : AppState.configLoadPending ? 'Loading…' : dirty() ? '● Unsaved changes' : 'Saved');
        el('workspaceSaved').classList.toggle('dirty', dirty());
        text('workspaceImage', AppState.uploadedImageFilename || 'No image selected');
        text('workspaceResult', AppState.resultsData.currentResult ? `Result: ${AppState.resultsData.currentResult.split(/[\\/]/).pop()}` : 'No result loaded');
        const report = inspect(AppState.aceEditor?.getValue() || '');
        const problems = el('workspaceProblems');
        problems.replaceChildren();
        text('problemCount', `(${report.diagnostics.length})`);
        if (!report.diagnostics.length) { const p = document.createElement('p'); p.textContent = 'No editor issues detected.'; problems.append(p); }
        report.diagnostics.forEach(d => {
            const button = document.createElement('button');
            button.className = `problem-item ${d.type}`;
            button.textContent = `${d.type === 'error' ? 'Error' : 'Warning'} · Line ${d.row + 1}\n${d.text}`;
            button.onclick = async () => { if (!await switchTab('config')) return; AppState.aceEditor.gotoLine(d.row + 1, d.column, true); AppState.aceEditor.focus(); };
            problems.append(button);
        });
        const s = report.summary || {}, three = s.engine === 'fem3d';
        summary = report.summary;
        document.body.dataset.dimension = three ? '3' : '2'; // shows the 2D or the 3D parts of the pages
        if (three) text('workspaceImage', s.modelFiles.map(f => f.id).join(', ') || 'No 3D model named');
        const values = [
            ['Configuration', AppState.loadedConfigFile || 'None'],
            three ? ['3D model', s.modelFiles.map(f => f.id).join(', ') || 'Not named'] : ['Input image', AppState.uploadedImageFilename || 'Not selected'],
            ['Material library', AppState.selectedLibrary || 'None'], ['Engine', s.engine || '—'], ['Coordinates', s.coordinates || 'Invalid YAML'],
            ['Nonlinear / method', `${s.nonlinear || '—'} / ${s.solver || '—'}`], ['Outer tolerance', s.tolerance || '—'],
            ['Transient / steps', `${s.transient || '—'} / ${s.steps || '—'}`], ['Threads / chunks', `${s.threads || '—'} / ${s.chunks || '—'}`],
        ];
        if (s.femMesh) values.push(['FEM run', s.femMesh.meshOnly ? 'Mesh only (no solve)' : `Solve${s.femMesh.refinement === 'forces' ? ' + refinement for the forces (automatic)' : s.femMesh.refinement ? ' + adaptive refinement' : ''}`],
            ['FEM spacing min / max [m]', `${s.femMesh.minSpacing} / ${s.femMesh.maxSpacing}`],
            ...(s.femMesh.materialSizes ? [['FEM material sizes [m]', s.femMesh.materialSizes]] : []),
            ['FEM growth ratio', s.femMesh.growth], ['FEM min angle [deg]', s.femMesh.minAngle]);
        const review = el('workspaceReview'); review.replaceChildren();
        for (const [label, value] of values) {
            const group = document.createElement('div'), dt = document.createElement('dt'), dd = document.createElement('dd');
            dt.textContent = label; dd.textContent = value; group.append(dt, dd); review.append(group);
        }
        text('workspaceReviewNote', (dirty() ? 'DRAFT — changes are not saved. Run will ask which version to use. ' : 'Saved editor settings. ') +
            'Values shown before formula evaluation; this is not a complete physical validation.');
        for (const listener of listeners) listener();
    }
    function schedule() { clearTimeout(refreshTimer); refreshTimer = setTimeout(refresh, 160); }
    const VERSION_TEXTS = {
        run: ['Which configuration should run?', 'before running', 'Run saved file', 'Save & run'],
        mesh: ['Which configuration should be meshed?', 'before meshing', 'Mesh saved file', 'Save & mesh'],
        check: ['Which configuration should be checked?', 'before the check', 'Check saved file', 'Save & check'],
    };
    function chooseRunVersion(action) {
        const [heading, when, saved, save] = VERSION_TEXTS[action];
        return new Promise(resolve => {
            const dialog = document.createElement('dialog'); dialog.className = 'workspace-dialog';
            const title = document.createElement('h2'); title.id = 'runVersionTitle'; title.textContent = heading;
            dialog.setAttribute('aria-labelledby', title.id);
            const p = document.createElement('p'); p.textContent = `The editor has unsaved changes. Save them ${when}, or explicitly use the previously saved file.`;
            const buttons = document.createElement('div'); buttons.className = 'button-group';
            for (const [value, label, style] of [['cancel','Cancel','btn-secondary'], ['saved',saved,'btn-secondary'], ['save',save,'btn-primary']]) {
                const button = document.createElement('button'); button.textContent = label; button.className = style;
                button.onclick = () => dialog.close(value); buttons.append(button);
            }
            dialog.append(title, p, buttons); document.body.append(dialog);
            dialog.addEventListener('close', () => { const value = dialog.returnValue || 'cancel'; dialog.remove(); resolve(value); }, {once:true});
            dialog.showModal(); buttons.firstChild.focus();
        });
    }
    // The inputs of a job, or null: action is run, mesh (3D, mesh only) or check (3D, no job)
    async function prepareRun({ action = 'run' } = {}) {
        if (AppState.configSaving || AppState.configLoadPending) { showStatus('solverStatus', 'Wait for the configuration operation to finish.', 'warning'); return null; }
        if (!AppState.loadedConfigFile) { showStatus('solverStatus', 'Load a configuration first.', 'warning'); return null; }
        const is3d = text => inspect(text || '').summary?.engine === 'fem3d';
        const file = AppState.loadedConfigFile;
        const current = AppState.aceEditor.getValue();
        let content = AppState.configData;
        // before a question about versions: neither of them can run
        if (action === 'run' && !AppState.uploadedImageFilename && !is3d(current) && !is3d(content)) { showStatus('solverStatus', 'Select an input image first.', 'warning'); return null; }
        if (dirty()) {
            const choice = await chooseRunVersion(action);
            if (choice === 'cancel') return null;
            if (file !== AppState.loadedConfigFile || current !== AppState.aceEditor.getValue()) return null;
            if (choice === 'save') {
                if (!await saveConfig() || dirty()) return null;
                content = AppState.configData;
            }
        }
        const report = inspect(content || '');
        const three = is3d(content);
        if (action !== 'run' && !three) { showStatus('solverStatus', 'This is for 3D configurations (dimension: 3).', 'warning'); return null; }
        if (!three && !AppState.uploadedImageFilename) { showStatus('solverStatus', 'Select an input image first.', 'warning'); return null; }
        if (action !== 'check' && !report.valid && !confirm('The editor reports configuration errors. Review them in Configuration.\n\nRun this saved file anyway?')) return null;
        return {configFile: file, ...(three ? {} : {imageFile: AppState.uploadedImageFilename}), ...(action === 'mesh' ? {meshOnly: true} : {}), userId: AppState.userId, materialLibraryFile: AppState.selectedLibrary || null};
    }
    function mount() {
        if (mounted) return; mounted = true;
        AppState.aceEditor.session.on('change', schedule);
        window.addEventListener('beforeunload', e => { if (dirty() || el('solverBtn')?.disabled) { e.preventDefault(); e.returnValue = ''; } });
        document.addEventListener('keydown', e => {
            const modalOpen = document.querySelector('dialog[open]') || Array.from(document.querySelectorAll('.modal')).some(m => getComputedStyle(m).display !== 'none');
            if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 's' && AppState.currentTab === 'config' && !modalOpen) {
                e.preventDefault(); saveConfig();
            }
        });
        const observer = new MutationObserver(schedule);
        for (const id of ['uploadedImage','activeLibraryBadge','resultSelectDisplay']) if (el(id)) observer.observe(el(id), {attributes:true, childList:true, subtree:true, characterData:true});
        refresh();
    }
    // the summary of the configuration in the editor, and a listener for every change of it
    return {mount, refresh, schedule, dirty, prepareRun, summary: () => summary, onChange: listener => listeners.add(listener)};
})();
