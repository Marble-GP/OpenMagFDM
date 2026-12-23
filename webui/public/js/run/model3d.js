// The run page of a 3D configuration (dimension: 3): its model files, the solver's check of it, and what this
// server's 3D solver can do.
import { AppState } from '../core/state.js';
import { showStatus } from '../core/ui.js';
import { uploadModel } from '../core/workspace-files.js';
import { contentsView, node, post, request, table, url } from '../fem3d/api.js';
import { refreshImageList } from './image-list.js';
import { actionButton } from '../shell/job-cards.js';
import { isActive } from '../shell/job-format.js';
import { JobsPanel } from '../shell/jobs-panel.js';
import { openView3d } from '../shell/open-view3d.js';
import { Workbench } from '../shell/workbench.js';

const el = id => document.getElementById(id);
const report = message => showStatus('model3dStatus', message, 'error');
let shown = null, solver = null, generation = 0;

async function describe(id) {
    const data = await request(url('/api/workspace/file', { id }));
    return data.file;
}

function row({ key, id }, file) {
    const item = node('li', 'job-row'), body = node('div', 'job-row-body'), actions = node('div', 'job-row-actions');
    body.append(node('strong', '', id), node('small', '', key));
    if (!file) body.append(node('small', 'job-row-reason', /^(models|images)\//.test(id) ? 'Not in this workspace: upload it, or correct the name in the configuration.' : 'Expected a workspace file, such as models/motor.step.'));
    else if (id.startsWith('models/') && key !== 'section.cad.part_data') {
        if (!/\.stl$/i.test(id)) actions.append(actionButton('Parts', () => showContents(id), report));
        actions.append(actionButton('Show in 3D', () => openView3d(id), report));
    }
    item.append(body, actions);
    return item;
}

async function showContents(id) {
    const box = el('model3dContents');
    box.replaceChildren(node('p', 'busy-text', `Reading ${id}…`));
    try {
        const { contents } = await request(url(`/api/models/${encodeURIComponent(id.split('/').pop())}/contents`));
        box.replaceChildren(node('h4', '', `Contents of ${id}`), contentsView(contents));
    } catch (error) { box.replaceChildren(); throw error; }
}

// The newest finished analysis of the configuration, to look at.
export function followResults() {
    let shownJob = null;
    JobsPanel.subscribe(({ jobs }) => {
        const job = jobs.filter(j => j.dimension === 3 && j.completed && !isActive(j) && j.configName === AppState.loadedConfigFile)
            .reduce((newest, j) => !newest || j.finished > newest.finished ? j : newest, null);
        if ((job?.jobId ?? null) === shownJob) return;
        shownJob = job?.jobId ?? null;
        const line = el('model3dResult');
        line.replaceChildren();
        if (job) line.append(`${job.meshOnly ? 'Mesh' : 'Results'} of ${job.configName}, ${new Date(job.finished).toLocaleTimeString('en-US')}: `, actionButton('Show in 3D', () => openView3d(job.resultId), report));
    });
}

// The files the configuration in the editor names, with their state in the workspace.
export async function refreshModel3d(force = false) {
    const summary = Workbench.summary(), files = summary?.modelFiles;
    if (summary?.engine !== 'fem3d') return;
    const fingerprint = JSON.stringify([AppState.userId, files]);
    if (!force && fingerprint === shown) return;
    shown = fingerprint;
    const mine = ++generation;
    const found = await Promise.all(files.map(({ id }) => describe(id).catch(() => null)));
    if (mine !== generation) return;
    el('model3dFiles').replaceChildren(...files.map((file, k) => row(file, found[k])));
    el('model3dEmpty').hidden = files.length > 0;
    el('model3dContents').replaceChildren();
    if (!solver) try { solver = await request(url('/api/fem3d')); } catch { return; }
    const missing = [!solver.gmsh && 'Gmsh (for CAD models and mesh_3d.cad)', !solver.imageSections && 'image sections', !solver.cadSections && 'CAD sections'].filter(Boolean);
    el('model3dSolver').textContent = !solver.available ? `This server has no 3D solver${solver.error ? `: ${solver.error}` : ' (MagFEM3D): put it next to MagFDMsolver or set SOLVER3D_PATH.'}`
        : `3D solver ${solver.version}${missing.length ? `; not available: ${missing.join(', ')}` : ''}.`;
    if (!solver.available) solver = null;
}

// The image of section.image.file; the server keeps an image that is there.
async function uploadSectionImage(file) {
    const body = new FormData();
    body.append('userId', AppState.userId);
    body.append('image', file, file.name);
    const { filename } = await request('/api/upload-image', { method: 'POST', body });
    await refreshImageList();
    return `images/${filename}`;
}

export async function uploadModel3d(input) {
    const file = input.files?.[0];
    input.value = '';
    if (!file) return;
    try {
        const id = await (/\.(png|jpe?g|bmp)$/i.test(file.name) ? uploadSectionImage(file) : uploadModel(file));
        if (!id) return;
        await refreshModel3d(true);
        const named = Workbench.summary()?.modelFiles?.some(f => f.id === id);
        showStatus('model3dStatus', `Uploaded ${file.name}.${named ? '' : ` Name it in the configuration as ${id}.`}`, 'success');
    } catch (error) { report(`Upload failed: ${error.message}`); }
}

function list(title, lines, tone) {
    const box = node('div', 'fem3d-notes');
    box.dataset.tone = tone;
    const items = node('ul');
    items.append(...lines.map(line => node('li', '', line)));
    box.append(node('strong', '', title), items);
    return box;
}
export function checkView(check) {
    const root = node('div', 'fem3d-check'), problems = check.error ? [check.error] : check.problems || [];
    root.append(problems.length ? list('The solver refuses this configuration:', problems, 'bad')
        : list('The configuration and its files are readable.', [`${check.steps} step${check.steps === 1 ? '' : 's'}, ${check.nonlinear ? 'nonlinear' : 'linear'} materials`, 'Next: “Mesh only” shows the mesh and the memory the run needs.'], 'ok'));
    if (check.warnings?.length) root.append(list('Warnings', check.warnings, 'warn'));
    if (check.materials) root.append(table([
        ['Material', m => m.name], ['Kind', m => m.kind], ['Parts', m => m.parts ?? 'after meshing'], ['Permeability', m => m.nonlinear ? 'B-H curve' : `mu_r ${m.mu_r}`],
    ], check.materials));
    return root;
}

export async function checkModel3d() {
    const button = el('checkModel3dBtn'), box = el('model3dCheck');
    button.disabled = true;
    try {
        const input = await Workbench.prepareRun({ action: 'check' });
        if (!input) return;
        box.replaceChildren(node('p', 'busy-text', 'Checking…'));
        const { check } = await post('/api/fem3d/check', { configFile: input.configFile, materialLibraryFile: input.materialLibraryFile });
        box.replaceChildren(node('h4', '', `Check of ${input.configFile}`), checkView(check));
    } catch (error) { box.replaceChildren(list('The check failed:', [error.message], 'bad')); }
    finally { button.disabled = false; }
}
