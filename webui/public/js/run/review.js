// The card "Run": what will run, in words and evaluated numbers, and how the last run ended.
import { formulaValue } from '../core/formula.js';
import { when } from '../core/names.js';
import { AppState } from '../core/state.js';
import { showStatus } from '../core/ui.js';
import { switchTab } from '../router.js';
import { actionButton } from '../shell/job-cards.js';
import { duration, isActive, jobName, jobState } from '../shell/job-format.js';
import { JobsPanel } from '../shell/jobs-panel.js';
import { openView3d } from '../shell/open-view3d.js';
import { Workbench } from '../shell/workbench.js';

const el = id => document.getElementById(id);
const short = value => String(Number(value.toPrecision(4)));
// The solver also takes the words of YAML 1.1, which are texts for the parser of this page.
const isOn = value => value === true || /^(?:true|yes|on|y)$/i.test(value);

// ---- the image ----
const MANY = 64;            // beyond this the image is noisy, and its colours are not the materials
let image = null;           // {name, width, height, colours: Set of 0xRRGGBB, or null when it cannot be read}
export function readImage() {
    const picture = el('uploadedImage');
    image = null;
    if (AppState.uploadedImageFilename && picture.naturalWidth) {
        image = { name: AppState.uploadedImageFilename, width: picture.naturalWidth, height: picture.naturalHeight, colours: null };
        try {
            const canvas = document.createElement('canvas');
            canvas.width = image.width; canvas.height = image.height;
            const context = canvas.getContext('2d', { willReadFrequently: true });
            context.drawImage(picture, 0, 0);
            const { data } = context.getImageData(0, 0, image.width, image.height), colours = new Set();
            for (let i = 0; i < data.length && colours.size < 100000; i += 4) colours.add(data[i] << 16 | data[i + 1] << 8 | data[i + 2]);
            image.colours = colours;
        } catch { /* too large for a canvas: the size is still known */ }
    }
    drawReview();
}
const packed = rgb => Array.isArray(rgb) && rgb.length >= 3 ? (rgb[0] & 255) << 16 | (rgb[1] & 255) << 8 | rgb[2] & 255 : null;
function materialsText(materials) {
    const named = Object.values(materials).map(material => packed(material?.rgb)).filter(colour => colour !== null);
    const count = `${named.length} material${named.length === 1 ? '' : 's'}`;
    if (!image?.colours) return { text: count };
    const { colours } = image;
    if (colours.size > MANY) {
        const found = new Set(named.filter(colour => colours.has(colour))).size;
        return { text: `${found} of ${count} found in the image`, tone: found < named.length ? 'warn' : '' };
    }
    const without = [...colours].filter(colour => !named.includes(colour));
    if (!without.length) return { text: colours.size === 1 ? 'The only colour of the image has one' : `All ${colours.size} colours of the image have one` };
    const list = without.slice(0, 3).map(colour => `#${colour.toString(16).padStart(6, '0')}`).join(', ');
    return { text: `${without.length} of ${colours.size} colours of the image have none: ${list}${without.length > 3 ? ', …' : ''}`, tone: 'warn' };
}

// ---- the values ----
// Without nonlinear_solver.enabled the solver iterates as soon as a material needs it; what a preset holds is not known here.
const mayBeNonlinear = ({ materials, variables }) => Object.values(materials || {}).some(material => material && (material['B-H'] !== undefined || material.preset !== undefined
    || Array.isArray(material.mu_r) || (typeof material.mu_r === 'string' && formulaValue(material.mu_r, variables) === null)));
// Rows [label, text, tone] for a configuration. Pure function: shared with the tests.
export function reviewOf(doc, summary) {
    if (!summary || summary.kind === 'materials') return [];
    const number = (value, fallback = null) => value === undefined || value === null ? fallback : formulaValue(value, doc.variables);
    const text = (value, unit = '') => { const known = number(value); return known === null ? String(value) : `${short(known)}${unit}`; };
    const millimetres = value => { const known = number(value); return known === null ? `${value} m` : `${short(known * 1000)} mm`; };
    const three = summary.engine === 'fem3d', rows = [];
    if (three) rows.push(['Method', '3D finite elements'], ['Model', summary.coordinates.replace(/^3D \((.*)\)$/, '$1')], ['Materials', String(summary.materialCount)]);
    else {
        const fem = summary.engine === 'fem', mesh = summary.femMesh;
        rows.push(['Method', fem ? `Finite elements${mesh.meshOnly ? ', mesh only' : ''}` : 'Finite differences']);
        if (summary.coordinates.startsWith('polar')) {
            const domain = doc.polar_domain || {}, range = number(domain.theta_range);
            const radii = domain.r_start === undefined || domain.r_end === undefined ? '' : `, r ${millimetres(domain.r_start).replace(/ mm$/, '')} to ${millimetres(domain.r_end)}`;
            rows.push(['Coordinates', `Polar${radii}${range === null ? '' : `, ${short(range * 180 / Math.PI)}°`}`]);
        } else {
            const { dx, dy = dx } = doc.mesh || {};
            rows.push(['Coordinates', `Cartesian${dx === undefined ? '' : String(dx) === String(dy) ? `, ${millimetres(dx)} per pixel` : `, ${millimetres(dx)} × ${millimetres(dy)} per pixel`}`]);
        }
        const { text: materials, tone } = materialsText(doc.materials || {});
        rows.push(['Materials', materials, tone]);
        if (fem) {
            const given = doc.solver?.fem?.mesh || {};
            const sizes = [given.min_spacing === undefined ? '' : `from ${millimetres(given.min_spacing)}`, given.max_spacing === undefined ? '' : `up to ${millimetres(given.max_spacing)}`].filter(Boolean).join(' ');
            rows.push(['Mesh', [sizes || 'sizes from the pixels', mesh.materialSizes ? 'own sizes for some materials' : '', mesh.refinement === 'forces' ? 'refined for the forces' : mesh.refinement ? 'refined' : ''].filter(Boolean).join(', ')]);
        }
    }
    if (AppState.selectedLibrary) rows.push(['Library', AppState.selectedLibrary]);
    const nonlinear = doc.nonlinear_solver || {};
    if (three) rows.push(['Nonlinear', 'By the materials']);
    else rows.push(['Nonlinear', isOn(nonlinear.enabled) || ((nonlinear.enabled ?? null) === null && mayBeNonlinear(doc)) ? [isOn(nonlinear.enabled) ? 'On' : 'By the materials', nonlinear.solver_type, nonlinear.tolerance === undefined ? '' : `tolerance ${text(nonlinear.tolerance)}`].filter(Boolean).join(', ') : 'Off']);
    const transient = doc.transient || {};
    rows.push(['Steps', isOn(transient.enabled) ? transient.total_steps === undefined ? 'As the solver sets them' : text(transient.total_steps) : '1, nothing moves']);
    const threads = number(doc.omp?.threads, 0), chunks = number(transient.parallel_chunks, 1);
    rows.push(['Threads', `${threads > 0 ? threads : 'Automatic'}${!three && isOn(transient.enabled) && chunks > 1 ? `, ${chunks} steps at a time` : ''}`]);
    return rows;
}

function imageFacts(doc, summary) {
    if (!image) return '';
    const size = `${image.width} × ${image.height} px`;
    if (summary?.kind !== 'config' || !summary.coordinates?.startsWith('cartesian')) return size;
    const dx = formulaValue(doc.mesh?.dx, doc.variables), dy = formulaValue(doc.mesh?.dy ?? doc.mesh?.dx, doc.variables);
    return dx && dy ? `${size}, ${short(image.width * dx * 1000)} × ${short(image.height * dy * 1000)} mm` : size;
}

export function drawReview() {
    if (AppState.currentTab !== 'run') return;
    let doc = null;
    try { doc = jsyaml.load(AppState.aceEditor?.getValue() || ''); } catch { /* the notice below says so */ }
    const summary = Workbench.summary(), errors = Workbench.errors();
    el('runConfig').textContent = AppState.loadedConfigFile || 'a configuration';
    el('workspaceReview').replaceChildren(...reviewOf(doc || {}, doc && summary).flatMap(([label, value, tone]) => {
        const name = document.createElement('dt'), content = document.createElement('dd');
        name.textContent = label; content.textContent = value;
        if (tone) content.dataset.tone = tone;
        return [name, content];
    }));
    const notes = [];
    if (errors) notes.push(`The configuration has ${errors === 1 ? 'an error' : `${errors} errors`}.`);
    if (Workbench.dirty()) notes.push('It has changes that are not saved: Run asks which version to use.');
    el('workspaceReviewNote').textContent = notes.join(' ');
    el('workspaceReviewNote').hidden = !notes.length;
    el('workspaceReviewNote').dataset.tone = errors ? 'bad' : 'warn';
    el('imageFacts').textContent = imageFacts(doc || {}, summary);
}

// ---- the last run ----
export function followLastRun() {
    let shown = null;
    JobsPanel.subscribe(({ jobs }) => {
        const job = jobs.filter(entry => !isActive(entry) && entry.finished).reduce((newest, entry) => !newest || entry.finished > newest.finished ? entry : newest, null);
        const key = job ? `${job.jobId} ${job.status} ${job.resultId}` : ''; // the user may rename the result
        if (key === shown) return;
        shown = key;
        const line = el('lastRun');
        line.replaceChildren();
        line.hidden = !job;
        if (!job) return;
        const report = message => showStatus('solverStatus', message, 'error'), { text, tone } = jobState(job);
        const took = job.started ? `, took ${duration(Date.parse(job.finished) - Date.parse(job.started))}` : '';
        const words = document.createElement('p');
        words.textContent = `Last run: ${jobName(job)}, ${when(job.finished)}. ${text}${took}.`;
        words.dataset.tone = tone;
        line.append(words);
        if (job.completed) line.append(actionButton(job.dimension === 3 ? 'Show in 3D' : 'Open its results',
            () => job.dimension === 3 ? openView3d(job.resultId) : JobsPanel.openResult(job), report));
        else line.append(actionButton('See why on the Jobs page', () => switchTab('jobs'), report));
    });
}
