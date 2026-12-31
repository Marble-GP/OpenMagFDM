// The page "3D View": what is shown (a 3D result or a model file), its parts, colours and cut, its mesh quality.
import { when } from '../core/names.js';
import { AppState } from '../core/state.js';
import { digits, mm, node, request, table, url } from '../fem3d/api.js';
import { histogram, stepChart } from './charts.js';
import { css, gradient, partColour } from './colours.js';
import { arrived, Loading } from './loading.js';
import { Stopped, Viewer } from './viewer.js';

const el = id => document.getElementById(`view3d${id}`);
const UNITS = { B: 'T', B_magnitude: 'T', H: 'A/m', A: 'Wb/m', J: 'A/m²', M: 'A/m', mu_r: '', energy_density: 'J/m³', loss_density: 'W/m³' };
const NAMES = { B: 'flux density B', B_magnitude: 'flux density |B|', H: 'field strength H', A: 'vector potential A', J: 'current density J', M: 'magnetization M', mu_r: 'relative permeability', energy_density: 'energy density', loss_density: 'iron loss density' };
const METRICS = { shape: ['element shape', 'shape below', .2, ''], aspect: ['longest / shortest edge', 'edge ratio above', 10, ''], size: ['element size', 'size below', null, 'mm'] };
const AIR = [214, 224, 230];
// name, unit, the row's vector and its component
const FORCES = [['Force x', 'N', 'force', 0], ['Force y', 'N', 'force', 1], ['Force z', 'N', 'force', 2], ['Torque x', 'N·m', 'torque', 0], ['Torque y', 'N·m', 'torque', 1], ['Torque z', 'N·m', 'torque', 2]];

let viewer = null, loading = null, workspace = null;
let source = null;  // {type: 'result' | 'model', name}
let info = null;    // of a result: its steps, report, torque and forces
let loaded = null;  // the mesh in the worker: {cells, nodes, corners, arrays, groups, volumes}
let step;           // of the field files; undefined without any
let box = null;     // extent of the parts shown
let cutAt = null;   // position of the cut [mm] or its angle [deg]
let modelTimes = new Map(); // of the model files in the last list
let maxElements = null; // what this server lets the view show
let painted = null; // the colours of the last picture, which the worker's value of an element belongs to
const visible = new Map(); // by the name of a part: the user's choice, kept from step to step

// Runs `work` again after a call that came meanwhile, never twice at once. Gives false when it failed.
function latest(work) {
    let running = false, again = false;
    return async () => {
        if (running) { again = true; return true; }
        let done;
        running = true;
        do {
            again = false; done = true;
            try { await work(); } catch (error) { done = false; if (!(error instanceof Stopped)) status(error.message, true); }
        } while (again);
        running = false;
        return done;
    };
}
// 'busy' is for screen readers: the notice over the picture shows it
function status(text = '', state = '') { el('Status').textContent = text; el('Status').dataset.state = state === true ? 'error' : state; }
const isVisible = group => visible.get(group.name) ?? !group.air;
const shownGroups = () => loaded.groups.filter(isVisible).map(group => group.id);
const colourOf = group => group.rgb || (group.air ? AIR : partColour(Math.max(0, group.id)));
// The triangles of a CAD, STL or section model are a picture, not the mesh of an analysis.
const isMesh = () => source.type === 'result' || loaded.volumes;

// ---- what can be shown ----
async function listSources() {
    const answer = await request(url('/api/view3d')), { results, models } = answer, select = el('Source'), chosen = source ? `${source.type}:${source.name}` : '';
    const group = (label, items) => { const root = node('optgroup'); root.label = label; root.append(...items); return root; };
    const option = (value, text) => { const item = node('option', '', text); item.value = value; return item; };
    select.replaceChildren(option('', results.length + models.length ? 'Choose a 3D result or model…' : 'No 3D results or models in this workspace'));
    if (results.length) select.append(group('3D results', results.map(r => option(`result:${r.name}`, `${r.config || r.name}, ${when(r.modified)}, ${r.status === 'mesh_only' ? 'mesh only' : `${r.steps} step${r.steps === 1 ? '' : 's'} with fields`}`))));
    if (models.length) select.append(group('Model files', models.map(m => option(`model:${m.name}`, m.name))));
    if (chosen && ![...select.options].some(o => o.value === chosen)) select.append(option(chosen, source.name));
    select.value = chosen;
    modelTimes = new Map(models.map(m => [m.name, m.modified])); maxElements = answer.maxElements;
}

function forget() {
    source = info = loaded = box = painted = null; step = undefined;
    el('Details').hidden = el('Steps').hidden = el('Legend').hidden = el('Element').hidden = true;
    el('Parts').replaceChildren(); el('Note').hidden = true; el('Hint').hidden = false;
    if (viewer) { viewer.shown = false; viewer.mark(null); viewer.canvas.style.visibility = 'hidden'; }
}
function meshAddress() {
    const name = encodeURIComponent(source.name);
    if (source.type === 'result') return { url: url(`/api/view3d/results/${name}/mesh`, step === undefined ? {} : { step }) };
    return /\.stl$/i.test(source.name) ? { url: url(`/api/models/${name}`), format: 'stl', scale: 1e-3, most: maxElements, picture: true } : { url: url(`/api/view3d/models/${name}`), picture: true };
}
// What a request to the worker is at, for the notice over the picture. waiting: what the server does before it answers
const follow = (task, what, waiting) => ({ phase, done, total }) => {
    if (phase === 'wait') task.report(waiting);
    else if (phase === 'receive') task.report(arrived(what, done, total), total ? done / total : undefined);
    else task.report('Preparing the picture…');
};
// Reads the chosen source and step, and shows it; the camera stays from step to step.
let wanted = null; // {source, step, fresh}; null: nothing
let asking = null; // ends the page's own request for what a result holds
function stop() { viewer.stop(); asking?.abort(); }
const load = latest(async () => {
    if (!wanted) return;
    const { source: next, fresh } = wanted, title = `Loading ${next.name}`, task = loading.start(fresh ? title : 'Loading the step', fresh);
    status(`${title}…`, 'busy');
    el('Canvas').setAttribute('aria-busy', 'true'); // not the page: that would silence its status
    try { await loadWanted(task); }
    finally { task.end(); el('Canvas').removeAttribute('aria-busy'); if (fresh) el('Hint').hidden = Boolean(loaded); }
});
async function loadWanted(task) {
    const { source: next, step: at, fresh } = wanted, isCad = next.type === 'model' && !/\.(stl|json|msh)$/i.test(next.name);
    try {
        if (fresh) {
            forget();
            source = next; el('Hint').hidden = true;
            if (next.type === 'result') {
                asking = new AbortController();
                const { result } = await request(url(`/api/view3d/results/${encodeURIComponent(next.name)}`), { signal: asking.signal });
                if (wanted?.source !== next) return;
                info = result;
                if (!info.hasMesh) { showRun(); el('Details').hidden = false; el('Quality').hidden = true; throw Error('This analysis has written no mesh. Its messages are below.'); }
            }
        }
        if (/\.stl$/i.test(next.name) && maxElements === null) await listSources(); // the server checks the others
        if (wanted?.source !== next) return;
        step = info?.steps.length ? info.steps.includes(at) ? at : info.steps[0] : undefined;
        if (wanted?.source === next && wanted.step === at) wanted.step = step;
        loaded = null;
        const mesh = await viewer.ask('load', meshAddress(), follow(task, isMeshFile(next) ? 'the mesh' : 'the model', isCad ? 'Gmsh is meshing the surfaces of the solids. A model with many solids takes up to a minute the first time.' : 'Waiting for the server…'));
        if (wanted?.source !== next) return;
        loaded = mesh;
    } catch (error) { if (wanted?.source !== next) return; throw error; } // another choice, or none, came meanwhile
    viewer.canvas.style.visibility = '';
    viewer.mark(null); el('Element').hidden = true;
    showSteps(); showParts(); colourChoices(); showRun();
    el('Quality').hidden = el('Details').hidden = false;
    await measure(fresh);
    const drawn = await draw();
    void count();
    if (drawn) status(); // else it says why
}
const isMeshFile = ({ type, name }) => type === 'result' || /\.msh$/i.test(name);
async function open(next, at) {
    stop(); // what was chosen before
    wanted = { source: next, step: at, fresh: true };
    visible.clear(); cutAt = null; el('Cut').value = ''; el('Filter').checked = false;
    history.replaceState(null, '', `/view3d?${new URLSearchParams({ [next.type]: next.name })}`);
    await load();
}
// Back to an empty view, whatever it is at.
function clear() { stop(); wanted = null; forget(); status(); }
function cancel() {
    clear();
    el('Source').value = ''; history.replaceState(null, '', '/view3d'); el('Source').focus();
}
async function goTo(at) {
    // another source, or a later step, may still wait for its turn
    if (source !== wanted?.source || !info?.steps.includes(at) || at === wanted.step) return;
    wanted = { source, step: at, fresh: false };
    await load();
}
// fit: look at it from the start, else the camera stays
async function measure(fit) {
    box = await viewer.ask('bounds', { groups: shownGroups() });
    viewer.setBox(box);
    if (fit) viewer.view(box.high[2] - box.low[2] < 1e-9 ? 'z' : 'iso');
    placeCut();
}

// ---- parts ----
function showSteps() {
    const steps = info?.steps || [], k = steps.indexOf(step), row = info?.torque.find(r => r.step === step);
    const places = (info?.moves.find(r => r.step === step)?.places || []).map(({ name, at }) => `, ${name} at ${at.map(mm).join(', ')} mm`).join('');
    el('Steps').hidden = steps.length < 2;
    el('Step').max = steps.length - 1; el('Step').value = k;
    el('Previous').disabled = k <= 0; el('Next').disabled = k < 0 || k >= steps.length - 1;
    el('StepText').textContent = `step ${step}${row?.angle === null || row?.angle === undefined ? '' : `, ${digits(row.angle)}°`}${places}`;
}
function showParts() {
    el('Parts').replaceChildren(...loaded.groups.map(group => {
        const item = node('li'), label = node('label'), box = node('input'), swatch = node('i'), name = node('span', '', group.name);
        box.type = 'checkbox'; box.checked = isVisible(group);
        box.onchange = () => { visible.set(group.name, box.checked); void changedParts(); };
        swatch.style.background = css(colourOf(group));
        label.title = `${group.name}: ${group.elements} ${isMesh() ? 'elements' : 'triangles'}`;
        label.append(box, swatch, name); item.append(label);
        return item;
    }));
    el('Solid').hidden = !loaded.groups.some(group => group.air);
    const note = info?.sectionOnly ? 'This run wrote only the mesh of its section. Run it again with “Mesh only” to see the whole mesh.'
        : source.type === 'model' && /\.json$/i.test(source.name) ? 'A section: the stack and its layers come from the configuration. “Mesh only” in Model & Run builds the whole model.'
            : source.type === 'model' && /\.stl$/i.test(source.name) ? 'Lengths are read as millimetres.' : '';
    el('Note').textContent = note; el('Note').hidden = !note;
}
async function changedParts() { await measure(false); void draw(); void count(); }
function chooseParts(rule) { if (!loaded) return; for (const group of loaded.groups) visible.set(group.name, rule(group)); showParts(); void changedParts(); }

// ---- colour, cut and filter ----
function colourChoices() {
    const select = el('Colour'), before = select.value, option = (value, text) => { const item = node('option', '', text); item.value = value; return item; };
    select.replaceChildren(option('group', source.type === 'result' ? 'by material' : 'by part'));
    if (isMesh()) for (const [metric, [name]] of Object.entries(METRICS)) select.append(option(`metric:${metric}`, name));
    for (const { name } of loaded.arrays) if (name !== 'B_magnitude' || !loaded.arrays.some(a => a.name === 'B')) select.append(option(`field:${name}`, NAMES[name] || name));
    select.value = [...select.options].some(o => o.value === before) ? before : 'group';
}
function colour() {
    const [kind, name] = el('Colour').value.split(':'), component = el('Component').value;
    if (kind === 'group') return { kind, palette: loaded.groups.map(group => [group.id, colourOf(group)]) };
    const factor = name === 'size' ? 1000 : 1, low = Number(el('Low').value) / factor, high = Number(el('High').value) / factor;
    const range = !el('Auto').checked && el('Low').value !== '' && high > low ? [low, high] : null;
    if (kind === 'metric') return { kind, name, range, scale: name === 'aspect' ? 'badHigh' : 'badLow', title: METRICS[name][0], unit: METRICS[name][3], factor };
    const vector = loaded.arrays.find(a => a.name === name).components === 3, signed = vector && component !== 'magnitude';
    return {
        kind, name, component, range, signed, vector, scale: signed ? 'signed' : 'magnitude', factor, unit: UNITS[name] ?? '',
        title: `${NAMES[name] || name}${signed ? `, ${el('Component').selectedOptions[0].textContent}` : ''}`,
        url: url(`/api/view3d/results/${encodeURIComponent(source.name)}/field`, { step, field: name }),
    };
}
const cutLimits = () => { const axis = 'xyz'.indexOf(el('Cut').value); return axis < 0 ? [0, 180] : [box.low[axis] * 1000, box.high[axis] * 1000]; };
// Shows where the cut is; it starts in the middle.
function placeCut() {
    const choice = el('Cut').value;
    el('CutOptions').hidden = !choice;
    if (!choice || !box) return;
    const [low, high] = cutLimits();
    cutAt ??= choice === 'axis' ? 0 : (low + high) / 2;
    el('CutUnit').textContent = choice === 'axis' ? 'angle' : `${choice} =`; el('CutSuffix').textContent = choice === 'axis' ? '°' : 'mm';
    el('CutValue').value = digits(cutAt); el('CutAt').value = high > low ? (cutAt - low) / (high - low) * 1000 : 0;
}
function plane() {
    const choice = el('Cut').value;
    if (!choice) return null;
    // the side that is kept turns its cut towards the first view
    const value = cutAt ?? 0, sign = el('Flip').checked === (choice === 'y' || choice === 'axis') ? 1 : -1, angle = value * Math.PI / 180, axis = 'xyz'.indexOf(choice);
    const normal = choice === 'axis' ? [-Math.sin(angle), Math.cos(angle), 0] : [0, 1, 2].map(i => i === axis ? 1 : 0);
    return { normal: normal.map(x => sign * x), offset: choice === 'axis' ? 0 : sign * value / 1000, whole: el('Whole').checked };
}
function filter() {
    const metric = el('Metric').value, limit = Number(el('Limit').value) / (metric === 'size' ? 1000 : 1);
    return isMesh() && el('Filter').checked && el('Limit').value !== '' ? { metric, limit } : null;
}
let again = false; // the graphics memory was lost or the last picture failed: send everything
const draw = latest(async () => {
    if (!loaded) return;
    const mesh = loaded, paint = colour(), cutting = plane(), only = filter(), fresh = again, task = loading.start('Updating the picture');
    again = false;
    const { range, elements } = await viewer.show({ groups: shownGroups(), plane: cutting, filter: only, colour: paint, fresh }, { plane: cutting && !cutting.whole ? cutting : null, edges: el('Edges').checked, box: Boolean(only) }, follow(task, `the ${paint.title}`, 'Waiting for the server…')).catch(error => { again = true; throw error; }).finally(task.end);
    if (mesh !== loaded) return;
    painted = paint;
    el('FilterCount').textContent = only ? `${elements} element${elements === 1 ? '' : 's'}` : '';
    const legend = el('Legend'), [title, bar, low, high] = legend.children;
    el('Component').hidden = !paint.vector;
    el('Range').hidden = legend.hidden = !range;
    if (!range) return;
    title.textContent = `${paint.title}${paint.unit ? ` [${paint.unit}]` : ''}`; bar.style.background = gradient(paint.scale);
    low.textContent = digits(range[0] * paint.factor); high.textContent = digits(range[1] * paint.factor);
    el('Low').disabled = el('High').disabled = el('Auto').checked;
    if (el('Auto').checked) { el('Low').value = low.textContent; el('High').value = high.textContent; }
});

// ---- mesh quality ----
const value = (metric, x) => metric === 'size' ? mm(x) : digits(x);
const count = latest(async () => {
    if (!loaded) return;
    const mesh = loaded, metric = el('Metric').value, name = new Map(loaded.groups.map(group => [group.id, group.name])), parts = loaded.groups.filter(group => group.id >= 0).length, text = x => value(metric, x);
    el('QualityHeading').textContent = isMesh() ? 'Mesh' : 'Model';
    el('MeshText').textContent = isMesh() ? `${mesh.nodes} nodes, ${mesh.cells} ${{ 3: 'triangles', 4: 'tetrahedra', 6: 'prisms' }[mesh.corners]}. The numbers below are of the parts shown${mesh.corners === 6 ? '; the shape of a prism is that of its triangle' : ''}.`
        : `${parts} part${parts === 1 ? '' : 's'}, drawn by ${parts === 1 ? 'its surface' : 'their surfaces'}: a cut shows ${parts === 1 ? 'it' : 'them'} hollow, and the triangles are not the mesh of an analysis.`;
    el('QualityBody').hidden = !isMesh();
    if (!isMesh()) return;
    const { bins, edges, count: total, rows, worst } = await viewer.ask('statistics', { groups: shownGroups(), metric });
    if (mesh !== loaded) return;
    histogram(el('Histogram'), { bins, edges, count: total }, x => `${text(x)}${metric === 'size' ? ' mm' : ''}`);
    el('Groups').replaceChildren(table([
        [source.type === 'result' ? 'Material' : 'Part', row => name.get(row.group)], ['Elements', row => row.elements], ['Shape, worst', row => digits(row.shapeMin)], ['mean', row => digits(row.shapeMean)],
        ['Edge ratio, worst', row => digits(row.aspectMax)], ['Size [mm]', row => `${mm(row.sizeMin)} to ${mm(row.sizeMax)}`], mesh.volumes ? ['Volume [mm³]', row => digits(row.volume * 1e9)] : ['Area [mm²]', row => digits(row.volume * 1e6)],
    ], rows));
    const list = table([['Element', row => row.cell], [source.type === 'result' ? 'Material' : 'Part', row => name.get(row.group)], [METRICS[metric][0] + (metric === 'size' ? ' [mm]' : ''), row => text(row.value)], ['At x, y, z [mm]', row => row.centre.map(mm).join(', ')]], worst);
    list.querySelectorAll('tbody tr').forEach((line, k) => {
        const button = node('button', 'view3d-link', line.firstChild.textContent);
        button.type = 'button'; button.title = 'Show this element';
        line.firstChild.replaceChildren(button); line.className = 'view3d-worst';
        line.onclick = () => void showElement(worst[k].cell);
    });
    el('Worst').replaceChildren(list);
});
function metricChanged() {
    const [, text, limit, unit] = METRICS[el('Metric').value];
    el('FilterText').textContent = text; el('Limit').value = limit ?? ''; el('LimitUnit').textContent = unit;
    void count();
    if (el('Filter').checked) void draw();
}
async function showElement(cell) {
    try {
        const element = await viewer.ask('element', { cell });
        viewer.mark(element, true); describe(element);
        el('Canvas').scrollIntoView({ block: 'nearest' });
    } catch (error) { if (!(error instanceof Stopped)) status(error.message, true); }
}
function data(target, rows) { target.replaceChildren(...rows.filter(([, text]) => text !== null && text !== undefined && text !== '').flatMap(([term, text]) => [node('dt', '', term), node('dd', '', String(text))])); }
function describe(element) {
    el('Element').hidden = !element;
    if (!element || !loaded) return;
    const field = painted?.kind === 'field' && element.value !== null ? painted : null, [x, y, z] = element.centre;
    data(el('ElementData'), [
        [source.type === 'result' ? 'Material' : 'Part', loaded.groups.find(group => group.id === element.group)?.name], [field?.title, field && `${digits(element.value)} ${field.unit}`],
        ['Centre', `${[x, y, z].map(mm).join(', ')} mm`], ['r, θ', `${mm(Math.hypot(x, y))} mm, ${digits(Math.atan2(y, x) * 180 / Math.PI)}°`],
        ...(isMesh() ? [['Element', element.cell], ['Shape', digits(element.shape)], ['Edge ratio', digits(element.aspect)], ['Size', `${mm(element.size)} mm`]] : []),
    ]);
}

// ---- the run ----
function showRun() {
    const report = info?.report;
    el('Run').hidden = !info; el('Forces').hidden = !info?.forces.length; el('Loss').hidden = !info?.ironLoss;
    if (!info) return;
    const states = { ok: 'finished', mesh_only: 'mesh only, no fields', not_converged: 'some steps did not converge', error: 'failed' };
    data(el('RunData'), [
        ['Outcome', report ? states[report.status] || report.status : 'no report yet: the run has not ended'], ['Message', report?.error], ['Unknowns', report?.estimate?.unknowns],
        ['Memory', [report?.estimate?.memory_gb && `about ${digits(report.estimate.memory_gb)} GB estimated for the solve`, report?.peakMemoryGb && `${digits(report.peakMemoryGb)} GB used`].filter(Boolean).join(', ')],
        ['Smallest angle of the section', report?.mesh?.min_angle_deg === undefined ? null : `${digits(report.mesh.min_angle_deg)}°`], ['Time', report?.seconds === undefined ? null : `${digits(report.seconds)} s`],
        ['Result', info.name],
    ]);
    el('Warnings').replaceChildren(...(report?.warnings || []).map(text => node('li', '', text)));
    // without a rotor there is no torque: how the co-energy changes
    if (info.torque.length) stepChart(el('Torque'), { name: 'Torque', unit: 'N·m' }, info.torque.map(({ torque, ...row }) => ({ ...row, value: torque })), step, at => void goTo(at));
    else stepChart(el('Torque'), { name: 'Co-energy', unit: 'J' }, info.moves.map(row => ({ step: row.step, angle: null, converged: row.converged, value: row.coenergy })), step, at => void goTo(at));
    showForces();
    if (info.ironLoss) showLoss(info.ironLoss);
}
function showLoss({ materials, total, period_s: period, steps, harmonics, first_step: first, last_step: last }) {
    const rows = [...materials, ...(materials.length > 1 ? [{ ...total, material: 'Together' }] : [])];
    el('LossTable').replaceChildren(table([['Material', row => row.material], ['Loss [W]', row => digits(row.total)], ['Hysteresis [W]', row => digits(row.hysteresis)], ['Eddy currents [W]', row => digits(row.eddy)],
        ['Mean [W/m³]', row => digits(row.mean_W_per_m3)], ['Largest [W/m³]', row => digits(row.max_W_per_m3)]], rows));
    el('LossNote').textContent = `Over one period of ${digits(period)} s: ${steps} steps, ${first} to ${last}, harmonics up to ${harmonics} times ${digits(1 / period)} Hz.${loaded?.arrays.some(a => a.name === 'loss_density') ? ' “Colour” shows where it arises.' : ''}`;
}
const bodyName = body => body === '_other' ? 'Everything else' : body;
// The forces of the step shown (of the last one when it has none), and one of them over the steps.
function showForces() {
    const { forces } = info, bodies = [...new Set(forces.map(row => row.body))];
    if (!bodies.length) return;
    const at = forces.some(row => row.step === step) ? step : forces.at(-1).step, shown = forces.filter(row => row.step === at);
    el('ForceTable').replaceChildren(table([['Part', row => bodyName(row.body)], ...FORCES.map(([name, unit, key, k]) => [`${name} [${unit}]`, row => digits(row[key][k])])], shown));
    el('ForceNote').textContent = `Step ${at}${info.moves.length ? '' : `, rotor at ${digits(shown[0].angle)}°`}, torques about the origin. ${bodies.includes('_other') ? 'Everything else: the parts without calc_force, the end rings and the boundary.' : ''}`;
    const part = el('ForcePart'), value = el('ForceValue'), before = part.value;
    part.replaceChildren(...bodies.map(body => { const item = node('option', '', bodyName(body)); item.value = body; return item; }));
    part.value = bodies.includes(before) ? before : bodies[0];
    const [name, unit, key, k] = FORCES[value.value], unconverged = new Set([...info.torque, ...info.moves].filter(row => !row.converged).map(row => row.step));
    const rows = forces.filter(row => row.body === part.value).map(row => ({ step: row.step, angle: info.moves.length ? null : row.angle, value: row[key][k], converged: !unconverged.has(row.step) }));
    el('ForceChoice').hidden = rows.length < 2;
    stepChart(el('ForceChart'), { name: `${name} on ${bodyName(part.value)}`, unit }, rows, step, to => void goTo(to));
}

// ---- the page ----
export function mount() {
    const on = (id, event, action) => el(id).addEventListener(event, action), redraw = () => void draw();
    try {
        viewer = new Viewer(el('Canvas'), { axes: el('Axes'), onpick: element => { viewer.mark(element); describe(element); }, onlost: () => { again = true; void draw(); }, onerror: error => status(error.message, true) });
    } catch (error) { el('Hint').textContent = error.message; el('Source').disabled = true; return; }
    viewer.canvas.style.visibility = 'hidden';
    loading = new Loading(el('Loading'));
    on('Cancel', 'click', cancel);
    on('Source', 'change', () => { const [, type, name] = /^(\w+):(.*)$/.exec(el('Source').value) || []; if (name) void open({ type, name }); });
    on('Reload', 'click', () => { void refresh(); reload(); });
    on('Step', 'input', () => void goTo(info.steps[el('Step').value]));
    on('Previous', 'click', () => void goTo(info.steps[info.steps.indexOf(step) - 1]));
    on('Next', 'click', () => void goTo(info.steps[info.steps.indexOf(step) + 1]));
    on('All', 'click', () => chooseParts(() => true));
    on('None', 'click', () => chooseParts(() => false));
    on('Solid', 'click', () => chooseParts(group => !group.air));
    on('Colour', 'change', () => { el('Auto').checked = true; redraw(); });
    el('ForceValue').replaceChildren(...FORCES.map(([name], k) => { const item = node('option', '', name); item.value = k; return item; }));
    el('ForceValue').value = FORCES.length - 1;
    on('ForcePart', 'change', () => showForces()); on('ForceValue', 'change', () => showForces());
    on('Component', 'change', redraw); on('Edges', 'change', redraw); on('Flip', 'change', redraw); on('Whole', 'change', redraw);
    on('Auto', 'change', redraw); on('Low', 'change', redraw); on('High', 'change', redraw);
    on('Cut', 'change', () => { cutAt = null; placeCut(); redraw(); });
    on('CutAt', 'input', () => { if (!box) return; const [low, high] = cutLimits(); cutAt = low + (high - low) * el('CutAt').value / 1000; placeCut(); redraw(); });
    on('CutValue', 'change', () => { cutAt = el('CutValue').value === '' ? null : Number(el('CutValue').value); placeCut(); redraw(); });
    on('Metric', 'change', metricChanged); on('Filter', 'change', redraw); on('Limit', 'change', () => { if (el('Filter').checked) redraw(); });
    on('ElementClose', 'click', () => { viewer.mark(null); describe(null); });
    for (const button of document.querySelectorAll('.view3d-views button')) button.addEventListener('click', () => viewer.view(button.dataset.view));
    metricChanged();
}
function reload() { if (source) { stop(); wanted = { source: { ...source }, step, fresh: true }; void load(); } }
async function refresh() { try { await listSources(); } catch (error) { status(error.message, true); } }
// Shows what the address names: /view3d?result=NAME or ?model=NAME
export async function enter() {
    if (!viewer) return;
    if (workspace !== AppState.userId) { workspace = AppState.userId; if (wanted) clear(); }
    const query = new URLSearchParams(location.search), type = query.has('result') ? 'result' : query.has('model') ? 'model' : null, name = type && query.get(type);
    const other = name && !(source?.type === type && source.name === name), before = !other && source?.type === 'model' ? modelTimes.get(source.name) : undefined;
    if (other) void open({ type, name });
    else if (source) history.replaceState(null, '', `/view3d?${new URLSearchParams({ [source.type]: source.name })}`);
    await refresh();
    // the file was replaced since it was drawn
    if (before && source?.type === 'model' && modelTimes.has(source.name) && modelTimes.get(source.name) !== before) reload();
}
