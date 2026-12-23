// The Jobs page: running jobs, the queue in its order, finished jobs, and the log of one of them.
import { AppState } from '../core/state.js';
import { actionButton, badge, jobCards } from '../shell/job-cards.js';
import { duration, isActive, isRunning, isWaiting, jobActivity, jobName, jobState } from '../shell/job-format.js';
import { JobsPanel } from '../shell/jobs-panel.js';
import { openView3d } from '../shell/open-view3d.js';

const PAGE = 20;
const el = id => document.getElementById(id);
const setText = (id, value) => { if (el(id).textContent !== value) el(id).textContent = value; };
const node = (tag, text, className) => {
    const element = document.createElement(tag);
    if (text !== undefined) element.textContent = text;
    if (className) element.className = className;
    return element;
};
const clockTime = value => {
    const date = new Date(value), today = new Date().toDateString() === date.toDateString();
    return today ? date.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }) : date.toLocaleString([], { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' });
};
const report = message => setText('jobsMessage', message);

let state = null, drawCards = null, waitingShown = null;
let history = { offset: 0, shown: null, loading: false, stale: false };
let log = { id: null, chosen: false, shown: null, loading: false };

// ---- the queue ----
function waitingReason(job, slots, running) {
    if (job.status === 'held') return job.message && job.message !== 'Held by the user' ? job.message : 'On hold until the queue is resumed';
    if (job.position > 1 || !slots) return '';
    if (slots.busy >= slots.total) return `Starts when a running analysis ends (${slots.busy} of ${slots.total} running)`;
    if (running >= slots.perWorkspace) return `Starts when this workspace's running analysis ends (limit ${slots.perWorkspace} per workspace)`;
    return 'Starts in a moment';
}
function drawWaiting({ jobs, slots }) {
    const waiting = jobs.filter(isWaiting), running = jobs.filter(isRunning).length;
    const rows = waiting.map(job => ({ job, reason: waitingReason(job, slots, running) }));
    const fingerprint = JSON.stringify(rows.map(({ job, reason }) => [job.jobId, job.status, job.position, reason]));
    if (fingerprint === waitingShown) return;
    waitingShown = fingerprint;
    setText('jobsWaitingCount', waiting.length ? `(${waiting.length})` : '');
    el('jobsWaitingEmpty').hidden = waiting.length > 0;
    el('jobsHold').hidden = !waiting.some(j => j.status === 'queued');
    el('jobsResume').hidden = !waiting.some(j => j.status === 'held');
    el('jobsCancelWaiting').hidden = waiting.length < 2;
    // The keyboard stays on the button that moved a job.
    const focus = document.activeElement?.dataset?.queue;
    el('jobsWaiting').replaceChildren(...rows.map(({ job, reason }, i) => {
        const item = node('li', undefined, 'job-row'), body = node('div', undefined, 'job-row-body');
        const name = node('strong', jobName(job));
        name.title = job.jobId;
        const details = [job.dimension === 3 ? '3D' : '2D', job.meshOnly ? 'mesh only' : '', job.imageName || job.modelName, `submitted ${clockTime(job.created)}${job.source && job.source !== 'WebUI' ? ` by ${job.source}` : ''}`];
        body.append(name, node('small', details.filter(Boolean).join(' · ')));
        if (reason) body.append(node('small', reason, 'job-row-reason'));
        const actions = node('div', undefined, 'job-row-actions');
        const move = (label, title, direction, disabled) => {
            const button = actionButton(label, () => JobsPanel.queueAction(`/${encodeURIComponent(job.jobId)}/move`, { direction }), report);
            button.setAttribute('aria-label', `${title}: ${jobName(job)}`);
            button.title = title;
            button.disabled = disabled;
            button.dataset.queue = `${job.jobId} ${direction}`;
            return button;
        };
        actions.append(move('⤒', 'Move to the front', 'first', i === 0), move('↑', 'Move up', 'up', i === 0), move('↓', 'Move down', 'down', i === rows.length - 1),
            actionButton('Cancel', () => JobsPanel.cancel(job), report));
        item.append(node('span', String(job.position), 'job-row-position'), body, actions);
        return item;
    }));
    if (focus) [...document.querySelectorAll('[data-queue]')].find(b => b.dataset.queue === focus && !b.disabled)?.focus();
}

// ---- finished jobs ----
async function loadHistory() {
    if (history.loading) { history.stale = true; return; }
    history.loading = true;
    try {
        do {
            history.stale = false;
            const workspace = AppState.userId;
            let page = await JobsPanel.request(JobsPanel.url('', `&view=history&offset=${history.offset}&limit=${PAGE}`));
            if (history.offset && history.offset >= page.total) {
                history.offset = Math.max(0, Math.floor((page.total - 1) / PAGE) * PAGE);
                page = await JobsPanel.request(JobsPanel.url('', `&view=history&offset=${history.offset}&limit=${PAGE}`));
            }
            if (workspace !== AppState.userId) continue; // a load asked for meanwhile reads the new workspace
            drawHistory(page);
        } while (history.stale);
    } catch (error) { history.shown = null; report(`The finished jobs could not be read: ${error.message}`); }
    finally { history.loading = false; }
}
function drawHistory(page) {
    el('jobsFinishedEmpty').hidden = page.jobs.length > 0;
    el('jobsFinishedTable').hidden = !page.jobs.length;
    el('jobsPager').hidden = page.total <= PAGE;
    el('analysisJobs').replaceChildren(...page.jobs.map(job => {
        const row = node('tr'), title = node('td'), outcome = node('td'), actions = node('td');
        const name = node('strong', jobName(job));
        name.title = job.jobId;
        title.append(name, node('small', [job.dimension === 3 ? '3D' : '2D', job.meshOnly ? 'mesh only' : '', job.imageName || job.modelName, job.source && job.source !== 'WebUI' ? `by ${job.source}` : ''].filter(Boolean).join(' · ')));
        outcome.append(badge(job));
        if (job.message && jobState(job).tone !== 'ok') outcome.append(node('small', job.message));
        const times = node('td', clockTime(job.finished || job.created));
        if (job.started && job.finished) times.append(node('small', `took ${duration(Date.parse(job.finished) - Date.parse(job.started))}`));
        if (job.dimension === 3 && job.completed) actions.append(actionButton('Show in 3D', () => openView3d(job.resultId), report));
        else if (job.completed) actions.append(actionButton('Open results', () => JobsPanel.openResult(job), report));
        actions.append(actionButton('Show log', () => showLog(job.jobId), report));
        row.append(title, outcome, times, actions);
        return row;
    }));
    el('jobsPrevious').disabled = history.offset === 0;
    el('jobsNext').disabled = page.nextOffset === null;
    setText('jobsPage', page.total ? `${history.offset + 1} to ${Math.min(history.offset + PAGE, page.total)} of ${page.total}` : '');
}
async function clearHistory() {
    const select = el('jobsHistoryPeriod'), label = select.selectedOptions[0].textContent;
    if (!confirm(`Delete the records of finished jobs (${label.toLowerCase()})? Results and active jobs are kept.`)) return;
    const { deleted } = await JobsPanel.post('/history/delete', { period: select.value });
    history.offset = 0;
    if (log.id && !state.jobs.some(j => j.jobId === log.id && isActive(j))) chooseLog(null);
    report(`${deleted} record${deleted === 1 ? '' : 's'} of finished jobs deleted.`);
    await loadHistory();
}

// ---- the log ----
function chooseLog(id, chosen = false) {
    log = { ...log, id, chosen, shown: null };
    el('jobLogPanel').hidden = !id;
    el('solverOutput').textContent = '';
    setText('jobDetails', '');
}
export async function showLog(id) {
    chooseLog(id, true);
    await loadLog();
    el('jobLogPanel').scrollIntoView({ block: 'nearest' });
}
async function loadLog() {
    const id = log.id;
    if (!id || log.loading) return;
    log.loading = true;
    try {
        const job = await JobsPanel.request(JobsPanel.url(`/${encodeURIComponent(id)}`, '&lines=500'));
        if (id !== log.id) return;
        const lines = (job.logTail || []).join('\n'), key = `${job.status}\n${job.progress}\n${lines}`;
        setText('jobLogTitle', `Log of ${jobName(job)}`);
        setText('jobDetails', [jobState(job).text, isRunning(job) ? jobActivity(job) : '', job.message].filter(Boolean).join(' · '));
        if (key === log.shown) return;
        const output = el('solverOutput'), atEnd = !log.shown || output.scrollHeight - output.scrollTop - output.clientHeight < 40;
        log.shown = key;
        log.ended = !isActive(job);
        output.textContent = lines || 'No output yet.';
        // follow the output unless the user has scrolled back
        if (atEnd) output.scrollTop = output.scrollHeight;
    } catch (error) { if (id === log.id) { log.shown = null; setText('jobDetails', `The log could not be read: ${error.message}`); } }
    finally { log.loading = false; if (id !== log.id) void loadLog(); }
}

// ---- how many analyses at the same time ----
async function loadSettings() {
    const s = await JobsPanel.request('/api/jobs/settings');
    const form = el('jobsSettingsForm');
    setText('jobsSettingsSummary', String(s.total));
    for (const [id, key, placeholder] of [['jobsMaxProcesses', 'maxProcesses', s.total], ['jobsMaxPerWorkspace', 'maxPerWorkspace', s.perWorkspace], ['jobsThreads', 'threads', 'all cores']]) {
        const input = el(id);
        input.value = s.saved[key] ?? '';
        input.placeholder = String(placeholder);
        input.disabled = !s.editable || Boolean(s.fixed[key]);
        input.title = s.fixed[key] ? `Set by the environment variable ${s.fixed[key]}` : '';
    }
    // On one's own computer the workspaces share the limit.
    el('jobsMaxPerWorkspace').closest('label').hidden = !s.shared;
    form.querySelector('button').hidden = !s.editable;
    const fixed = Object.values(s.fixed).filter(Boolean);
    const advice = s.machine && s.total > 1 && !s.threads
        ? ` Each solver uses all ${s.machine.cpus} threads of this computer: with ${s.total} at the same time, ${Math.max(1, Math.floor(s.machine.cpus / s.total))} per solver is usually faster.` : '';
    setText('jobsSettingsHint', !s.editable ? 'An administrator sets these values.'
        : `${s.machine.cpus} threads and ${s.machine.memoryGb} GB of memory in this computer. Every analysis needs its own memory.${advice}${fixed.length ? ` Set by the environment: ${fixed.join(', ')}.` : ''}`);
}
async function saveSettings(event) {
    event.preventDefault();
    const body = {};
    for (const [id, key] of [['jobsMaxProcesses', 'maxProcesses'], ['jobsMaxPerWorkspace', 'maxPerWorkspace'], ['jobsThreads', 'threads']])
        if (!el(id).disabled) body[key] = el(id).value === '' ? null : Number(el(id).value);
    try {
        await JobsPanel.post('/settings', body, 'PUT');
        await loadSettings();
        report('Saved. Running analyses go on; the queue uses the new limit at once.');
        await JobsPanel.refresh();
    } catch (error) { report(error.message); }
}

function update(next) {
    if (state && state.workspace !== next.workspace) {
        history = { ...history, offset: 0, shown: null };
        chooseLog(null);
        report('');
    }
    state = next;
    const { jobs, slots, counts } = next, now = Date.now() + next.clock, running = jobs.filter(isRunning);
    setText('jobsWorkspace', next.workspace);
    const others = slots ? slots.busy - running.length : 0;
    setText('jobsSlots', slots ? `(${running.length} of ${slots.total}${others > 0 ? `, ${others} in other workspaces` : ''})` : running.length ? `(${running.length})` : '');
    el('jobsRunningEmpty').hidden = running.length > 0;
    drawCards(jobs, now);
    drawWaiting(next);
    if (AppState.currentTab !== 'jobs') return;
    const fingerprint = `${next.workspace}|${counts.history}|${jobs.filter(j => !isActive(j)).map(j => j.jobId).join()}`;
    if (fingerprint !== history.shown) { history.shown = fingerprint; void loadHistory(); }
    // Without a choice the log is that of the job that runs.
    if (!log.chosen && running.length && !running.some(j => j.jobId === log.id)) chooseLog(running[0].jobId);
    if (log.id && !(log.shown && log.ended)) void loadLog();
}

export function mount() {
    drawCards = jobCards(el('jobsRunning'), { cancel: JobsPanel.cancel, showLog, onError: report });
    const click = (id, action) => { el(id).onclick = () => void Promise.resolve(action()).catch(error => report(error.message)); };
    click('jobsHold', () => JobsPanel.queueAction('/hold'));
    click('jobsResume', () => JobsPanel.queueAction('/resume'));
    click('jobsCancelWaiting', async () => {
        if (!confirm('Cancel every waiting job of this workspace? Running analyses go on.')) return;
        const { cancelled } = await JobsPanel.queueAction('/cancel-waiting');
        report(`${cancelled} waiting job${cancelled === 1 ? '' : 's'} cancelled.`);
    });
    click('jobsPrevious', () => { history.offset = Math.max(0, history.offset - PAGE); return loadHistory(); });
    click('jobsNext', () => { history.offset += PAGE; return loadHistory(); });
    click('jobsClearHistory', clearHistory);
    click('jobLogClose', () => chooseLog(null, true));
    click('jobLogCopy', async () => { await navigator.clipboard.writeText(el('solverOutput').textContent); report('Log copied.'); });
    el('jobsSettingsForm').onsubmit = saveSettings;
    JobsPanel.subscribe(update);
}
export async function enter() {
    history.shown = null;
    if (state) update(state);
    await Promise.all([JobsPanel.refresh(), loadSettings().catch(error => setText('jobsSettingsHint', error.message))]);
}
