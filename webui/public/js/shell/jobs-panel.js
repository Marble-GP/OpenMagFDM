// The jobs of the workspace as every page sees them: submitted here, polled from the server, shown in
// the header and on the run page. The Jobs page (jobs/) builds on the same data.
// The server owns the jobs: changing the workspace or closing the page never cancels a solve.
import { AppState } from '../core/state.js';
import { showStatus } from '../core/ui.js';
import { switchTab } from '../router.js';
import { jobCards } from './job-cards.js';
import { isActive, isRunning, isWaiting, jobName, jobState, summary } from './job-format.js';
import { refreshResultsList, updateCustomSelectDisplay } from './result-list.js';

export const JobsPanel = (() => {
    let timer, stopped = false, busy = false, again = false, user = null, resultsFingerprint = null, drawCards = null;
    let state = null; // {workspace, jobs, counts, slots, clock}: clock is the server's time minus this browser's [ms]
    const listeners = new Set();
    const el = id => document.getElementById(id);
    const text = (id, value) => { if (el(id) && el(id).textContent !== value) el(id).textContent = value; };

    async function request(url, options = {}) {
        const response = await fetch(url, { ...options, signal: AbortSignal.timeout(30000) }), data = await response.json();
        if (!response.ok || !data.success) throw Object.assign(Error(data.error || 'Job service unavailable'), { status: response.status });
        return data;
    }
    const post = (path, body = {}, method = 'POST') => request(`/api/jobs${path}`, {
        method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ userId: AppState.userId, ...body }),
    });
    const url = (path = '', query = '') => `/api/jobs${path}?userId=${encodeURIComponent(AppState.userId)}${query}`;

    async function submit(input) {
        const storageKey = `omfdm.pendingJob.${AppState.userId}`, signature = JSON.stringify(input);
        let pending;
        try { pending = JSON.parse(localStorage.getItem(storageKey)); } catch {}
        if (!pending || pending.signature !== signature) pending = { signature, key: crypto.randomUUID() };
        try { localStorage.setItem(storageKey, JSON.stringify(pending)); } catch {}
        let job;
        try { job = await post('', { ...input, idempotencyKey: pending.key }); }
        catch (error) {
            // A refusal is final: with the same key the server would answer with the refused job, also after the
            // user has corrected the inputs. Without an answer the key stays, so that nothing starts twice.
            if ((error.status >= 400 && error.status < 500) || error.status === 503) try { localStorage.removeItem(storageKey); } catch {}
            throw error;
        }
        try { localStorage.removeItem(storageKey); } catch {}
        // the job is accepted, but its solver may have failed to start or a limit may hold it
        if (isRunning(job) || job.status === 'completed') showStatus('solverStatus', `${jobName(job)} has started.`, 'success');
        else if (job.status === 'queued') showStatus('solverStatus', `${jobName(job)} is waiting in the queue.`, 'success');
        else showStatus('solverStatus', `${jobName(job)}: ${jobState(job).text}${job.message ? `. ${job.message}` : ''}`, job.status === 'held' ? 'info' : 'error');
        await refresh();
        return job;
    }
    async function cancel(job) {
        if (isRunning(job) && !confirm(`Cancel ${jobName(job)}? The solver stops and the steps not yet solved are lost.`)) return;
        await request(url(`/${encodeURIComponent(job.jobId)}`), { method: 'DELETE' });
        await refresh();
    }
    async function queueAction(path, body) {
        const result = await post(path, body);
        await refresh();
        return result;
    }
    async function openResult(job) {
        const workspace = AppState.userId;
        await refreshResultsList({ throwOnError: true });
        if (workspace !== AppState.userId) return;
        const select = el('resultSelect'), folder = job.resultId.split('/')[1];
        const option = Array.from(select.options).find(o => o.value.split('/').pop() === folder);
        if (!option) throw Error('No field output is available for this job yet.');
        select.value = option.value; updateCustomSelectDisplay(option.value);
        if (!await switchTab('dashboard')) return;
        const { loadSelectedResult } = await import('../results/load-result.js');
        await loadSelectedResult();
    }

    // The list of results follows the jobs that end.
    async function syncResults(jobs, workspace) {
        const finished = jobs.filter(j => !isActive(j));
        const fingerprint = finished.map(j => `${j.jobId}:${j.status}:${j.finished}`).sort().join('|');
        if (fingerprint === resultsFingerprint) return;
        if (!finished.length) { resultsFingerprint = fingerprint; return; }
        try {
            await refreshResultsList({ throwOnError: true });
            if (workspace !== AppState.userId) return;
            resultsFingerprint = fingerprint;
            text('jobsResultNotice', '');
        } catch (error) { text('jobsResultNotice', `Results list refresh failed: ${error.message}. Retrying automatically.`); }
    }
    // The overview holds the first 50 active jobs only: read a longer queue in pages.
    async function allJobs(overview) {
        const finished = overview.jobs.filter(j => !isActive(j));
        if (overview.counts.active <= overview.jobs.length - finished.length) return overview.jobs;
        const active = new Map(); // a job that moves meanwhile may come twice
        for (let offset = 0; offset !== null;) {
            const page = await request(url('', `&view=active&offset=${offset}&limit=100`));
            for (const job of page.jobs) active.set(job.jobId, job);
            offset = page.nextOffset;
        }
        return [...active.values(), ...finished.filter(j => !active.has(j.jobId))];
    }
    function render() {
        const { jobs, counts } = state, now = Date.now() + state.clock;
        text('workspaceRun', summary(jobs, now));
        drawCards?.(jobs, now);
        const waiting = jobs.filter(isWaiting).length;
        text('jobsOverview', !counts.active ? 'No analysis is running or waiting.'
            : waiting ? `${waiting} waiting in the queue.` : 'The queue is empty.');
        for (const listener of listeners) listener(state);
    }
    async function refresh() {
        if (!AppState.userId) return;
        // a call during a poll asks once more after it: the poll may have been answered before the change
        if (busy) { again = true; return; }
        busy = true;
        try {
            do {
                again = false;
                const workspace = AppState.userId;
                if (user !== workspace) { user = workspace; resultsFingerprint = null; }
                const overview = await request(url('', '&view=overview'));
                if (workspace !== AppState.userId) return;
                const jobs = await allJobs(overview);
                if (workspace !== AppState.userId) return;
                state = { workspace, jobs, counts: overview.counts, slots: overview.slots, clock: overview.now ? Date.parse(overview.now) - Date.now() : 0 };
                text('jobsConnection', '');
                render();
                await syncResults(jobs, workspace);
            } while (again);
        } catch (error) {
            text('jobsConnection', `Disconnected: ${error.message}. Reconnecting…`);
            text('workspaceRun', 'Server not reachable');
        } finally { busy = false; }
    }
    async function poll() { await refresh(); if (!stopped) timer = setTimeout(poll, document.hidden ? 8000 : 1500); }
    function mount() {
        const onError = message => showStatus('solverStatus', message, 'error');
        drawCards = jobCards(el('runJobs'), { cancel, onError });
        void poll();
    }
    // listener(state) now, when there is one, and after every poll
    function subscribe(listener) { listeners.add(listener); if (state) listener(state); }
    window.addEventListener('pagehide', () => { stopped = true; clearTimeout(timer); });
    window.addEventListener('pageshow', event => { if (event.persisted) { stopped = false; void poll(); } });
    return { mount, submit, cancel, refresh, openResult, subscribe, request, post, queueAction, url };
})();
