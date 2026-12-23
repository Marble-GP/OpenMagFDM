// Cards of the running jobs, for the Jobs page and the run page. The cards of a list are kept from one
// update to the next, so that a button keeps the focus while the numbers change.
import { isRunning, jobActivity, jobName, jobState, jobTimes } from './job-format.js';

const node = (tag, className, text) => {
    const element = document.createElement(tag);
    if (className) element.className = className;
    if (text !== undefined) element.textContent = text;
    return element;
};
const setText = (element, value) => { if (element.textContent !== value) element.textContent = value; };

export function badge(job) {
    const element = node('span', 'job-badge'), { text, tone } = jobState(job);
    element.textContent = text;
    element.dataset.tone = tone;
    return element;
}

// A button that is disabled while its action runs. onError takes the message of a failed one.
export function actionButton(label, action, onError, className = 'btn-secondary') {
    const button = node('button', className, label);
    button.type = 'button';
    button.onclick = async () => {
        button.disabled = true;
        try { await action(); }
        catch (error) { onError(error.message); }
        finally { button.disabled = false; }
    };
    return button;
}

function createCard(job, { cancel, showLog, onError }) {
    const root = node('article', 'job-card'), head = node('div', 'job-card-head');
    const title = node('strong', 'job-card-title', jobName(job)), kind = node('span', 'job-card-kind');
    title.title = job.jobId;
    let shown = badge(job);
    head.append(title, kind, shown);
    const activity = node('p', 'job-card-activity'), warning = node('p', 'job-card-warning'), times = node('p', 'job-card-times');
    const bar = node('progress', 'job-card-bar');
    bar.max = 100;
    bar.setAttribute('aria-label', `Progress of ${jobName(job)}`);
    const actions = node('div', 'job-card-actions');
    if (showLog) actions.append(actionButton('Show log', () => showLog(job.jobId), onError));
    const stop = actionButton('Cancel', () => cancel(job), onError);
    actions.append(stop);
    root.append(head, activity, bar, warning, times, actions);
    return {
        root,
        update(next, now) {
            setText(kind, [next.dimension === 3 ? '3D' : '2D', next.meshOnly ? 'mesh only' : '', next.imageName || next.modelName || '', next.source && next.source !== 'WebUI' ? `by ${next.source}` : '']
                .filter(Boolean).join(' · '));
            const fresh = badge(next);
            if (fresh.textContent !== shown.textContent) { shown.replaceWith(fresh); shown = fresh; }
            setText(activity, jobActivity(next));
            // without a number of steps nothing says how far the solve is
            if (next.activity?.steps > 1) bar.value = next.progress; else bar.removeAttribute('value');
            const failed = next.activity?.notConverged || 0;
            warning.hidden = !failed;
            setText(warning, failed ? `${failed} step${failed === 1 ? '' : 's'} did not converge` : '');
            setText(times, [jobTimes(next, now), next.activity?.steps > 1 ? `${next.progress} %` : ''].filter(Boolean).join(' · '));
            stop.hidden = next.status === 'cancelling';
        },
    };
}

export function jobCards(container, options) {
    const cards = new Map();
    return (jobs, now) => {
        const running = jobs.filter(isRunning), ids = new Set(running.map(j => j.jobId));
        for (const [id, card] of cards) if (!ids.has(id)) { card.root.remove(); cards.delete(id); }
        for (const job of running) {
            if (!cards.has(job.jobId)) {
                const card = createCard(job, options);
                cards.set(job.jobId, card);
                container.append(card.root);
            }
            cards.get(job.jobId).update(job, now);
        }
    };
}
