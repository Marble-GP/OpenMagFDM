// Jobs in words: their state, their progress and their times.
export const isActive = job => ['queued', 'held', 'preparing', 'running', 'cancelling'].includes(job.status);
export const isWaiting = job => ['queued', 'held'].includes(job.status);
export const isRunning = job => isActive(job) && !isWaiting(job);
export const jobName = job => job.configName || job.jobId.slice(0, 8);

const LABELS = {
    queued: 'Waiting', held: 'On hold', preparing: 'Starting', running: 'Running', cancelling: 'Cancelling',
    failed: 'Failed', cancelled: 'Cancelled', interrupted: 'Interrupted',
};
// {text, tone}: tone is ok, busy, warn, bad or idle
export function jobState(job) {
    if (job.status === 'completed') {
        if (job.warning) return { text: 'Not converged', tone: 'warn' };
        // a mesh-only run solves nothing: complete, but neither converged nor warned about
        return { text: job.converged ? 'Completed' : 'Completed, no fields', tone: 'ok' };
    }
    const tone = job.status === 'failed' ? 'bad' : job.status === 'interrupted' ? 'warn' : isRunning(job) ? 'busy' : 'idle';
    return { text: LABELS[job.status] || job.status, tone };
}

export function duration(milliseconds) {
    if (milliseconds < 1000) return 'under 1 s';
    const seconds = Math.round(milliseconds / 1000);
    if (seconds < 60) return `${seconds} s`;
    const minutes = Math.floor(seconds / 60);
    return minutes < 60 ? `${minutes} min ${seconds % 60} s` : `${Math.floor(minutes / 60)} h ${minutes % 60} min`;
}

const short = value => value === 0 ? '0' : Math.abs(value) < 1e-2 || Math.abs(value) >= 1e4 ? value.toExponential(1) : String(Number(value.toPrecision(3)));

// What the solver of a running job is doing, or ''.
export function jobActivity(job) {
    if (job.status === 'cancelling') return 'Stopping the solver';
    const a = job.activity;
    if (!a) return job.status === 'preparing' ? 'Preparing the inputs' : '';
    const parts = [];
    if (a.phase !== 'Solving') parts.push(a.phase);
    if (a.parallel) parts.push(`${a.stepsDone} of ${a.steps} steps done, ${a.parallel} at a time`);
    else if (a.steps > 1 && a.step) parts.push(`Step ${a.step} of ${a.steps}`);
    else if (a.phase === 'Solving') parts.push('Solving');
    if (a.iteration !== null) parts.push(`iteration ${a.iteration}${a.residual === null ? '' : `, residual ${short(a.residual)}`}`);
    if (a.torque !== null) parts.push(`last torque ${short(a.torque)} N·m`);
    return parts.join(', ');
}

// now: the server's clock [ms]
export function jobTimes(job, now) {
    if (!job.started) return '';
    const elapsed = `${duration(now - Date.parse(job.started))} elapsed`;
    const left = job.activity?.remainingSeconds;
    return left === null || left === undefined ? elapsed : `${elapsed}, about ${duration(Math.max(1, left) * 1000)} left`;
}

// One line for the header of every page, '' when nothing runs or waits.
export function summary(jobs, now) {
    const running = jobs.filter(isRunning), waiting = jobs.filter(isWaiting), parts = [];
    if (running.length) {
        const job = running[0], a = job.activity;
        const step = a?.steps > 1 ? `, ${a.parallel ? `${a.stepsDone} of ${a.steps} steps` : `step ${a.step ?? 1} of ${a.steps}`}` : '';
        parts.push(`Running ${jobName(job)}${step}${job.started ? `, ${duration(now - Date.parse(job.started))}` : ''}`);
        if (running.length > 1) parts.push(`${running.length - 1} more running`);
    }
    const held = waiting.filter(j => j.status === 'held').length;
    if (waiting.length > held) parts.push(`${waiting.length - held} waiting`);
    if (held) parts.push(`${held} on hold`);
    return parts.join(', ');
}
