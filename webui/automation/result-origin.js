'use strict';
// Where a result comes from: its configuration, when its analysis ended and the notes about it.
const fs = require('node:fs').promises, path = require('node:path');

// folder output_YYYYMMDD_HHMMSS of the versions before the job service, in local time
function timeInName(name) {
    const found = /^output_(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})(?:_|$)/.exec(name);
    if (!found) return null;
    const [year, month, day, hour, minute, second] = found.slice(1).map(Number);
    return new Date(year, month - 1, day, hour, minute, second);
}

/**
 * @param {string} folder - Result folder
 * @param {{finished?: string|null}} job - The job that made it, when it is known
 * @returns {Promise<{config: string|null, finished: string|null, description: string}>} finished: ISO time;
 *     description: the beginning of the notes
 */
async function resultOrigin(folder, job = {}) {
    const read = name => fs.readFile(path.join(folder, name), 'utf8').catch(() => '');
    const written = name => fs.stat(path.join(folder, name)).then(stat => stat.mtime, () => null);
    const [inputs, description] = await Promise.all([read('run-inputs.json'), read('description.txt')]);
    let config = null;
    try { config = JSON.parse(inputs).files.map(file => String(file?.id)).find(id => id.startsWith('configs/'))?.slice(8) ?? null; }
    catch { /* a result of an older version */ }
    const finished = job.finished ? new Date(job.finished)
        : timeInName(path.basename(folder)) ?? await written('fem_report.json') ?? await written('conditions.json') ?? await written('.');
    return { config, finished: finished?.toISOString() ?? null, description: description.trim().slice(0, 300) };
}
// The jobs by the path of their result (outputs/USER/FOLDER)
const jobsByResult = records => new Map((records || []).filter(job => job.resultPath).map(job => [job.resultPath, job]));

module.exports = { resultOrigin, jobsByResult };
