// Timing records of the field pipeline; the Results page exports them as CSV.
export const metricRecords = [];

export function recordMetric(stage, ms, details = {}) {
    metricRecords.push({ at: new Date().toISOString(), stage, ms, ...details });
    if (metricRecords.length > 4000) metricRecords.shift();
}
