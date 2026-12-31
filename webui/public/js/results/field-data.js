// Download and decode field data.
import { awaitWithAbortSignal, createAbortError } from '../core/abort.js';
import { recordMetric } from '../core/metrics.js';
import {
    AppState, FIELD_CACHE_ARRAY_OVERHEAD_BYTES, FIELD_UNKNOWN_DECODE_RESERVATION_BYTES,
    FIELD_WORKING_MEMORY_BUDGET_BYTES,
} from '../core/state.js';
import {
    cacheFieldData, estimateFieldDataBytes, evictFieldCacheEntry, formatFieldCacheBytes,
    getCachedFieldData, pinFieldDataForSignal,
} from './field-cache.js';

// Helper function to get current result path
export function getCurrentResultPath() {
    return AppState.resultsData.currentResult || '';
}

// Helper function to format step filename
function formatStepFilename(step) {
    return `step_${String(step).padStart(4, '0')}.csv`;
}

// Update the small diagnostic badge under the result selector with the
// export format used by the current run. Reads conditions.json's export
// block (written by the solver via exportConditionsJSON) for the "intended"
// format, then refines with dataMeta (what was actually served by the
// server) once any field has been fetched.
export function updateExportFormatBadge() {
    const el = document.getElementById('resultMetaBadge');
    if (!el) return;
    const cond = AppState.analysisConditions || {};
    const exp = cond.export || {};
    const fmt = exp.format || 'unknown';
    const prec = exp.precision || 'double';
    let line = `Fields stored as ${fmt}, ${prec} precision`;
    // If we've already loaded any field, append what the server actually
    // returned (useful when format=both — server picks tiff first).
    const last = AppState.lastFieldMeta;
    if (last?.format && (last.format !== fmt || last.precision !== prec)) line += `; read as ${last.format}, ${last.precision || 'unknown'} precision`;
    el.textContent = line;
}

// Decode a TIFF ArrayBuffer (single-channel float32/float64, NaN-aware) into
// a 2D JS array. NaN bit patterns become null so the existing
// _fillInactiveScalar() Gauss-Seidel filler treats them as gaps. Y-axis is
// reversed to match the legacy CSV path (image coords).
export function reserveFieldDecodeWorkspace(bytes, label = 'field decode') {
    const requested = Math.max(
        FIELD_UNKNOWN_DECODE_RESERVATION_BYTES,
        Math.ceil(Number(bytes) || 0)
    );
    AppState.fieldDecodeReservedBytes = Math.max(
        AppState.fieldDecodeReservedBytes,
        requested
    );

    // Keep one bounded decode workspace in addition to retained/staged field
    // arrays. Cache entries are safe to discard because renderers already hold
    // their own references while drawing.
    while (
        AppState.dataCacheLru.size > 0 &&
        AppState.dataCacheBytes +
            AppState.fieldPayloadStagingBytes +
            AppState.fieldViewPinnedBytes +
            AppState.fieldDecodeReservedBytes + (typeof FieldGPU === 'undefined' ? 0 : FieldGPU.residentBytes) + (AppState.fieldWorkerReservedBytes || 0) >
            FIELD_WORKING_MEMORY_BUDGET_BYTES
    ) {
        const oldestKey = AppState.dataCacheLru.keys().next().value;
        evictFieldCacheEntry(oldestKey);
    }

    const estimatedWorkingBytes =
        AppState.dataCacheBytes +
        AppState.fieldPayloadStagingBytes +
        AppState.fieldViewPinnedBytes +
        AppState.fieldDecodeReservedBytes + (typeof FieldGPU === 'undefined' ? 0 : FieldGPU.residentBytes) + (AppState.fieldWorkerReservedBytes || 0);
    if (estimatedWorkingBytes > FIELD_WORKING_MEMORY_BUDGET_BYTES) {
        const error = new Error(
            `${label} was stopped before allocating about ` +
            `${formatFieldCacheBytes(requested)} because active views and ` +
            `field data would exceed the ` +
            `${formatFieldCacheBytes(FIELD_WORKING_MEMORY_BUDGET_BYTES)} ` +
            'browser working-memory budget'
        );
        error.name = 'FieldMemoryBudgetError';
        error.code = 'FIELD_MEMORY_BUDGET';
        throw error;
    }
}

async function runSerializedFieldDecode(task, signal) {
    const previous = AppState.fieldDecodeTail;
    const turn = previous.catch(() => {}).then(async () => {
        if (signal?.aborted) throw createAbortError('Field decode cancelled');
        AppState.fieldDecodeReservedBytes = 0;
        reserveFieldDecodeWorkspace(
            FIELD_UNKNOWN_DECODE_RESERVATION_BYTES,
            'Field decode'
        );
        try {
            return await task();
        } finally {
            AppState.fieldDecodeReservedBytes = 0;
        }
    });
    // Keep the queue usable after either a decode failure or cancellation.
    AppState.fieldDecodeTail = turn.then(() => undefined, () => undefined);
    return await awaitWithAbortSignal(turn, signal, 'Field decode cancelled');
}

async function decodeTiffArrayBuffer(arrayBuffer, signal = null) {
    if (typeof GeoTIFF === 'undefined') {
        throw new Error('GeoTIFF library not loaded (expected at /lib/geotiff.js)');
    }
    if (signal?.aborted) throw createAbortError('TIFF decode cancelled');
    const tiff = await GeoTIFF.fromArrayBuffer(arrayBuffer);
    if (signal?.aborted) throw createAbortError('TIFF decode cancelled');
    const image = await tiff.getImage();
    if (signal?.aborted) throw createAbortError('TIFF decode cancelled');
    const width = image.getWidth();
    const height = image.getHeight();
    const bps = image.getBitsPerSample();
    const bytesPerSample = bps === 64 ? 8 : 4;
    // Account for the source ArrayBuffer, GeoTIFF/raster workspace and the
    // final JS row arrays. The multiplier deliberately leaves headroom for
    // decoder temporaries that are not directly observable from JavaScript.
    reserveFieldDecodeWorkspace(
        arrayBuffer.byteLength * 2 +
            width * height * (bytesPerSample + 24) +
            height * FIELD_CACHE_ARRAY_OVERHEAD_BYTES,
        'TIFF field decode'
    );
    const rasters = await image.readRasters();
    if (signal?.aborted) throw createAbortError('TIFF decode cancelled');
    const raster = rasters[0];
    const precision = bps === 64 ? 'double' : 'float';

    const data = new Array(height);
    for (let j = 0; j < height; j++) {
        if (j > 0 && j % 64 === 0) {
            // Yield to the browser so a superseding view can deliver its abort
            // event instead of waiting for the full row conversion.
            await new Promise(resolve => setTimeout(resolve, 0));
        }
        if (signal?.aborted) throw createAbortError('TIFF decode cancelled');
        const row = new Array(width);
        for (let i = 0; i < width; i++) {
            const v = raster[j * width + i];
            row[i] = Number.isNaN(v) ? null : v;
        }
        data[j] = row;
    }
    data.reverse();
    return { data, precision };
}

async function fetchDecodedFieldPayload(
    dataType,
    step,
    resultPath,
    signal,
    onDecoded = null
) {
    return await runSerializedFieldDecode(async () => {
        // the iron loss is one map for the whole run
        const file = dataType === 'IronLoss' ? 'IronLoss/density.csv' : `${dataType}/${formatStepFilename(step)}`;
        const fetchStarted = Date.now();
        const response = await fetch(
            `/api/load-field?result=${encodeURIComponent(resultPath)}&file=${file}`,
            { signal }
        );
        if (!response.ok) {
            throw new Error(`Failed to load ${dataType} data (HTTP ${response.status})`);
        }

        const contentLength = Math.max(
            0,
            Number(response.headers.get('Content-Length')) || 0
        );
        const contentType = (response.headers.get('Content-Type') || '').toLowerCase();
        if (contentType.startsWith('image/tiff')) {
            reserveFieldDecodeWorkspace(
                Math.max(
                    FIELD_UNKNOWN_DECODE_RESERVATION_BYTES,
                    contentLength * 8
                ),
                'TIFF response'
            );
            const arrayBuffer = await response.arrayBuffer();
            recordMetric('fetch',Date.now()-fetchStarted,{result:resultPath,field:dataType,step});
            const decodeStarted = Date.now();
            if (signal?.aborted) throw createAbortError('TIFF decode cancelled');
            const decoded = await decodeTiffArrayBuffer(arrayBuffer, signal);
            recordMetric('decode',Date.now()-decodeStarted,{result:resultPath,field:dataType,step});
            if (signal?.aborted) throw createAbortError('TIFF decode cancelled');
            const payload = {
                data: decoded.data,
                meta: { format: 'tiff', precision: decoded.precision },
            };
            onDecoded?.(payload);
            return payload;
        }

        reserveFieldDecodeWorkspace(
            Math.max(
                FIELD_UNKNOWN_DECODE_RESERVATION_BYTES,
                contentLength * 6
            ),
            'JSON field response'
        );
        const result = await response.json();
        if (signal?.aborted) throw createAbortError('JSON field decode cancelled');
        if (!result.success) {
            throw new Error(`Failed to parse ${dataType} data: ${result.error || 'unknown error'}`);
        }
        reserveFieldDecodeWorkspace(
            contentLength * 2 + estimateFieldDataBytes(result.data) * 2,
            'JSON field decode'
        );
        const payload = {
            data: result.data,
            meta: {
                format: result.format || 'csv',
                precision: result.precision || 'double',
            },
        };
        onDecoded?.(payload);
        return payload;
    }, signal);
}

function getSharedFieldPayloadEntry(dataType, step, resultPath) {
    const cacheKey = `${resultPath}:${dataType}:${step}`;
    const existing = AppState.fieldPayloadsInFlight.get(cacheKey);
    if (existing) return existing;

    const controller = new AbortController();
    const entry = {
        cacheKey,
        controller,
        consumers: 0,
        settled: false,
        stagingBytes: 0,
        promise: null,
    };
    entry.promise = (async () => {
        try {
            const payload = await fetchDecodedFieldPayload(
                dataType,
                step,
                resultPath,
                controller.signal,
                decodedPayload => {
                    if (controller.signal.aborted || entry.consumers === 0) return;
                    entry.stagingBytes = estimateFieldDataBytes(decodedPayload.data);
                    AppState.fieldPayloadStagingBytes += entry.stagingBytes;
                }
            );
            if (controller.signal.aborted) {
                throw createAbortError('Field payload invalidated');
            }
            return payload;
        } finally {
            entry.settled = true;
        }
    })();
    AppState.fieldPayloadsInFlight.set(cacheKey, entry);
    // A rejection may happen after every caller has cancelled its await.
    // Attach a handler here so abort-driven disposal never produces an
    // unhandled rejection.
    entry.promise.catch(() => {});
    return entry;
}

function releaseSharedFieldPayload(entry) {
    if (!entry) return;
    entry.consumers = Math.max(0, entry.consumers - 1);
    if (entry.consumers !== 0) return;

    if (AppState.fieldPayloadsInFlight.get(entry.cacheKey) === entry) {
        AppState.fieldPayloadsInFlight.delete(entry.cacheKey);
    }
    if (entry.stagingBytes > 0) {
        AppState.fieldPayloadStagingBytes = Math.max(
            0,
            AppState.fieldPayloadStagingBytes - entry.stagingBytes
        );
        entry.stagingBytes = 0;
    }
    // If the final consumer leaves before fetch/decode settles, no useful
    // owner remains. Abort the physical request as well as the caller await.
    if (!entry.settled && !entry.controller.signal.aborted) {
        entry.controller.abort();
    }
}

function markSharedFieldPayloadCached(entry) {
    if (!entry) return;
    // Keep staging bytes charged until the final lease is released. Another
    // consumer (for example File Preview) may still hold the same array after
    // the cache copy is evicted. Temporary double-accounting is intentional
    // and safer than hiding that live reference from the working-set budget.
    entry.cached = true;
}

export async function acquireSharedFieldPayload(
    dataType,
    step,
    resultPath,
    callerSignal = null
) {
    const entry = getSharedFieldPayloadEntry(dataType, step, resultPath);
    entry.consumers++;
    try {
        const payload = await awaitWithAbortSignal(
            entry.promise,
            callerSignal,
            'Field payload consumer superseded'
        );
        let released = false;
        return {
            payload,
            markCached() {
                markSharedFieldPayloadCached(entry);
            },
            release() {
                if (released) return;
                released = true;
                releaseSharedFieldPayload(entry);
            },
        };
    } catch (error) {
        releaseSharedFieldPayload(entry);
        throw error;
    }
}

export async function loadFieldDataForPreload(dataType, step, resultPath, callerSignal = null) {
    const generation = AppState.fieldLoadGeneration;
    const lease = await acquireSharedFieldPayload(
        dataType,
        step,
        resultPath,
        callerSignal
    );
    try {
        if (generation !== AppState.fieldLoadGeneration || getCurrentResultPath() !== resultPath) {
            throw createAbortError('Preload field decode invalidated');
        }
        return lease;
    } catch (error) {
        lease.release();
        throw error;
    }
}

// Helper function to load field data (CSV or TIFF) with caching.
// Server returns either application/json (CSV path, decoded server-side) or
// image/tiff (raw TIFF stream, decoded here via GeoTIFF). The cache key does
// not include format so a format=both run hits cache regardless of which
// branch served it last time.
export async function loadFieldData(dataType, step, providedResultPath = null, callerSignal = null) {
    const resultPath = providedResultPath || getCurrentResultPath();
    if (!resultPath) throw new Error('No result selected');
    if (callerSignal?.aborted) throw createAbortError('Field consumer superseded');
    const selectedResultAtStart = getCurrentResultPath();

    const cacheKey = `${resultPath}:${dataType}:${step}`;
    const cached = getCachedFieldData(cacheKey);
    if (cached !== undefined) {
        if (callerSignal?.aborted) throw createAbortError('Field consumer superseded');
        pinFieldDataForSignal(cacheKey, cached, callerSignal);
        console.log(`Cache hit: ${cacheKey}`);
        return cached;
    }

    const generation = AppState.fieldLoadGeneration;
    // Every actual caller owns a lease. Once all caller signals are aborted,
    // releaseSharedFieldPayload() aborts the physical fetch/decode instead of
    // allowing an invisible cache-populating request to run to completion.
    const lease = await acquireSharedFieldPayload(
        dataType,
        step,
        resultPath,
        callerSignal
    );
    try {
        const { data, meta } = lease.payload;
        const selectedResultChanged = getCurrentResultPath() !== selectedResultAtStart;
        const implicitResultIsStale = !providedResultPath && getCurrentResultPath() !== resultPath;
        if (callerSignal?.aborted ||
            generation !== AppState.fieldLoadGeneration ||
            selectedResultChanged ||
            implicitResultIsStale) {
            throw createAbortError('Field load invalidated');
        }

        const alreadyCached = getCachedFieldData(cacheKey);
        if (alreadyCached !== undefined) {
            pinFieldDataForSignal(cacheKey, alreadyCached, callerSignal);
            return alreadyCached;
        }

        AppState.lastFieldMeta = meta;
        if (cacheFieldData(cacheKey, data, meta)) {
            lease.markCached();
        }
        pinFieldDataForSignal(cacheKey, data, callerSignal);
        updateExportFormatBadge();
        return data;
    } finally {
        lease.release();
    }
}
