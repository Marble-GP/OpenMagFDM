// Coarsening mask of the FDM grid.
import { awaitWithAbortSignal, createAbortError } from '../core/abort.js';
import { FIELD_CACHE_ARRAY_OVERHEAD_BYTES } from '../core/state.js';
import { loadImage } from './image-tools.js';
import { plotGridCanvas } from './images.js';
import { formatFieldCacheBytes } from '../results/field-cache.js';
import {
    discardStaleRender, ensureDashboardRenderContext, isRenderContextCurrent, preparePlotlyContainer, showPlotMessage,
} from '../results/render-context.js';

// Shared utility: fetch a coarsening mask PNG and retain compact Uint8Array
// rows in analysis coordinates plus one compact image-coordinate overlay mask.
// Cached per resultPath:step — same mask is reused across Az/B/H renders in a single step
const COARSENING_MASK_CACHE_LIMIT = 4;

const COARSENING_MASK_CACHE_BUDGET_BYTES = 32 * 1024 * 1024;

const COARSENING_MASK_WORKING_BUDGET_BYTES = 128 * 1024 * 1024;

const _maskCache = new Map();

let _maskCacheBytes = 0;

function estimateCoarseningMaskBytes(result) {
    if (!result) return FIELD_CACHE_ARRAY_OVERHEAD_BYTES;
    let bytes = FIELD_CACHE_ARRAY_OVERHEAD_BYTES;
    if (result.imageMask instanceof Uint8Array) {
        bytes += FIELD_CACHE_ARRAY_OVERHEAD_BYTES + result.imageMask.byteLength;
    }
    if (Array.isArray(result.mask)) {
        bytes += FIELD_CACHE_ARRAY_OVERHEAD_BYTES +
            result.mask.length * FIELD_CACHE_ARRAY_OVERHEAD_BYTES;
        for (const row of result.mask) {
            bytes += row instanceof Uint8Array
                ? row.byteLength
                : FIELD_CACHE_ARRAY_OVERHEAD_BYTES;
        }
    }
    return bytes;
}

function removeCoarseningMaskEntry(cacheKey, entry) {
    if (_maskCache.get(cacheKey) !== entry) return false;
    _maskCache.delete(cacheKey);
    _maskCacheBytes = Math.max(0, _maskCacheBytes - (entry.sizeBytes || 0));
    entry.sizeBytes = 0;
    return true;
}

function touchCoarseningMaskEntry(cacheKey, entry) {
    if (_maskCache.get(cacheKey) !== entry) return;
    _maskCache.delete(cacheKey);
    _maskCache.set(cacheKey, entry);
}

function trimCoarseningMaskCache() {
    let settledCount = Array.from(_maskCache.values())
        .filter(entry => entry.settled).length;
    if (settledCount <= COARSENING_MASK_CACHE_LIMIT &&
        _maskCacheBytes <= COARSENING_MASK_CACHE_BUDGET_BYTES) return;

    for (const [cacheKey, entry] of _maskCache) {
        if (!entry.settled || entry.consumers > 0) continue;
        removeCoarseningMaskEntry(cacheKey, entry);
        settledCount--;
        if (settledCount <= COARSENING_MASK_CACHE_LIMIT &&
            _maskCacheBytes <= COARSENING_MASK_CACHE_BUDGET_BYTES) break;
    }
}

export function clearCoarseningMaskCache() {
    for (const [cacheKey, entry] of _maskCache) {
        entry.retain = false;
        if (entry.settled || entry.consumers === 0) {
            removeCoarseningMaskEntry(cacheKey, entry);
            if (!entry.settled) entry.controller.abort();
        }
    }
}

export async function getCoarseningMaskArray(resultPath, step, signal = null) {
    if (signal?.aborted) throw createAbortError('Coarsening mask load aborted');
    const cacheKey = `${resultPath}:${step}`;
    let entry = _maskCache.get(cacheKey);

    // Return cached result (including null = no coarsening).
    if (entry?.settled) {
        touchCoarseningMaskEntry(cacheKey, entry);
        return entry.result;
    }

    if (!entry) {
        const controller = new AbortController();
        entry = {
            cacheKey,
            controller,
            consumers: 0,
            settled: false,
            retain: true,
            result: null,
            sizeBytes: 0,
            promise: null,
        };
        entry.promise = (async () => {
            try {
                const result = await _fetchCoarseningMask(
                    resultPath,
                    step,
                    controller.signal
                );
                entry.result = result;
                entry.settled = true;
                entry.promise = null;
                entry.sizeBytes = estimateCoarseningMaskBytes(result);
                _maskCacheBytes += entry.sizeBytes;
                touchCoarseningMaskEntry(cacheKey, entry);
                trimCoarseningMaskCache();
                return result;
            } catch (error) {
                removeCoarseningMaskEntry(cacheKey, entry);
                throw error;
            }
        })();
        _maskCache.set(cacheKey, entry);
        entry.promise.catch(() => {});
    } else {
        // A new caller arriving after a cache clear makes this active entry
        // useful again without restarting the same physical image request.
        entry.retain = true;
    }

    entry.consumers++;
    const requestPromise = entry.promise;
    try {
        return await awaitWithAbortSignal(
            requestPromise,
            signal,
            'Coarsening mask consumer superseded'
        );
    } finally {
        entry.consumers = Math.max(0, entry.consumers - 1);
        if (entry.consumers === 0 && !entry.settled) {
            removeCoarseningMaskEntry(cacheKey, entry);
            entry.controller.abort();
        } else if (entry.consumers === 0 && entry.settled && !entry.retain) {
            removeCoarseningMaskEntry(cacheKey, entry);
        } else if (entry.consumers === 0 && entry.settled) {
            trimCoarseningMaskCache();
        }
    }
}

async function _fetchCoarseningMask(resultPath, step, signal = null) {
    const maskUrl = `/api/get-coarsening-mask?result=${encodeURIComponent(resultPath)}&step=${step}`;
    const img = await loadImage(maskUrl, signal);
    if (signal?.aborted) throw createAbortError('Coarsening mask load aborted');

    const rows = img.height;
    const cols = img.width;
    const cellCount = rows * cols;
    // Peak includes the canvas RGBA backing store, ImageData, compact
    // image-coordinate mask and compact analysis-coordinate mask.
    const estimatedWorkingBytes = cellCount * 14 +
        rows * FIELD_CACHE_ARRAY_OVERHEAD_BYTES;
    if (estimatedWorkingBytes > COARSENING_MASK_WORKING_BUDGET_BYTES) {
        const error = new Error(
            `Coarsening mask ${cols}x${rows} requires about ` +
            `${formatFieldCacheBytes(estimatedWorkingBytes)}, exceeding the ` +
            `${formatFieldCacheBytes(COARSENING_MASK_WORKING_BUDGET_BYTES)} ` +
            'mask working-memory budget'
        );
        error.name = 'FieldMemoryBudgetError';
        error.code = 'FIELD_MEMORY_BUDGET';
        throw error;
    }

    const canvas = document.createElement('canvas');
    canvas.width = cols;
    canvas.height = rows;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(img, 0, 0);
    const pixelData = ctx.getImageData(0, 0, cols, rows);
    const imageMask = new Uint8Array(cellCount);
    const mask = Array.from({ length: rows }, () => new Uint8Array(cols));
    let activeCount = 0;

    for (let j = 0; j < rows; j++) {
        if (j > 0 && j % 64 === 0) {
            await new Promise(resolve => setTimeout(resolve, 0));
        }
        if (signal?.aborted) throw createAbortError('Coarsening mask load aborted');
        for (let i = 0; i < cols; i++) {
            // Active=255, inactive=max 127 (255/skip). Threshold at 200 to avoid
            // grayscale PNG color-space conversion artifacts near 128.
            const cellIndex = j * cols + i;
            const isActive = pixelData.data[cellIndex * 4] > 200;
            imageMask[cellIndex] = isActive ? 255 : 0;
            // Store analysis coordinates directly, avoiding a second reverse
            // pass and the high overhead of JavaScript boolean arrays.
            mask[rows - 1 - j][i] = isActive ? 1 : 0;
            if (isActive) activeCount++;
        }
    }

    // Release the large RGBA canvas backing store before retaining the compact
    // masks in the LRU.
    canvas.width = 0;
    canvas.height = 0;
    img.removeAttribute?.('src');

    // All cells active means no coarsening
    if (activeCount === cellCount) return null;

    console.log(`Coarsening mask: ${activeCount}/${cellCount} active cells`);
    return { mask, imageMask, width: cols, height: rows };
}

export async function renderCoarseningMask(containerId, step, renderContext = null) {
    renderContext = ensureDashboardRenderContext(containerId, step, renderContext);
    const resultPath = renderContext.resultPath;
    if (!resultPath) throw new Error('No result selected');

    const container = document.getElementById(containerId);
    if (!container) return;

    try {
        // Load coarsening mask via shared utility
        const maskResult = await getCoarseningMaskArray(
            resultPath,
            step,
            renderContext.controller.signal
        ).catch(error => {
            if ((error && error.name === 'AbortError') ||
                error?.code === 'FIELD_MEMORY_BUDGET') throw error;
            return null;
        });
        if (!maskResult) throw new Error('Coarsening mask not available');

        const rows = maskResult.height;
        const cols = maskResult.width;

        // The input image, black where the mesh is coarsened
        const inputUrl = `/api/get-step-input-image?result=${encodeURIComponent(resultPath)}&step=${step}&t=${Date.now()}`;
        const inputImg = await loadImage(inputUrl, renderContext.controller.signal).catch(error => {
            if (error && error.name === 'AbortError') throw error;
            return null;
        });
        const canvas = document.createElement('canvas'), ctx = canvas.getContext('2d');
        canvas.width = cols;
        canvas.height = rows;
        const overInput = inputImg && inputImg.width === cols && inputImg.height === rows;
        if (overInput) ctx.drawImage(inputImg, 0, 0);
        const picture = ctx.getImageData(0, 0, cols, rows), pixels = picture.data;
        maskResult.imageMask.forEach((active, k) => {
            if (active <= 200) pixels[4 * k] = pixels[4 * k + 1] = pixels[4 * k + 2] = 0;
            else if (!overInput) pixels[4 * k] = pixels[4 * k + 1] = pixels[4 * k + 2] = 255;
            pixels[4 * k + 3] = 255;
        });
        ctx.putImageData(picture, 0, 0);

        preparePlotlyContainer(container, renderContext);
        await plotGridCanvas(container, canvas, renderContext, { title: 'Coarsening mask (black = coarsened)' });
    } catch (error) {
        if ((error && error.name === 'AbortError') || !isRenderContextCurrent(renderContext, container)) {
            discardStaleRender(container, renderContext);
            return;
        }
        console.error('Coarsening mask load error:', error);
        showPlotMessage(container, '<p class="plot-message">Coarsening mask not available<br><small>(Adaptive mesh may not be enabled for this result)</small></p>', renderContext);
    }
}
