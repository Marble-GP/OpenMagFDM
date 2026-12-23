// Byte-budgeted cache of decoded fields.
import { AppState, FIELD_CACHE_ARRAY_OVERHEAD_BYTES } from '../core/state.js';
import { updateExportFormatBadge } from './field-data.js';

export function estimateFieldDataBytes(value) {
    const seen = new Set();
    const stack = [value];
    let bytes = 0;

    while (stack.length > 0) {
        const current = stack.pop();
        if (current == null || seen.has(current)) continue;

        if (ArrayBuffer.isView(current)) {
            seen.add(current);
            bytes += FIELD_CACHE_ARRAY_OVERHEAD_BYTES + current.byteLength;
            continue;
        }
        if (current instanceof ArrayBuffer) {
            seen.add(current);
            bytes += FIELD_CACHE_ARRAY_OVERHEAD_BYTES + current.byteLength;
            continue;
        }
        if (!Array.isArray(current)) continue;

        seen.add(current);
        bytes += FIELD_CACHE_ARRAY_OVERHEAD_BYTES + current.length * 8;
        for (const item of current) {
            if (Array.isArray(item) || ArrayBuffer.isView(item) || item instanceof ArrayBuffer) {
                stack.push(item);
            }
        }
    }

    return Math.max(bytes, FIELD_CACHE_ARRAY_OVERHEAD_BYTES);
}

export function formatFieldCacheBytes(bytes) {
    if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MiB`;
    if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KiB`;
    return `${bytes} B`;
}

function retainPinnedFieldData(data, bytes) {
    let ref = AppState.fieldViewPinRefs.get(data);
    if (!ref) {
        ref = { bytes, count: 0 };
        AppState.fieldViewPinRefs.set(data, ref);
        AppState.fieldViewPinnedBytes += bytes;
    }
    ref.count++;
}

function releasePinnedFieldData(data) {
    const ref = AppState.fieldViewPinRefs.get(data);
    if (!ref) return;
    ref.count = Math.max(0, ref.count - 1);
    if (ref.count !== 0) return;
    AppState.fieldViewPinnedBytes = Math.max(
        0,
        AppState.fieldViewPinnedBytes - ref.bytes
    );
    AppState.fieldViewPinRefs.delete(data);
}

export function pinFieldDataForSignal(cacheKey, data, signal) {
    if (!signal || signal.aborted || data == null) return;
    let pin = AppState.fieldViewPins.get(signal);
    if (!pin) {
        pin = { fields: new Map() };
        AppState.fieldViewPins.set(signal, pin);
        signal.addEventListener('abort', () => {
            const current = AppState.fieldViewPins.get(signal);
            if (current !== pin) return;
            for (const field of pin.fields.values()) {
                releasePinnedFieldData(field.data);
            }
            pin.fields.clear();
            AppState.fieldViewPins.delete(signal);
        }, { once: true });
    }

    const existing = pin.fields.get(cacheKey);
    if (existing?.data === data) return;
    if (existing) {
        releasePinnedFieldData(existing.data);
    }
    const bytes = estimateFieldDataBytes(data);
    pin.fields.set(cacheKey, { data, bytes });
    retainPinnedFieldData(data, bytes);
}

export function evictFieldCacheEntry(cacheKey) {
    if (!Object.prototype.hasOwnProperty.call(AppState.dataCache, cacheKey)) return;
    AppState.dataCacheBytes = Math.max(
        0,
        AppState.dataCacheBytes - (AppState.dataCacheSizes[cacheKey] || 0)
    );
    delete AppState.dataCache[cacheKey];
    delete AppState.dataMeta[cacheKey];
    delete AppState.dataCacheSizes[cacheKey];
    AppState.dataCacheLru.delete(cacheKey);
}

export function getCachedFieldData(cacheKey) {
    if (!Object.prototype.hasOwnProperty.call(AppState.dataCache, cacheKey)) return undefined;
    const data = AppState.dataCache[cacheKey];
    AppState.dataCacheLru.delete(cacheKey);
    AppState.dataCacheLru.set(cacheKey, true);
    return data;
}

export function cacheFieldData(cacheKey, data, meta) {
    const sizeBytes = estimateFieldDataBytes(data);
    const budgetBytes = AppState.dataCacheBudgetBytes;

    if (Object.prototype.hasOwnProperty.call(AppState.dataCache, cacheKey)) {
        evictFieldCacheEntry(cacheKey);
    }
    if (sizeBytes > budgetBytes) {
        console.warn(
            `Field ${cacheKey} is ${formatFieldCacheBytes(sizeBytes)}, larger than the ` +
            `${formatFieldCacheBytes(budgetBytes)} cache budget; returning it without caching`
        );
        return false;
    }

    while (AppState.dataCacheBytes + sizeBytes > budgetBytes && AppState.dataCacheLru.size > 0) {
        const oldestKey = AppState.dataCacheLru.keys().next().value;
        evictFieldCacheEntry(oldestKey);
    }

    AppState.dataCache[cacheKey] = data;
    AppState.dataMeta[cacheKey] = meta;
    AppState.dataCacheSizes[cacheKey] = sizeBytes;
    AppState.dataCacheLru.set(cacheKey, true);
    AppState.dataCacheBytes += sizeBytes;
    return true;
}

export function cacheFieldPairAtomically(entries) {
    const pending = entries.filter(entry =>
        !Object.prototype.hasOwnProperty.call(AppState.dataCache, entry.cacheKey)
    ).map(entry => ({ ...entry, sizeBytes: estimateFieldDataBytes(entry.data) }));
    const pendingBytes = pending.reduce((sum, entry) => sum + entry.sizeBytes, 0);

    // Preload never evicts existing entries speculatively. Both decoded fields
    // are committed in one synchronous section only when the pair fits; a
    // failed/oversized pair therefore needs no rollback and cannot delete a
    // pre-existing Az or Mu entry.
    if (pending.some(entry => entry.sizeBytes > AppState.dataCacheBudgetBytes) ||
        AppState.dataCacheBytes + pendingBytes > AppState.dataCacheBudgetBytes) {
        return false;
    }

    for (const entry of pending) {
        AppState.dataCache[entry.cacheKey] = entry.data;
        AppState.dataMeta[entry.cacheKey] = entry.meta;
        AppState.dataCacheSizes[entry.cacheKey] = entry.sizeBytes;
        AppState.dataCacheLru.set(entry.cacheKey, true);
        AppState.dataCacheBytes += entry.sizeBytes;
    }
    for (const entry of entries) {
        AppState.dataCacheLru.delete(entry.cacheKey);
        AppState.dataCacheLru.set(entry.cacheKey, true);
    }
    AppState.lastFieldMeta = entries[entries.length - 1]?.meta || AppState.lastFieldMeta;
    updateExportFormatBadge();
    return entries.every(entry =>
        Object.prototype.hasOwnProperty.call(AppState.dataCache, entry.cacheKey)
    );
}

export function clearFieldDataCache(reason = '') {
    const previousBytes = AppState.dataCacheBytes;
    AppState.dataCache = {};
    AppState.dataMeta = {};
    AppState.dataCacheSizes = {};
    AppState.dataCacheLru.clear();
    AppState.dataCacheBytes = 0;
    AppState.lastFieldMeta = null;
    if (previousBytes > 0) {
        console.log(
            `Cleared ${formatFieldCacheBytes(previousBytes)} of field cache` +
            (reason ? ` (${reason})` : '')
        );
    }
}

export function invalidateFieldLoads(reason = '') {
    AppState.fieldLoadGeneration++;
    // Result changes invalidate dashboard/preload consumers, not the shared
    // physical payload itself. A File Manager preview may legitimately be
    // reading a different result at the same time. Shared requests are
    // cancelled by releaseSharedFieldPayload() only after their last consumer
    // has left.
    AppState.fieldPreloadController?.abort();
    AppState.fieldPreloadController = null;
    if (reason) console.log(`Invalidated field loads (${reason})`);
}
