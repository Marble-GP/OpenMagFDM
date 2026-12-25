// Colour quantization of noisy images.
import { AppState } from '../core/state.js';
import { showStatus } from '../core/ui.js';
import { detectColors } from './detect-colors.js';
import { refreshImageList } from './image-list.js';
import { attachZoomPan } from './image-viewer.js';
import { loadSelectedImage } from './images.js';

// Uniform-colour quantization filter modal (Phase 5c.2)
// Triggered from the warning banner on Detect Colors modal (or any other
// caller that knows there's a loaded image). Live preview is generated
// server-side via /api/preprocess-filter/quantize?preview=true with a
// 350 ms debounce on slider changes; Apply persists a non-preview output
// and swaps it in as the loaded image.
AppState.quantizeFilter = {
    sourceFilename: null,
    previewFilename: null,
    busy: false,
    debounceTimer: null,
    lastResult: null,
    closing: false,
};

export async function openQuantizeFilterModal() {
    const qf = AppState.quantizeFilter;
    if (!AppState.uploadedImageFilename) {
        showStatus('solverStatus', 'No image selected', 'error');
        return;
    }
    qf.sourceFilename = AppState.uploadedImageFilename;
    qf.previewFilename = null;
    qf.lastResult = null;
    qf.closing = false;

    const modal = document.getElementById('quantizeFilterModal');
    modal.style.display = 'flex';

    // Attach zoom/pan once and show the whole image.
    const zp = attachZoomPan(
        document.getElementById('qfilterPreviewContainer'),
        document.getElementById('qfilterZoomStage'),
        { indicatorEl: document.getElementById('qfilterZoomIndicator'), fitEl: document.getElementById('qfilterPreviewImg') }
    );
    if (zp) zp.reset();

    // Initialise preview to source so the user sees the un-filtered image
    // before the first server round-trip lands.
    document.getElementById('qfilterPreviewImg').src =
        `/uploads/${AppState.userId}/${qf.sourceFilename}?t=${Date.now()}`;
    document.getElementById('qfilterStatus').textContent = '';
    document.getElementById('qfilterFooterNote').textContent =
        `From ${qf.sourceFilename}`;
    bindQuantizeFilterControls();

    // Fire an initial preview render with the default slider values.
    scheduleQuantizePreview(50);
}

export function closeQuantizeFilterModal() {
    const qf = AppState.quantizeFilter;
    qf.closing = true;
    if (qf.debounceTimer) { clearTimeout(qf.debounceTimer); qf.debounceTimer = null; }
    document.getElementById('quantizeFilterModal').style.display = 'none';
    document.getElementById('qfilterPreviewImg').src = '';
}

// Wire range<->number pairs and slider->preview debounce. Idempotent.
function bindQuantizeFilterControls() {
    const pairs = [
        ['qfilterThresholdRange', 'qfilterThreshold'],
        ['qfilterNRange',         'qfilterN'],
        ['qfilterMinDistRange',   'qfilterMinDist'],
        ['qfilterDespeckleRange', 'qfilterDespeckle'],
        ['qfilterMinIslandRange', 'qfilterMinIsland'],
        ['qfilterBilSpaceRange',  'qfilterBilSpace'],
        ['qfilterBilColorRange',  'qfilterBilColor'],
    ];
    for (const [rangeId, numId] of pairs) {
        const r = document.getElementById(rangeId);
        const n = document.getElementById(numId);
        if (r._qfBound) continue;
        r.addEventListener('input', () => {
            n.value = r.value;
            scheduleQuantizePreview();
        });
        n.addEventListener('input', () => {
            const v = Number(n.value);
            if (Number.isFinite(v)) r.value = v;
            scheduleQuantizePreview();
        });
        r._qfBound = true;
    }
}

function scheduleQuantizePreview(delayMs = 350) {
    const qf = AppState.quantizeFilter;
    if (qf.debounceTimer) clearTimeout(qf.debounceTimer);
    qf.debounceTimer = setTimeout(() => runQuantizePreview(), delayMs);
}

async function runQuantizePreview() {
    const qf = AppState.quantizeFilter;
    if (qf.busy || qf.closing || !qf.sourceFilename) return;
    qf.busy = true;
    const loading = document.getElementById('qfilterLoading');
    const status = document.getElementById('qfilterStatus');
    loading.classList.add('active');
    status.textContent = 'Generating preview…';

    const params = currentQuantizeParams();
    try {
        const res = await fetch('/api/preprocess-filter/quantize', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                userId: AppState.userId,
                filename: qf.sourceFilename,
                rareThreshold: params.rareThreshold,
                nTargets: params.nTargets,
                minTargetDist: params.minTargetDist,
                despeckleRadius: params.despeckleRadius,
                minIslandSize:   params.minIslandSize,
                bilateralSigmaSpatial: params.bilateralSigmaSpatial,
                bilateralSigmaColor:   params.bilateralSigmaColor,
                preview: true,
            }),
        }).then(r => r.json());
        if (!res.success) throw new Error(res.error || 'preview failed');
        qf.previewFilename = res.filename;
        qf.lastResult = res;
        const img = document.getElementById('qfilterPreviewImg');
        // Bust the cache: the preview file is overwritten on each request
        // so we have to force the browser to re-fetch the same URL.
        img.src = `${res.path}?t=${Date.now()}`;
        renderQuantizeTargetChips(res.targets || []);
        document.getElementById('qfilterTargetCount').textContent =
            `${res.n_targets_used}, from ${res.unique_colors_in.toLocaleString()} in the image`;
        status.textContent = '';
    } catch (err) {
        status.textContent = `Error: ${err.message}`;
    } finally {
        qf.busy = false;
        loading.classList.remove('active');
    }
}

function currentQuantizeParams() {
    return {
        rareThreshold:         Math.max(0, Number(document.getElementById('qfilterThreshold').value || 0)) / 100,
        nTargets:              Math.max(1, Number(document.getElementById('qfilterN').value || 8)),
        minTargetDist:         Math.max(0, Number(document.getElementById('qfilterMinDist').value || 30)),
        despeckleRadius:       Math.max(0, Math.min(10, Math.floor(Number(document.getElementById('qfilterDespeckle').value || 1)))),
        minIslandSize:         Math.max(0, Math.min(200, Math.floor(Number(document.getElementById('qfilterMinIsland').value || 0)))),
        bilateralSigmaSpatial: Math.max(0, Number(document.getElementById('qfilterBilSpace').value || 0)),
        bilateralSigmaColor:   Math.max(1, Number(document.getElementById('qfilterBilColor').value || 20)),
    };
}

function renderQuantizeTargetChips(targets) {
    const host = document.getElementById('qfilterTargetChips');
    host.innerHTML = '';
    targets.forEach(t => {
        const [r, g, b] = t.rgb;
        const hex = '#' + [r, g, b].map(v => v.toString(16).padStart(2, '0')).join('');
        const chip = document.createElement('span');
        chip.className = 'qfilter-chip';
        chip.innerHTML = `
            <span class="qfilter-chip-swatch" style="background:${hex}"></span>
            <span>${hex}</span>
            <span class="quiet">${(t.ratio * 100).toFixed(2)} %</span>`;
        host.appendChild(chip);
    });
}

export async function applyQuantizeFilter() {
    const qf = AppState.quantizeFilter;
    if (qf.busy || !qf.sourceFilename) return;
    qf.busy = true;
    const status = document.getElementById('qfilterStatus');
    const applyBtn = document.getElementById('qfilterApplyBtn');
    applyBtn.disabled = true;
    status.textContent = 'Generating and saving image…';
    const params = currentQuantizeParams();
    try {
        const res = await fetch('/api/preprocess-filter/quantize', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                userId: AppState.userId,
                filename: qf.sourceFilename,
                rareThreshold: params.rareThreshold,
                nTargets: params.nTargets,
                minTargetDist: params.minTargetDist,
                despeckleRadius: params.despeckleRadius,
                minIslandSize:   params.minIslandSize,
                bilateralSigmaSpatial: params.bilateralSigmaSpatial,
                bilateralSigmaColor:   params.bilateralSigmaColor,
                preview: false,
            }),
        }).then(r => r.json());
        if (!res.success) throw new Error(res.error || 'apply failed');

        // Swap the new filtered image in as the loaded image and re-render
        // the YAML/material flows that depend on it.
        AppState.uploadedImageFilename = res.filename;
        await refreshImageList();
        const sel = document.getElementById('imageSelect');
        if (sel) sel.value = res.filename;
        await loadSelectedImage();

        showStatus('solverStatus',
            `The cleaned image ${res.filename} has ${res.n_targets_used} colours and is now the input image.`,
            'success');
        closeQuantizeFilterModal();
        // If the Detect Colors modal is still open, rerun it so the user
        // sees the new "noise" count drop to ~the materials count.
        const dm = document.getElementById('detectColorsModal');
        if (dm && dm.style.display === 'flex') {
            await detectColors();
        }
    } catch (err) {
        status.textContent = `Error: ${err.message}`;
    } finally {
        qf.busy = false;
        applyBtn.disabled = false;
    }
}

// Helper for runAutoTune(): set both the range and the number input of
// a slider pair to the same value (without triggering the input event
// 5 times in a row, which would re-fire the preview debounce).
function setQuantizeSlider(numId, rangeId, value) {
    const num = document.getElementById(numId);
    const rng = document.getElementById(rangeId);
    if (num) num.value = value;
    if (rng) rng.value = value;
}

export async function runAutoTune() {
    const qf = AppState.quantizeFilter;
    if (qf.busy || !qf.sourceFilename) return;
    qf.busy = true;
    const status   = document.getElementById('qfilterStatus');
    const tuneBtn  = document.getElementById('qfilterAutoTuneBtn');
    const applyBtn = document.getElementById('qfilterApplyBtn');
    tuneBtn.disabled = true;
    applyBtn.disabled = true;
    status.textContent = 'Optimising (this may take a few seconds)…';

    // Start the search from the user's current slider values so they can
    // pre-seed the optimiser. N and rareThreshold are held fixed by the
    // backend (they define "what counts as a material" -- a user
    // decision -- so optimising them tends to drive the output toward
    // the dominant background colour).
    const cur = currentQuantizeParams();
    const seed = [
        cur.minTargetDist,
        cur.despeckleRadius,
        cur.bilateralSigmaSpatial,
        cur.bilateralSigmaColor,
        cur.minIslandSize,
    ];

    try {
        const res = await fetch('/api/preprocess-filter/auto-tune', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                userId: AppState.userId,
                filename: qf.sourceFilename,
                nTargets:      cur.nTargets,
                rareThreshold: cur.rareThreshold,
                maxEvals:      60,
                subsampleSize: 256,
                initial:       seed,
            }),
        }).then(r => r.json());
        if (!res.success) throw new Error(res.error || 'auto-tune failed');

        const p = res.params;
        setQuantizeSlider('qfilterMinDist',   'qfilterMinDistRange',   Math.round(p.minTargetDist));
        setQuantizeSlider('qfilterDespeckle', 'qfilterDespeckleRange', p.despeckleRadius);
        setQuantizeSlider('qfilterMinIsland', 'qfilterMinIslandRange', p.minIslandSize);
        setQuantizeSlider('qfilterBilSpace',  'qfilterBilSpaceRange',  p.bilateralSigmaSpatial.toFixed(1));
        setQuantizeSlider('qfilterBilColor',  'qfilterBilColorRange',  Math.round(p.bilateralSigmaColor));

        const before = res.score_initial;
        const after  = res.score_final;
        const pct = before > 0 ? Math.round(100 * (1 - after / before)) : 0;
        status.textContent =
            `Auto-tune: scattered noise ${(before * 100).toFixed(2)}% → ${(after * 100).toFixed(2)}% ` +
            `(${pct}% reduction, ${res.evals} evals, ${res.elapsed_ms} ms, subsample ${res.subsample_w}×${res.subsample_h}).`;
        // Re-render the preview at full resolution with the new params.
        scheduleQuantizePreview(50);
    } catch (err) {
        status.textContent = `Auto-tune error: ${err.message}`;
    } finally {
        qf.busy = false;
        tuneBtn.disabled = false;
        applyBtn.disabled = false;
    }
}
