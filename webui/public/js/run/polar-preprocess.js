// Polar preprocessing: sector image from a full-turn or Cartesian drawing.
import { loadConfig, refreshConfigList } from '../config/documents.js';
import { AppState } from '../core/state.js';
import { showStatus } from '../core/ui.js';
import { switchTab } from '../router.js';
import { refreshImageList } from './image-list.js';
import { attachZoomPan } from './image-viewer.js';
import { loadSelectedImage } from './images.js';
import { buildCartesianYamlBlock, buildPolarYamlBlock } from './yaml-templates.js';

// Polar Preprocess Modal (v1.5) — Phase 5c (skeleton)
// Phase 5c implements: state holder, open/close, read-only overlay drawn
// from the auto-detect response, numeric input one-way sync (state -> input,
// no edit handling yet), color chip list with non-functional dropdowns.
// Phase 5d adds mouse/wheel/key editing + backend color_groups; Phase 5e
// adds preview + save & insert. Keep this section self-contained.

AppState.polarPreprocess = {
    sourceFilename: null,
    imageNaturalWidth: 0,
    imageNaturalHeight: 0,
    detection: null,
    current: {
        center_x: 0, center_y: 0,
        // r_inner_px is the *warp* inner radius. Defaults to 0 so the
        // polar warp covers the entire machine; the detected air gap is
        // tracked separately in air_gap_px and shown only as a yellow
        // dashed visual marker (the user can copy it to r_inner via the
        // dropdown button if they want to cut the inside off).
        r_inner_px: 0, r_outer_px: 0,
        air_gap_px: 0,
        // Phase D.3: user-adjustable offset on top of the dropdown-selected
        // dip radius. The yellow dashed marker is rendered at
        // (air_gap_px + air_gap_offset_px). Reset to 0 on dropdown change
        // or re-detect. Can be negative.
        air_gap_offset_px: 0,
        // Phase D.3: when true and save_as === 'polar', Insert YAML emits
        // a transient.slides: skeleton anchored at the effective air gap.
        // Default ON (user request): the emission is still gated on an
        // air-gap marker actually existing, so it is a no-op without one.
        air_gap_as_slide: true,
        air_gap_slide_side: 'inside',      // 'inside' | 'outside'
        air_gap_slide_pixels_per_step: 1,
        theta_start: 0, theta_end: 2 * Math.PI,
        is_sector: false,
        nr: 0, ntheta: 0,
        snap_ntheta: true,
        r_orientation: 'horizontal',
        r_outer_physical: 1.0,
        save_as: 'polar',
    },
    lastPreview: { filename: null, path: null, polar_domain: null, width: 0, height: 0 },
    lastSaved:   null,  // Set by Save image; { filename, path, polar_domain, width, height }
    isDirty: false,
    isWarping: false,
    isDetecting: false,
    _debounceTimer: null,
    _activeDrag: null,
    _rafScheduled: false,
};

function resetPolarPreprocessState() {
    const pp = AppState.polarPreprocess;
    pp.sourceFilename = null;
    pp.imageNaturalWidth = 0;
    pp.imageNaturalHeight = 0;
    pp.detection = null;
    Object.assign(pp.current, {
        center_x: 0, center_y: 0,
        r_inner_px: 0, r_outer_px: 0,
        air_gap_px: 0,
        air_gap_offset_px: 0,
        air_gap_as_slide: true,   // default ON (no-op until a gap marker exists)
        air_gap_slide_side: 'inside',
        air_gap_slide_pixels_per_step: 1,
        theta_start: 0, theta_end: 2 * Math.PI,
        is_sector: false,
        nr: 0, ntheta: 0,
        snap_ntheta: true,
        r_orientation: 'horizontal',
        r_outer_physical: 1.0,
        save_as: 'polar',
    });
    pp.lastPreview = { filename: null, path: null, polar_domain: null, width: 0, height: 0 };
    pp.lastSaved = null;
    pp.isDirty = false;
    pp.isWarping = false;
    pp.isDetecting = false;
    if (pp._debounceTimer) { clearTimeout(pp._debounceTimer); pp._debounceTimer = null; }
    pp._activeDrag = null;
    pp._rafScheduled = false;
}

export async function openPolarPreprocessModal() {
    const modal = document.getElementById('polarPreprocessModal');
    if (modal.style.display === 'flex') return;
    if (!AppState.uploadedImageFilename) {
        showStatus('solverStatus', 'Please upload or select an image first', 'error');
        return;
    }
    resetPolarPreprocessState();
    const pp = AppState.polarPreprocess;
    pp.sourceFilename = AppState.uploadedImageFilename;

    // Show modal first so user sees instant feedback
    modal.style.display = 'flex';
    setPolarLoading(true, 'Loading image…');

    // Wire up wheel-zoom / middle-drag-pan / dbl-click-reset on the preview
    // (idempotent: attachZoomPan returns the existing handle if already set).
    // Phase D.1: re-render the SVG overlay whenever the zoom changes so
    // handle dots / dashed circles stay roughly constant-on-screen instead
    // of inflating into pixel blobs at 5-10x zoom.
    const zp = attachZoomPan(
        document.getElementById('polarPreviewContainer'),
        document.getElementById('polarZoomStage'),
        {
            indicatorEl: document.getElementById('polarZoomIndicator'),
            onScaleChange: () => renderPolarOverlay(),
        }
    );
    if (zp) zp.reset();
    // Reset the view to the Source tab on every open, since the warp
    // output is regenerated for the freshly-loaded image.
    switchPolarView('source');
    // Interactivity wiring (Phase 5d.1 / 5f). All idempotent.
    bindPolarInputs();
    bindPolarAirGapTuneInputs();
    attachPolarSvgDrag();
    attachPolarKeyboard();
    attachPolarEscKey();

    try {
        await loadPolarSourceImage();
        const detectRes = await fetch('/api/preprocess-polar/detect', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                userId: AppState.userId,
                filename: pp.sourceFilename,
            }),
        }).then(r => r.json());
        if (!detectRes.success) {
            throw new Error(detectRes.error || 'detect failed');
        }
        pp.detection = detectRes;

        applyDetectionToCurrent(pp.detection);
        renderPolarStatusSummary();
        renderPolarOverlay();
        syncPolarInputsFromState();
        renderPolarDipDropdown();
        // Phase 5f.2: fire an initial warp so the "Warp output" tab has
        // something to show without the user having to wait for the 1.5 s
        // dirty debounce. Best-effort -- failures fall through silently.
        triggerPolarPreviewWarp();
    } catch (err) {
        showStatus('solverStatus', `Polar detect failed: ${err.message}`, 'error');
        renderPolarStatusSummary(err.message);
    } finally {
        setPolarLoading(false);
    }
}

// AA-noise probe + warning + filter-button toggle. Runs on every image
// upload / load via /api/preprocess-filter/quick-stats (lightweight: just
// counts distinct RGB values, no AA blend classification). If the count
// exceeds the noisy threshold an inline banner appears in the Input
// Image panel, independent of any other modal so the user sees it the
// moment they pick the image. The "Apply Color Uniformization Filter"
// button is exposed regardless so the user can also pre-emptively run
// the filter on borderline images.
export async function checkInputImageNoise(filename) {
    const banner = document.getElementById('inputImageNoiseBanner');
    const detail = document.getElementById('inputImageNoiseBannerDetail');
    const filterBtn = document.getElementById('quantizeFilterBtn');
    if (!banner || !filterBtn) return;
    banner.style.display = 'none';
    filterBtn.style.display = 'none';
    if (!filename) return;
    try {
        const res = await fetch('/api/preprocess-filter/quick-stats', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ userId: AppState.userId, filename }),
        }).then(r => r.json());
        if (!res.success) return;
        filterBtn.style.display = 'block';
        if (res.looks_noisy) {
            if (detail) {
                detail.textContent =
                    ` (Unique color count: ${Number(res.unique_colors).toLocaleString()}).`;
            }
            banner.style.display = 'flex';
        }
    } catch (err) {
        // Best-effort: stay silent on failure (the rest of the app still
        // works without the noise banner).
        console.warn('quick-stats failed:', err);
    }
}

export function closePolarPreprocessModal(saved = false) {
    const pp = AppState.polarPreprocess;
    // The "dirty" guard now means "user has been editing geometry but
    // hasn't saved a permanent warp file" -- the preview file is
    // disposable. We keep the confirmation only when there's actually
    // unsaved geometry work (isDirty AND we never produced a saved
    // image). After Save image the user can close freely.
    if (!saved && pp.isDirty && !(pp.lastSaved && pp.lastSaved.filename)) {
        if (!confirm('There are unsaved changes. Close anyway?')) return;
    }
    if (pp._debounceTimer) { clearTimeout(pp._debounceTimer); pp._debounceTimer = null; }
    document.getElementById('polarPreprocessModal').style.display = 'none';
    // Release image src so we don't keep the bitmap in memory
    const img = document.getElementById('polarSourceImg');
    if (img) img.src = '';
    const warpImg = document.getElementById('polarWarpImg');
    if (warpImg) warpImg.src = '';
    const svg = document.getElementById('polarOverlay');
    if (svg) svg.innerHTML = '';
    // Best-effort cleanup of the deterministic warp preview file (named
    // from the source filename, e.g. motor.__warp_preview__.png). Fire-
    // and-forget; failure (permissions, race with another session) is
    // non-fatal because the file is overwritten on every future open
    // and `enforceImageLimit` will eventually evict it anyway.
    if (pp.sourceFilename) {
        fetch('/api/preprocess-polar/cleanup-preview', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ userId: AppState.userId, filename: pp.sourceFilename }),
        }).catch(() => {});
    }
    // Reset the lastSaved / lastPreview tracking so the next open starts
    // clean. (resetPolarPreprocessState() will also do this when the
    // modal reopens.)
    pp.lastPreview = { filename: null, path: null, polar_domain: null, width: 0, height: 0 };
    pp.lastSaved   = null;
}

function setPolarLoading(on, msg) {
    const overlay = document.getElementById('polarPreviewLoading');
    if (!overlay) return;
    overlay.textContent = msg || 'Loading…';
    overlay.classList.toggle('active', !!on);
}

async function loadPolarSourceImage() {
    const pp = AppState.polarPreprocess;
    const img = document.getElementById('polarSourceImg');
    return new Promise((resolve, reject) => {
        img.onload = () => {
            pp.imageNaturalWidth = img.naturalWidth;
            pp.imageNaturalHeight = img.naturalHeight;
            const svg = document.getElementById('polarOverlay');
            svg.setAttribute('viewBox', `0 0 ${img.naturalWidth} ${img.naturalHeight}`);
            resolve();
        };
        img.onerror = () => reject(new Error('image load failed'));
        img.src = `/uploads/${AppState.userId}/${pp.sourceFilename}`;
    });
}

// Pull center / radii / theta / nr / ntheta initial values from the detect
// response into the editable state object.
function applyDetectionToCurrent(detection) {
    const cur = AppState.polarPreprocess.current;
    cur.center_x = detection.center_x;
    cur.center_y = detection.center_y;
    // Phase 5f.2: the backend's r_inner_px is the *air-gap dip* and that's
    // a visual marker, not the start of the polar warp. Warping the whole
    // machine means r_inner = 0; the rotor (or inner stator) is then
    // preserved in the warp output. The user can still copy the air-gap
    // marker into r_inner explicitly via the dip dropdown's "use as
    // r_inner" button.
    cur.r_inner_px = 0;
    cur.air_gap_px = (detection.r_inner_px && detection.r_inner_px > 0)
        ? detection.r_inner_px : 0;
    // Phase D.3: a re-detect invalidates any prior offset / side choice.
    // The slide checkbox itself returns to its default (ON).
    cur.air_gap_offset_px = 0;
    cur.air_gap_as_slide = true;
    cur.air_gap_slide_side = 'inside';
    cur.r_outer_px = detection.r_outer_px;
    cur.theta_start = detection.theta_start;
    cur.theta_end = detection.theta_end;
    cur.is_sector = !detection.is_full_circle;
    const per = detection.periodicity || {};
    if (per.recommended_ntheta && per.recommended_ntheta > 1) {
        cur.ntheta = per.recommended_ntheta;
    } else {
        cur.ntheta = Math.max(2, Math.round(2 * Math.PI * detection.r_outer_px));
    }
    // nr covers the entire radial extent (r=0 to r_outer) since we no
    // longer cut at the air gap.
    cur.nr = Math.max(2, detection.r_outer_px);
}

// Phase D.3: yellow-dashed marker radius is the detected dip plus the
// user's offset; clamped at >= 0. Reused by the overlay, the slide-region
// emission in buildPolarYamlBlock, and the airgap-handle drag math.
export function airGapEffectiveR() {
    const cur = AppState.polarPreprocess.current;
    return Math.max(0, (cur.air_gap_px || 0) + (cur.air_gap_offset_px || 0));
}

function renderPolarStatusSummary(errMsg) {
    const el = document.getElementById('polarStatusSummary');
    if (errMsg) {
        el.textContent = `Detection error: ${errMsg}`;
        return;
    }
    const det = AppState.polarPreprocess.detection;
    if (!det) { el.textContent = '—'; return; }
    const per = det.periodicity || {};
    const gray = per.grayscale || {};
    const rgb = per.rgb || {};
    const lines = [];
    lines.push(`shape: ${det.shape}  center: (${det.center_x}, ${det.center_y})  r=[${det.r_inner_px}, ${det.r_outer_px}]`);
    if (det.hough) lines.push(`Hough gain: ${det.hough.gain > 99 ? '>99' : det.hough.gain.toFixed(2)}x`);
    const gN = gray.n_fold != null ? `N≈${gray.n_fold} (int ${gray.n_integer})` : '—';
    const rN = rgb.n_fold  != null ? `N≈${rgb.n_fold} (int ${rgb.n_integer})`   : '—';
    lines.push(`periodicity grayscale: ${gN}`);
    lines.push(`periodicity rgb     : ${rN}`);
    const grp = per.grouped;
    if (grp && grp.n_fold != null) {
        lines.push(`periodicity grouped : N≈${grp.n_fold} (int ${grp.n_integer})`);
    }
    if (per.recommended_ntheta) lines.push(`recommended ntheta: ${per.recommended_ntheta}`);
    // Phase 5f edge-case hints. These surface once per detection in the
    // auto-detect status block so the user has the relevant warning
    // right where they read the rest of the detection summary.
    const pp = AppState.polarPreprocess;
    const W = pp.imageNaturalWidth || det.image_width || 0;
    const H = pp.imageNaturalHeight || det.image_height || 0;
    if (W * H > 4_000_000) {
        lines.push(`<span style="color:#8a6d3b">⚠ large image (${W}×${H}) — preview warp may take 1–2 s per change.</span>`);
    }
    if (det.shape === 'rectangular') {
        lines.push(
            `<span style="color:#8a6d3b">ℹ rectangular stator — r_inner is seeded from the Hough rotor lock-on; ` +
            `verify it traces the actual rotor surface and adjust manually if needed.</span>`);
    }
    el.innerHTML = lines.map(s => `<div>${s}</div>`).join('');
    // Enable sector snap button if N is detected
    const snapBtn = document.getElementById('polarSnapSectorBtn');
    if (snapBtn) snapBtn.disabled = !(gray.n_fold || rgb.n_fold);
}

// Render SVG overlay from the current state. Phase 5c is read-only: this is
// just visualisation, no event handlers attached. Phase 5d will add the
// drag handlers and call renderPolarOverlay() again whenever current changes.
function renderPolarOverlay() {
    const svg = document.getElementById('polarOverlay');
    if (!svg) return;
    const cur = AppState.polarPreprocess.current;
    const det = AppState.polarPreprocess.detection;
    const W = AppState.polarPreprocess.imageNaturalWidth || 1;
    const H = AppState.polarPreprocess.imageNaturalHeight || 1;
    const cx = cur.center_x, cy = cur.center_y;
    const rIn = cur.r_inner_px, rOut = cur.r_outer_px;
    const crossArm = Math.max(8, Math.min(W, H) * 0.02);

    // Phase D.1: at zoom = s, an SVG element with image-coord dimension d
    // appears on screen as d * s pixels. Dividing every literal size by s
    // keeps handles / dashed strokes a constant on-screen size while the
    // background image itself zooms. Floor at 0.25 so very-zoomed-out
    // overlays don't render at zero stroke width.
    const zp = document.getElementById('polarPreviewContainer') &&
               document.getElementById('polarPreviewContainer')._zoomPan;
    const scale = (zp && zp.scale) ? zp.scale : 1;
    const sigma = (base) => base / Math.max(0.25, scale);
    const HANDLE_R       = sigma(6);
    const HANDLE_RXL     = sigma(7);
    const STROKE_GUIDE   = sigma(1.8);
    const STROKE_OUTER   = sigma(2);
    const STROKE_AIRGAP  = sigma(2.2);
    const STROKE_THETA   = sigma(1.8);
    const STROKE_PERIOD  = sigma(1);
    const STROKE_CROSS   = sigma(1.5);
    const STROKE_HANDLE  = sigma(1.5);
    const DASH_GUIDE_IN  = `${sigma(6)},${sigma(4)}`;
    const DASH_AIRGAP    = `${sigma(9)},${sigma(5)}`;
    const DASH_PERIOD    = `${sigma(2)},${sigma(3)}`;

    let html = '';

    // Period guides (drawn first so they sit behind the rings)
    const periodGray = det && det.periodicity && det.periodicity.grayscale;
    const N = periodGray && periodGray.n_integer;
    if (N && N >= 2 && N <= 64 && rOut > 0) {
        for (let k = 0; k < N; k++) {
            const ang = 2 * Math.PI * k / N + (cur.theta_start || 0);
            const x2 = cx + (rOut + 10) * Math.cos(ang);
            const y2 = cy + (rOut + 10) * Math.sin(ang);
            html += `<line class="guide-period" x1="${cx}" y1="${cy}" x2="${x2.toFixed(2)}" y2="${y2.toFixed(2)}" stroke-width="${STROKE_PERIOD}" stroke-dasharray="${DASH_PERIOD}"/>`;
        }
    }

    // Inner / outer radius circles (or arcs for sector mode)
    if (rIn > 0) {
        html += `<circle class="guide-inner" cx="${cx}" cy="${cy}" r="${rIn}" stroke-width="${STROKE_GUIDE}" stroke-dasharray="${DASH_GUIDE_IN}"/>`;
    }
    if (rOut > 0) {
        html += `<circle class="guide-outer" cx="${cx}" cy="${cy}" r="${rOut}" stroke-width="${STROKE_OUTER}"/>`;
    }
    // Air-gap visual marker (Phase 5f.2). Yellow dashed circle so the
    // detected dip stays obvious without dictating the warp range. Phase
    // D.3 extends this to render at the *effective* radius (detected dip
    // + user offset) and to expose a drag handle on the right side so the
    // marker can be nudged interactively.
    const rAG = airGapEffectiveR();
    if (cur.air_gap_px > 0 && rAG > 0 && rAG < rOut) {
        html += `<circle class="guide-airgap" cx="${cx}" cy="${cy}" r="${rAG}" stroke-width="${STROKE_AIRGAP}" stroke-dasharray="${DASH_AIRGAP}"/>`;
    }

    // Sector boundary lines
    if (cur.is_sector) {
        const r = Math.max(rOut, rIn || 0) + 4;
        const xs = cx + r * Math.cos(cur.theta_start);
        const ys = cy + r * Math.sin(cur.theta_start);
        const xe = cx + r * Math.cos(cur.theta_end);
        const ye = cy + r * Math.sin(cur.theta_end);
        html += `<line class="guide-theta" x1="${cx}" y1="${cy}" x2="${xs.toFixed(2)}" y2="${ys.toFixed(2)}" stroke-width="${STROKE_THETA}"/>`;
        html += `<line class="guide-theta" x1="${cx}" y1="${cy}" x2="${xe.toFixed(2)}" y2="${ye.toFixed(2)}" stroke-width="${STROKE_THETA}"/>`;
    }

    // Center cross + handle (drawn last so it sits on top)
    html += `<line class="center-cross" x1="${cx - crossArm}" y1="${cy}" x2="${cx + crossArm}" y2="${cy}" stroke-width="${STROKE_CROSS}"/>`;
    html += `<line class="center-cross" x1="${cx}" y1="${cy - crossArm}" x2="${cx}" y2="${cy + crossArm}" stroke-width="${STROKE_CROSS}"/>`;
    html += `<circle class="handle handle-center" data-handle="center" cx="${cx}" cy="${cy}" r="${HANDLE_R}" stroke-width="${STROKE_HANDLE}"/>`;

    // Radius handles at 0 rad (right side)
    if (rIn > 0) {
        html += `<circle class="handle handle-inner" data-handle="inner" cx="${cx + rIn}" cy="${cy}" r="${HANDLE_RXL}" stroke-width="${STROKE_HANDLE}"/>`;
    }
    if (rOut > 0) {
        html += `<circle class="handle handle-outer" data-handle="outer" cx="${cx + rOut}" cy="${cy}" r="${HANDLE_RXL}" stroke-width="${STROKE_HANDLE}"/>`;
    }
    // Phase D.3: airgap drag handle on the right side of the yellow
    // dashed circle. Drag updates air_gap_offset_px so the visual marker
    // moves but the detected dip radius itself stays intact.
    if (cur.air_gap_px > 0 && rAG > 0 && rAG < rOut) {
        html += `<circle class="handle handle-airgap" data-handle="airgap" cx="${cx + rAG}" cy="${cy}" r="${HANDLE_R}" stroke-width="${STROKE_HANDLE}"/>`;
    }
    // Sector theta handles at the ring outer edge
    if (cur.is_sector && rOut > 0) {
        const xs = cx + rOut * Math.cos(cur.theta_start);
        const ys = cy + rOut * Math.sin(cur.theta_start);
        const xe = cx + rOut * Math.cos(cur.theta_end);
        const ye = cy + rOut * Math.sin(cur.theta_end);
        html += `<circle class="handle handle-theta" data-handle="theta_start" cx="${xs.toFixed(2)}" cy="${ys.toFixed(2)}" r="${HANDLE_RXL}" stroke-width="${STROKE_HANDLE}"/>`;
        html += `<circle class="handle handle-theta" data-handle="theta_end"   cx="${xe.toFixed(2)}" cy="${ye.toFixed(2)}" r="${HANDLE_RXL}" stroke-width="${STROKE_HANDLE}"/>`;
    }

    svg.innerHTML = html;
}

// State -> input one-way sync (Phase 5c is read-only). Phase 5d will add
// the reverse direction.
function syncPolarInputsFromState() {
    const cur = AppState.polarPreprocess.current;
    const setVal = (id, v) => { const el = document.getElementById(id); if (el) el.value = v; };
    setVal('polarCenterX', cur.center_x);
    setVal('polarCenterY', cur.center_y);
    setVal('polarRInner', cur.r_inner_px);
    setVal('polarROuter', cur.r_outer_px);
    setVal('polarROuterPhys', cur.r_outer_physical);
    setVal('polarNr', cur.nr);
    setVal('polarNtheta', cur.ntheta);
    const snap = document.getElementById('polarSnapNtheta');
    if (snap) snap.checked = cur.snap_ntheta;
    // theta inputs (deg, CCW math convention -- negated from the
    // internal image-coord state).
    setVal('polarThetaStart', -radToDegRounded(cur.theta_start));
    setVal('polarThetaEnd',   -radToDegRounded(cur.theta_end));
    // theta mode radio
    document.querySelectorAll('input[name="polarThetaMode"]').forEach(r => {
        r.checked = (r.value === (cur.is_sector ? 'sector' : 'full'));
    });
    document.getElementById('polarSectorInputs').style.display = cur.is_sector ? '' : 'none';
    // orientation
    document.querySelectorAll('input[name="polarROrient"]').forEach(r => {
        r.checked = (r.value === cur.r_orientation);
    });
    // save target
    document.querySelectorAll('input[name="polarSaveAs"]').forEach(r => {
        r.checked = (r.value === cur.save_as);
    });
    // Phase D.3: air-gap tune controls
    setVal('polarAirGapOffset', cur.air_gap_offset_px || 0);
    const slideEl = document.getElementById('polarAirGapAddSlide');
    if (slideEl) slideEl.checked = !!cur.air_gap_as_slide;
    document.querySelectorAll('input[name="polarAirGapSide"]').forEach(r => {
        r.checked = (r.value === (cur.air_gap_slide_side || 'inside'));
    });
}

function radToDegRounded(rad) { return Math.round(rad * 180 / Math.PI * 100) / 100; }

// Polar Preprocess interactivity (Phase 5d.1)
// Three independent wirings, all idempotent so the open-modal flow can
// call them every time without piling up duplicate listeners:
//   - bindPolarInputs(): every number / radio / checkbox edits the
//     state and triggers a re-render. Wheel on number inputs steps
//     +/- (Shift = x10).
//   - attachPolarSvgDrag(): left-click on any data-handle element on
//     the SVG overlay starts a drag that updates the corresponding
//     centre / r_inner / r_outer / theta in the state and re-renders.
//   - attachPolarKeyboard(): arrow keys on the focused preview
//     container nudge the centre by +/-1 px (Shift = +/-10).

// markPolarDirty: every state edit feeds through here. The yellow
// "unupdated" badge surfaces immediately so the user knows the on-
// screen overlay no longer matches the last warped preview; a 1.5 s
// debounce then auto-fires a fresh warp. The user can also press
// "Apply Transform" to skip the wait.
function markPolarDirty() {
    const pp = AppState.polarPreprocess;
    pp.isDirty = true;
    const badge = document.getElementById('polarDirtyBadge');
    if (badge) badge.classList.add('active');
    if (pp._debounceTimer) clearTimeout(pp._debounceTimer);
    pp._debounceTimer = setTimeout(triggerPolarPreviewWarp, 1500);
}

async function triggerPolarPreviewWarp() {
    const pp = AppState.polarPreprocess;
    if (pp.isWarping || !pp.sourceFilename) return;
    const cur = pp.current;
    if (!(cur.r_outer_px > cur.r_inner_px)) {
        // Geometry is invalid; leave the badge on and skip the warp.
        return;
    }
    pp.isWarping = true;
    setPolarWarpLoading(true);
    try {
        const res = await fetch('/api/preprocess-polar/warp', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                userId:           AppState.userId,
                filename:         pp.sourceFilename,
                center_x:         cur.center_x,
                center_y:         cur.center_y,
                r_start_px:       cur.r_inner_px,
                r_end_px:         cur.r_outer_px,
                theta_start:      cur.theta_start,
                theta_end:        cur.theta_end,
                nr:               cur.nr,
                ntheta:           cur.ntheta,
                r_orientation:    cur.r_orientation,
                r_outer_physical: cur.r_outer_physical,
                // Always overwrite the deterministic preview file -- the
                // user gets a permanent file only when they press
                // "Save image".
                preview: true,
            }),
        }).then(r => r.json());
        if (!res.success) throw new Error(res.error || 'warp failed');
        pp.lastPreview = {
            filename:     res.filename,
            path:         res.path,
            polar_domain: res.polar_domain,
            width:        res.output_width,
            height:       res.output_height,
        };
        pp.isDirty = false;
        const badge = document.getElementById('polarDirtyBadge');
        if (badge) badge.classList.remove('active');
        renderPolarPreviewThumb(res.path);
    } catch (err) {
        showStatus('solverStatus', `Polar warp failed: ${err.message}`, 'error');
    } finally {
        pp.isWarping = false;
        setPolarWarpLoading(false);
    }
}

function renderPolarPreviewThumb(path) {
    const canvas = document.getElementById('polarPreviewThumb');
    if (canvas) {
        const ctx = canvas.getContext('2d');
        const img = new Image();
        img.onload = () => {
            const w = canvas.width;
            const h = canvas.height;
            ctx.fillStyle = '#222';
            ctx.fillRect(0, 0, w, h);
            const ratio = Math.min(w / img.naturalWidth, h / img.naturalHeight);
            const dw = img.naturalWidth * ratio;
            const dh = img.naturalHeight * ratio;
            ctx.drawImage(img, (w - dw) / 2, (h - dh) / 2, dw, dh);
        };
        img.onerror = () => {
            ctx.fillStyle = '#222'; ctx.fillRect(0, 0, canvas.width, canvas.height);
            ctx.fillStyle = '#888'; ctx.font = '12px sans-serif';
            ctx.fillText('preview unavailable', 8, 80);
        };
        img.src = `${path}?t=${Date.now()}`;
    }
    // Phase 5f.2: the big <img> in the "Warp output" tab gets the same
    // URL with a cache-busting query so the user sees the result of every
    // warp at full size + zoom/pan.
    const warpImg = document.getElementById('polarWarpImg');
    if (warpImg) {
        warpImg.src = `${path}?t=${Date.now()}`;
    }
    // Width x Height badge next to the tab.
    const badge = document.getElementById('polarWarpDimsBadge');
    const pp = AppState.polarPreprocess;
    if (badge && pp.lastPreview && pp.lastPreview.width) {
        badge.textContent = `${pp.lastPreview.width} × ${pp.lastPreview.height} px`;
    }
}

// Tab switch in the preview pane. Each view has its own zoom/pan
// instance so the source overlay stays at 100 % when the user is
// inspecting the warp at 5x, and vice versa.
export function switchPolarView(mode) {
    const srcWrap = document.getElementById('polarPreviewContainer');
    const wrpWrap = document.getElementById('polarWarpContainer');
    const srcTab  = document.getElementById('polarViewTabSource');
    const wrpTab  = document.getElementById('polarViewTabWarp');
    if (!srcWrap || !wrpWrap) return;
    if (mode === 'warp') {
        srcWrap.style.display = 'none';
        wrpWrap.style.display = 'flex';
        srcTab.classList.remove('polar-view-tab-active');
        wrpTab.classList.add('polar-view-tab-active');
        attachZoomPan(
            wrpWrap,
            document.getElementById('polarWarpZoomStage'),
            { indicatorEl: document.getElementById('polarWarpZoomIndicator') }
        );
    } else {
        wrpWrap.style.display = 'none';
        srcWrap.style.display = 'flex';
        srcTab.classList.add('polar-view-tab-active');
        wrpTab.classList.remove('polar-view-tab-active');
    }
}

function setPolarWarpLoading(on) {
    const el = document.getElementById('polarWarpLoading');
    if (el) el.classList.toggle('active', !!on);
}

// Dip-candidate dropdown (Phase 5d.2). Backend returns
// detection.dip_candidates = [{r, ratio, inner_band, outer_band, score}]
// sorted best-first; the dropdown lets the user pick one as r_inner when
// the highest-scored guess isn't the physical air gap (e.g. an aux
// mid-yoke gap outscoring the rotor/stator gap on a multi-gap design).
function renderPolarDipDropdown() {
    const row = document.getElementById('polarDipRow');
    const sel = document.getElementById('polarDipSelect');
    const tuneRow = document.getElementById('polarAirGapTuneRow');
    if (!row || !sel) return;
    const det = AppState.polarPreprocess.detection;
    const list = (det && Array.isArray(det.dip_candidates)) ? det.dip_candidates : [];
    // Always show the row when there is at least one candidate so the
    // marker can be turned off too.
    if (list.length === 0) {
        row.style.display = 'none';
        sel.innerHTML = '';
        if (tuneRow) tuneRow.style.display = 'none';
        return;
    }
    row.style.display = 'flex';
    const opts = ['<option value="0">— none (marker off) —</option>']
        .concat(list.map((c, i) => {
            const marker = (i === 0) ? '★' : ' ';
            return `<option value="${c.r}">${marker} r=${c.r}  ratio=${c.ratio.toFixed(2)}  score=${c.score}</option>`;
        }));
    sel.innerHTML = opts.join('');
    const cur = AppState.polarPreprocess.current;
    const match = list.findIndex(c => c.r === cur.air_gap_px);
    sel.selectedIndex = (match >= 0) ? match + 1 : (cur.air_gap_px > 0 ? 1 : 0);
    if (!sel._ppBound) {
        sel.addEventListener('change', () => {
            const v = Number(sel.value);
            AppState.polarPreprocess.current.air_gap_px = Number.isFinite(v) && v > 0 ? v : 0;
            // Phase D.3: a different dip resets the offset (offset is
            // relative to the selected dip, not absolute).
            AppState.polarPreprocess.current.air_gap_offset_px = 0;
            updatePolarAirGapTuneRow();
            renderPolarOverlay();
            syncPolarInputsFromState();
            // No markPolarDirty -- air-gap marker is purely informational
            // and doesn't affect the warp output.
        });
        sel._ppBound = true;
    }
    updatePolarAirGapTuneRow();
}

// Phase D.3: tune-row visibility is gated on (a) at least one dip
// candidate being available and (b) save target being 'polar' (slide
// regions belong to the polar warp pipeline). Called from
// renderPolarDipDropdown and from the save_as radio handler.
function updatePolarAirGapTuneRow() {
    const tuneRow = document.getElementById('polarAirGapTuneRow');
    const sideRow = document.getElementById('polarAirGapSideRow');
    if (!tuneRow) return;
    const det = AppState.polarPreprocess.detection;
    const list = (det && Array.isArray(det.dip_candidates)) ? det.dip_candidates : [];
    const cur = AppState.polarPreprocess.current;
    const visible = list.length > 0 && cur.save_as === 'polar';
    tuneRow.style.display = visible ? 'flex' : 'none';
    if (sideRow) {
        sideRow.style.display = (visible && cur.air_gap_as_slide) ? 'inline-flex' : 'none';
    }
}

// Phase D.3: tune-row listeners are bound once per modal lifetime.
// Called from openPolarPreprocessModal alongside the other bindings.
function bindPolarAirGapTuneInputs() {
    const offsetEl = document.getElementById('polarAirGapOffset');
    const slideEl  = document.getElementById('polarAirGapAddSlide');
    const sideEls  = document.querySelectorAll('input[name="polarAirGapSide"]');
    if (offsetEl && !offsetEl._ppBound) {
        offsetEl.addEventListener('input', () => {
            const v = Number(offsetEl.value);
            AppState.polarPreprocess.current.air_gap_offset_px =
                Number.isFinite(v) ? Math.round(v) : 0;
            renderPolarOverlay();
        });
        offsetEl.addEventListener('wheel', e => {
            e.preventDefault();
            const step = e.shiftKey ? 10 : 1;
            const dir = e.deltaY < 0 ? 1 : -1;
            offsetEl.value = Number(offsetEl.value || 0) + step * dir;
            offsetEl.dispatchEvent(new Event('input', { bubbles: true }));
        }, { passive: false });
        offsetEl._ppBound = true;
    }
    if (slideEl && !slideEl._ppBound) {
        slideEl.addEventListener('change', () => {
            AppState.polarPreprocess.current.air_gap_as_slide = slideEl.checked;
            updatePolarAirGapTuneRow();
        });
        slideEl._ppBound = true;
    }
    sideEls.forEach(r => {
        if (r._ppBound) return;
        r.addEventListener('change', () => {
            if (r.checked) {
                AppState.polarPreprocess.current.air_gap_slide_side = r.value;
            }
        });
        r._ppBound = true;
    });
}

// Copies the currently-selected air-gap marker into r_inner so the warp
// excludes the inside region. Reverse direction from the new default
// (full machine in the warp). The user can always reset r_inner to 0
// by typing it in or by clicking the dip dropdown's "none" entry first.
export function useAirGapAsInner() {
    const cur = AppState.polarPreprocess.current;
    if (!(cur.air_gap_px > 0)) return;
    // Phase D.3: copy the *effective* radius (dip + offset) so a manually
    // nudged marker still snaps to r_inner. Then zero the offset so the
    // dropdown choice stays the visible anchor.
    cur.r_inner_px = airGapEffectiveR();
    cur.air_gap_offset_px = 0;
    cur.nr = Math.max(2, cur.r_outer_px - cur.r_inner_px);
    renderPolarOverlay();
    syncPolarInputsFromState();
    markPolarDirty();
}

function bindPolarInputs() {
    const root = document.getElementById('polarPreprocessModal');
    if (!root || root._ppInputsBound) return;
    const cur = () => AppState.polarPreprocess.current;

    // numericMap: data-pp key -> [state field, parser]
    const numericMap = {
        center_x:           ['center_x',           v => Math.round(Number(v))],
        center_y:           ['center_y',           v => Math.round(Number(v))],
        r_inner_px:         ['r_inner_px',         v => Math.max(0, Math.round(Number(v)))],
        r_outer_px:         ['r_outer_px',         v => Math.max(1, Math.round(Number(v)))],
        r_outer_physical:   ['r_outer_physical',   v => Math.max(0.001, Number(v))],
        nr:                 ['nr',                 v => Math.max(2, Math.round(Number(v)))],
        ntheta:             ['ntheta',             v => Math.max(2, Math.round(Number(v)))],
        // Theta inputs are shown in CCW (math) convention. The internal
        // state and the SVG / warp pipelines use the image-coord (Y-down,
        // CW visually) convention, so we negate at the UI boundary.
        theta_start_deg:    ['theta_start',        v => -Number(v) * Math.PI / 180],
        theta_end_deg:      ['theta_end',          v => -Number(v) * Math.PI / 180],
    };
    root.querySelectorAll('input[type=number]').forEach(input => {
        const key = input.dataset.pp;
        const spec = numericMap[key];
        if (!spec) return;
        const [stateField, parse] = spec;
        input.addEventListener('input', () => {
            cur()[stateField] = parse(input.value);
            renderPolarOverlay();
            markPolarDirty();
        });
        input.addEventListener('wheel', e => {
            e.preventDefault();
            const step = Number(input.step) || 1;
            const factor = e.shiftKey ? 10 : 1;
            const dir = e.deltaY < 0 ? 1 : -1;
            const v = Number(input.value) + step * factor * dir;
            input.value = v;
            input.dispatchEvent(new Event('input', { bubbles: true }));
        }, { passive: false });
    });

    const snap = document.getElementById('polarSnapNtheta');
    if (snap) snap.addEventListener('change', () => {
        cur().snap_ntheta = snap.checked;
        markPolarDirty();
    });

    root.querySelectorAll('input[name=polarThetaMode]').forEach(r => {
        r.addEventListener('change', () => {
            if (!r.checked) return;
            cur().is_sector = (r.value === 'sector');
            document.getElementById('polarSectorInputs').style.display =
                cur().is_sector ? '' : 'none';
            // Initialise sector range if just switched on with full-circle
            // theta. State stays in image-coord (Y-down) convention but
            // the chosen pair displays as a clean increasing CCW range
            // (-45°, +45° in the user-facing math convention).
            if (cur().is_sector && Math.abs(cur().theta_end - cur().theta_start - 2 * Math.PI) < 1e-6) {
                cur().theta_start =  Math.PI / 4;   // displays as -45°
                cur().theta_end   = -Math.PI / 4;   // displays as +45°
            }
            renderPolarOverlay();
            syncPolarInputsFromState();
            markPolarDirty();
        });
    });
    root.querySelectorAll('input[name=polarROrient]').forEach(r => {
        r.addEventListener('change', () => {
            if (r.checked) { cur().r_orientation = r.value; markPolarDirty(); }
        });
    });
    root.querySelectorAll('input[name=polarSaveAs]').forEach(r => {
        r.addEventListener('change', () => {
            if (r.checked) {
                cur().save_as = r.value;
                // Phase D.3: slide-region tuning UI is polar-only.
                updatePolarAirGapTuneRow();
            }
        });
    });
    root._ppInputsBound = true;
}

function attachPolarSvgDrag() {
    const svg = document.getElementById('polarOverlay');
    if (!svg || svg._ppDragBound) return;
    function svgPoint(e) {
        const pt = svg.createSVGPoint();
        pt.x = e.clientX; pt.y = e.clientY;
        const ctm = svg.getScreenCTM();
        return ctm ? pt.matrixTransform(ctm.inverse()) : { x: 0, y: 0 };
    }
    svg.addEventListener('mousedown', e => {
        if (e.button !== 0) return;
        const handle = e.target.closest('[data-handle]');
        if (!handle) return;
        e.preventDefault();
        e.stopPropagation();
        const kind = handle.dataset.handle;
        const p0 = svgPoint(e);
        const cur = AppState.polarPreprocess.current;
        AppState.polarPreprocess._activeDrag = {
            kind,
            p0,
            start: {
                cx: cur.center_x, cy: cur.center_y,
                rIn: cur.r_inner_px, rOut: cur.r_outer_px,
                ts: cur.theta_start, te: cur.theta_end,
            },
        };
        document.body.style.cursor = 'grabbing';
    });
    window.addEventListener('mousemove', e => {
        const drag = AppState.polarPreprocess._activeDrag;
        if (!drag) return;
        const p = svgPoint(e);
        const cur = AppState.polarPreprocess.current;
        const W = AppState.polarPreprocess.imageNaturalWidth;
        const H = AppState.polarPreprocess.imageNaturalHeight;
        switch (drag.kind) {
            case 'center': {
                cur.center_x = Math.max(0, Math.min(W, Math.round(drag.start.cx + (p.x - drag.p0.x))));
                cur.center_y = Math.max(0, Math.min(H, Math.round(drag.start.cy + (p.y - drag.p0.y))));
                break;
            }
            case 'inner': {
                const dx = p.x - drag.start.cx, dy = p.y - drag.start.cy;
                cur.r_inner_px = Math.max(0, Math.round(Math.hypot(dx, dy)));
                break;
            }
            case 'outer': {
                const dx = p.x - drag.start.cx, dy = p.y - drag.start.cy;
                cur.r_outer_px = Math.max(1, Math.round(Math.hypot(dx, dy)));
                break;
            }
            case 'theta_start':
                cur.theta_start = Math.atan2(p.y - drag.start.cy, p.x - drag.start.cx);
                break;
            case 'theta_end':
                cur.theta_end   = Math.atan2(p.y - drag.start.cy, p.x - drag.start.cx);
                break;
            case 'airgap': {
                // Phase D.3: adjust the offset relative to the detected
                // dip so the dropdown choice stays the anchor and re-
                // selecting a different dip drops the offset cleanly.
                const dx = p.x - drag.start.cx, dy = p.y - drag.start.cy;
                const rTotal = Math.max(0, Math.round(Math.hypot(dx, dy)));
                cur.air_gap_offset_px = rTotal - (cur.air_gap_px || 0);
                break;
            }
        }
        renderPolarOverlay();
        syncPolarInputsFromState();
        markPolarDirty();
    });
    window.addEventListener('mouseup', () => {
        if (AppState.polarPreprocess._activeDrag) {
            AppState.polarPreprocess._activeDrag = null;
            document.body.style.cursor = '';
        }
    });
    svg._ppDragBound = true;
}

function attachPolarKeyboard() {
    const container = document.getElementById('polarPreviewContainer');
    if (!container || container._ppKeysBound) return;
    container.addEventListener('keydown', e => {
        if (document.activeElement && /^(INPUT|TEXTAREA|SELECT)$/.test(document.activeElement.tagName)) return;
        if (!['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'].includes(e.key)) return;
        e.preventDefault();
        const cur = AppState.polarPreprocess.current;
        const step = e.shiftKey ? 10 : 1;
        if (e.key === 'ArrowLeft')  cur.center_x -= step;
        if (e.key === 'ArrowRight') cur.center_x += step;
        if (e.key === 'ArrowUp')    cur.center_y -= step;
        if (e.key === 'ArrowDown')  cur.center_y += step;
        renderPolarOverlay();
        syncPolarInputsFromState();
        markPolarDirty();
    });
    container._ppKeysBound = true;
}

// Esc anywhere in the document closes the polar modal if it is open
// (after the existing dirty-confirmation in closePolarPreprocessModal).
// One global listener -- idempotent flag on document.body so reloads
// don't pile up duplicates.
function attachPolarEscKey() {
    if (document.body._ppEscBound) return;
    document.addEventListener('keydown', e => {
        if (e.key !== 'Escape') return;
        const modal = document.getElementById('polarPreprocessModal');
        if (modal && modal.style.display === 'flex') {
            e.preventDefault();
            closePolarPreprocessModal(false);
        }
    });
    document.body._ppEscBound = true;
}

// Re-runs /api/preprocess-polar/detect with the current image and shape
// hint. Used by the "Re-detect" button in the Auto-detect section.
export async function rerunPolarDetect() {
    const pp = AppState.polarPreprocess;
    if (pp.isDetecting || !pp.sourceFilename) return;
    pp.isDetecting = true;
    setPolarLoading(true, 'Re-detecting…');
    try {
        const res = await fetch('/api/preprocess-polar/detect', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                userId:   AppState.userId,
                filename: pp.sourceFilename,
            }),
        }).then(r => r.json());
        if (!res.success) throw new Error(res.error || 'detect failed');
        pp.detection = res;
        applyDetectionToCurrent(res);
        renderPolarStatusSummary();
        renderPolarOverlay();
        syncPolarInputsFromState();
        renderPolarDipDropdown();
    } catch (err) {
        showStatus('solverStatus', `Re-detect failed: ${err.message}`, 'error');
    } finally {
        pp.isDetecting = false;
        setPolarLoading(false);
    }
}

export function snapToDetectedPeriod() {
    const pp = AppState.polarPreprocess;
    const per = pp.detection && pp.detection.periodicity;
    const N = per && per.grayscale && per.grayscale.n_integer;
    if (!N || N < 2) {
        showStatus('solverStatus', 'No detected period to snap to', 'error');
        return;
    }
    const cur = pp.current;
    cur.is_sector = true;
    // Snap one sector with start=0 and width 2pi/N going CCW in the
    // user-facing math convention. The internal state is in image-coord
    // (Y-down) so the end angle is negated.
    cur.theta_start = 0;
    cur.theta_end   = -2 * Math.PI / N;
    document.getElementById('polarSectorInputs').style.display = '';
    renderPolarOverlay();
    syncPolarInputsFromState();
    markPolarDirty();
}

export function applyPolarTransform() {
    const pp = AppState.polarPreprocess;
    if (pp._debounceTimer) { clearTimeout(pp._debounceTimer); pp._debounceTimer = null; }
    triggerPolarPreviewWarp();
}

// "Save image" -- polar mode only. Triggers a fresh warp with preview=false
// so the backend writes a permanent unique filename (e.g. motor_polar.png,
// motor_polar_1.png, ...). The cartesian case has nothing to save here --
// the source file already exists in /uploads -- so we show a hint instead.
export async function savePolarImage() {
    const pp = AppState.polarPreprocess;
    const cur = pp.current;
    if (!pp.sourceFilename) {
        showStatus('solverStatus', 'No source image loaded', 'error');
        return;
    }
    if (cur.save_as === 'cartesian') {
        showStatus('solverStatus',
            'Cartesian save target: nothing to save here (the source image already exists in /uploads).',
            'info');
        return;
    }
    if (!(cur.r_outer_px > cur.r_inner_px)) {
        showStatus('solverStatus', 'r_outer must be greater than r_inner', 'error');
        return;
    }
    const btn = document.getElementById('polarSaveImageBtn');
    if (btn) btn.disabled = true;
    setPolarWarpLoading(true);
    try {
        const res = await fetch('/api/preprocess-polar/warp', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                userId:           AppState.userId,
                filename:         pp.sourceFilename,
                center_x:         cur.center_x,
                center_y:         cur.center_y,
                r_start_px:       cur.r_inner_px,
                r_end_px:         cur.r_outer_px,
                theta_start:      cur.theta_start,
                theta_end:        cur.theta_end,
                nr:               cur.nr,
                ntheta:           cur.ntheta,
                r_orientation:    cur.r_orientation,
                r_outer_physical: cur.r_outer_physical,
                preview: false,
            }),
        }).then(r => r.json());
        if (!res.success) throw new Error(res.error || 'save failed');
        // Track the saved image separately from the live preview. Insert
        // YAML will reference this one if present.
        pp.lastSaved = {
            filename:     res.filename,
            path:         res.path,
            polar_domain: res.polar_domain,
            width:        res.output_width,
            height:       res.output_height,
        };
        await refreshImageList();
        // Surface the new file in the image dropdown selection.
        const sel = document.getElementById('imageSelect');
        if (sel) sel.value = res.filename;
        AppState.uploadedImageFilename = res.filename;
        try { loadSelectedImage(); } catch { /* best effort */ }
        showStatus('solverStatus',
            `Saved warped image: ${res.filename} (${res.output_width} × ${res.output_height} px). ` +
            `Press "Insert YAML" to add the polar_domain block to the editor.`,
            'success');
    } catch (err) {
        showStatus('solverStatus', `Save image failed: ${err.message}`, 'error');
    } finally {
        if (btn) btn.disabled = false;
        setPolarWarpLoading(false);
    }
}

// Phase K: split the theta-axis pixel count T into integer (N_step,
// N_slide) such that N_step*N_slide simulates exactly one full rotor
// revolution. Constraints, in order of priority:
//   1. Both are integers (loop over divisors).
//   2. N_step * N_slide = T (exact factorisation if possible).
//   3. 32 ≤ N_step ≤ 256 (so the time resolution sits in a sensible
//      band: not coarse, not absurdly fine).
//   4. Prefer the SMALLEST N_slide so individual steps are smooth.
//      With N_step = T fitting in range, N_slide = 1 (the natural
//      "one pixel per step" cadence) is chosen.
// Fallback when T has no suitable divisor: N_step = 100,
// N_slide = round(T/100). N_step*N_slide then approximates T but
// won't land exactly -- the user gets a reasonable schedule and can
// retune in the editor.
function computePolarSlideSchedule(theta_size) {
    const T = Math.max(1, Math.round(theta_size));
    const k_max = Math.max(1, Math.floor(T / 32));
    for (let k = 1; k <= k_max; k++) {
        if (T % k !== 0) continue;
        const N_step = T / k;
        if (N_step >= 32 && N_step <= 256) {
            return { N_step, N_slide: k, exact: true };
        }
    }
    return { N_step: 100, N_slide: Math.max(1, Math.round(T / 100)), exact: false };
}

// Phase K: return the slide schedule (N_step, N_slide) for the current
// polar warp, based on the current ntheta pixel count.
function getPolarSlideSchedule() {
    const cur = AppState.polarPreprocess.current;
    const T = Math.max(1, Math.round(Number(cur.ntheta) || 0));
    return computePolarSlideSchedule(T);
}

export async function insertPolarYaml() {
    const pp = AppState.polarPreprocess;
    const cur = pp.current;
    if (!pp.sourceFilename) {
        showStatus('solverStatus', 'No source image loaded', 'error');
        return;
    }
    if (!AppState.aceEditor) {
        showStatus('solverStatus', 'YAML editor not available', 'error');
        return;
    }
    let targetFilename;
    let block;
    if (cur.save_as === 'polar') {
        let polarDomain;
        // Phase E.2: ensure the polar warp lives on disk before
        // referencing it from image_path.
        if (!(pp.lastSaved && pp.lastSaved.filename) &&
            pp.lastPreview && pp.lastPreview.filename) {
            try {
                await savePolarImage();
            } catch (err) {
                showStatus('solverStatus',
                    `Auto-save before insert failed: ${err.message}. ` +
                    `Press "Save image" then try Insert YAML again.`,
                    'error');
                return;
            }
        }
        if (pp.lastSaved && pp.lastSaved.filename) {
            targetFilename = pp.lastSaved.filename;
            polarDomain    = pp.lastSaved.polar_domain;
        } else {
            showStatus('solverStatus',
                'No polar warp available. Press "Apply Transform" then "Save image" first.',
                'error');
            return;
        }
        block = buildPolarYamlBlock(targetFilename, polarDomain);
    } else {
        block = buildCartesianYamlBlock(pp.sourceFilename);
        targetFilename = pp.sourceFilename;
    }

    // Phase S: build a complete, self-contained YAML from scratch and
    // persist it as a new config file rather than merging into the
    // editor's existing content. Rationale: when the user warps an
    // image and runs Detect Colors against the warped image, any
    // materials / variables / transient blocks left over from the
    // pre-warp config are stale (colours and pixel indices changed).
    // Starting from a fresh YAML file makes the workflow
    //   1) Polar Preprocess → 2) Detect Colors → 3) Run
    // produce a clean, image-specific config every time. The new file
    // is named after the warped image so the user can tell which YAML
    // matches which image at a glance.
    let yamlText = block;
    if (cur.save_as === 'polar' && cur.air_gap_as_slide && airGapEffectiveR() > 0) {
        // Phase F.2 / K: emit the variables: block alongside the
        // transient: section so $N_step / $N_slide resolve. The values
        // come from the polar warp's ntheta schedule.
        const sched = getPolarSlideSchedule();
        yamlText += `\nvariables:\n`;
        yamlText += `  N_step: ${sched.N_step}\n`;
        yamlText += `  N_slide: ${sched.N_slide}\n`;
    }

    // Compose the new config filename from the image base name.
    const baseName = String(targetFilename).replace(/\.[^./\\]+$/, '');
    const newConfigName = `${baseName}.yaml`;

    try {
        const res = await fetch('/api/config', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                userId: AppState.userId,
                file: newConfigName,
                content: yamlText,
            }),
        }).then(r => r.json());
        if (!res.success) throw new Error(res.error || 'save failed');
    } catch (err) {
        showStatus('solverStatus',
            `Failed to save new config "${newConfigName}": ${err.message}`,
            'error');
        return;
    }

    // Refresh the config dropdown, switch to the new file, load it.
    try { await refreshConfigList(); } catch (_) { /* best effort */ }
    const select = document.getElementById('configFileSelect');
    if (select) {
        select.value = newConfigName;
        try { await loadConfig(); } catch (_) { /* best effort */ }
    } else if (AppState.aceEditor) {
        AppState.aceEditor.setValue(yamlText, -1);
    }
    switchTab('config');
    showStatus('solverStatus',
        `New config "${newConfigName}" created and loaded. ` +
        `Run Detect Colors on the warped image to fill in materials.`,
        'success');
}
