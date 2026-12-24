// Zoom, pan and pixel rulers for image previews.

// Reusable zoom + pan helper (used by the Polar Preprocess preview and the
// uniform-colour Filter preview). Wheel zooms around the cursor, middle
// mouse drag pans, double-click resets. SVG overlays still get correct
// image-pixel coords through getScreenCTM().inverse() because CSS
// transforms are reflected in the SVG CTM, so handle hit-tests don't need
// any adjustment when zoomed.
export function attachZoomPan(containerEl, stageEl, opts = {}) {
    if (!containerEl || !stageEl) return null;
    if (containerEl._zoomPan) return containerEl._zoomPan;
    const indicatorEl = opts.indicatorEl || null;
    const minScale = opts.minScale ?? 0.25;
    const maxScale = opts.maxScale ?? 16;
    const zoomFactor = opts.zoomFactor ?? 1.15;
    // Phase D.1: optional callback fired after every transform update so
    // consumers (e.g. the Polar Preprocess overlay) can re-render their
    // SVG content at sizes inversely proportional to the zoom level.
    const onScaleChange = typeof opts.onScaleChange === 'function' ? opts.onScaleChange : null;
    const state = { scale: 1, tx: 0, ty: 0, panning: false, panStart: null };
    let indicatorTimer = null;
    // Full-transform listeners (scale AND pan) — used by the pixel rulers.
    // Registered via api.addTransformListener so late consumers can hook a
    // container whose zoom-pan was attached earlier (attach is idempotent).
    const transformListeners = [];

    function apply() {
        stageEl.style.transform =
            `translate(${state.tx}px, ${state.ty}px) scale(${state.scale})`;
        if (indicatorEl) {
            indicatorEl.textContent = Math.round(state.scale * 100) + '%';
            indicatorEl.classList.add('visible');
            clearTimeout(indicatorTimer);
            indicatorTimer = setTimeout(
                () => indicatorEl.classList.remove('visible'), 1200);
        }
        if (onScaleChange) onScaleChange(state.scale);
        for (const fn of transformListeners) { try { fn(state); } catch (_) {} }
    }
    function reset() {
        state.scale = 1; state.tx = 0; state.ty = 0;
        apply();
    }
    function onWheel(e) {
        e.preventDefault();
        const rect = containerEl.getBoundingClientRect();
        const dx = e.clientX - rect.left;
        const dy = e.clientY - rect.top;
        // Cursor position in stage-local coords (pre-transform).
        const wx = (dx - state.tx) / state.scale;
        const wy = (dy - state.ty) / state.scale;
        const f = e.deltaY < 0 ? zoomFactor : 1 / zoomFactor;
        const next = Math.max(minScale, Math.min(maxScale, state.scale * f));
        if (next === state.scale) return;
        state.scale = next;
        // Keep the cursor over the same stage point.
        state.tx = dx - wx * state.scale;
        state.ty = dy - wy * state.scale;
        apply();
    }
    function onMouseDown(e) {
        if (e.button !== 1) return;  // middle button only
        e.preventDefault();
        state.panning = true;
        state.panStart = { x: e.clientX, y: e.clientY, tx: state.tx, ty: state.ty };
        containerEl.classList.add('panning');
    }
    function onMouseMove(e) {
        if (!state.panning) return;
        state.tx = state.panStart.tx + (e.clientX - state.panStart.x);
        state.ty = state.panStart.ty + (e.clientY - state.panStart.y);
        apply();
    }
    function onMouseUp(e) {
        if (!state.panning) return;
        if (e.button === 1 || e.button === undefined) {
            state.panning = false;
            containerEl.classList.remove('panning');
        }
    }
    function onAuxClick(e) {
        // Prevent the browser's middle-click "auto-scroll" handler kicking in.
        if (e.button === 1) e.preventDefault();
    }
    function onDblClick(e) {
        // Only reset on background dbl-click; let handles handle their own.
        if (e.target.closest('.handle')) return;
        reset();
    }
    containerEl.addEventListener('wheel', onWheel, { passive: false });
    containerEl.addEventListener('mousedown', onMouseDown);
    window.addEventListener('mousemove', onMouseMove);
    window.addEventListener('mouseup', onMouseUp);
    containerEl.addEventListener('auxclick', onAuxClick);
    containerEl.addEventListener('dblclick', onDblClick);
    apply();
    const api = {
        reset,
        get scale() { return state.scale; },
        get tx() { return state.tx; },
        get ty() { return state.ty; },
        addTransformListener(fn) { if (typeof fn === 'function') transformListeners.push(fn); },
    };
    containerEl._zoomPan = api;
    return api;
}

// Canvas rulers (top = x, left = y) in IMAGE PIXEL coordinates that track the
// container's zoom-pan transform. Works for any zoom-stage viewer: reads the
// transform from containerEl._zoomPan and maps image px -> screen px through
// the img's position/CSS-scale inside the stage. Call .redraw() after image
// or layout changes; transform changes re-draw automatically.
export function attachPixelRulers({ topCanvas, leftCanvas, containerEl, stageEl, imgEl }) {
    if (!topCanvas || !leftCanvas || !containerEl || !imgEl) return null;
    if (containerEl._pixelRulers) return containerEl._pixelRulers;

    function drawAxis(canvas, horizontal) {
        const cw = canvas.clientWidth, ch = canvas.clientHeight;
        const ctx = canvas.getContext('2d');
        if (!cw || !ch) return;
        const dpr = window.devicePixelRatio || 1;
        if (canvas.width !== Math.round(cw * dpr) || canvas.height !== Math.round(ch * dpr)) {
            canvas.width = Math.round(cw * dpr);
            canvas.height = Math.round(ch * dpr);
        }
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.clearRect(0, 0, cw, ch);
        const naturalLen = horizontal ? imgEl.naturalWidth : imgEl.naturalHeight;
        if (!naturalLen) return;
        // Map image px -> ruler px via bounding rects: rects already include
        // the zoom-pan transform AND any wrapper elements between the img and
        // the stage, so this stays correct regardless of DOM structure.
        const contRect = containerEl.getBoundingClientRect();
        const imgRect = imgEl.getBoundingClientRect();
        const rectLen = horizontal ? imgRect.width : imgRect.height;
        if (!rectLen) return;
        const off = horizontal ? (imgRect.left - contRect.left) : (imgRect.top - contRect.top);
        const pxPer = rectLen / naturalLen;               // screen px per image px
        const toScreen = p => off + p * pxPer;
        const fromScreen = x => (x - off) / pxPer;
        const axisLen = horizontal ? cw : ch;
        // Tick step: smallest 1/2/5×10^k giving >= 55 screen px between labels.
        let step = 1;
        while (step * pxPer < 55) {
            const mant = step.toPrecision(1)[0];
            step = (mant === '1') ? step * 2 : (mant === '2') ? step * 2.5 : step * 2;
        }
        const minor = step / 5;
        const pStart = Math.max(0, Math.floor(fromScreen(0) / minor) * minor);
        const pEnd = Math.min(naturalLen, fromScreen(axisLen));
        ctx.strokeStyle = '#adb5bd';
        ctx.fillStyle = '#495057';
        ctx.font = '11px monospace';
        ctx.lineWidth = 1;
        ctx.beginPath();
        for (let p = pStart; p <= pEnd + 1e-9; p += minor) {
            const x = toScreen(p);
            if (x < -1 || x > axisLen + 1) continue;
            const isMajor = Math.abs(p / step - Math.round(p / step)) < 1e-6;
            const tick = isMajor ? 7 : (minor * pxPer >= 4 ? 4 : 0);
            if (!tick) continue;
            const xr = Math.round(x) + 0.5;
            if (horizontal) { ctx.moveTo(xr, ch); ctx.lineTo(xr, ch - tick); }
            else            { ctx.moveTo(cw, xr); ctx.lineTo(cw - tick, xr); }
            if (isMajor) {
                const label = String(Math.round(p));
                if (horizontal) ctx.fillText(label, xr + 2, ch - 9);
                else            ctx.fillText(label, 1, xr - 2);
            }
        }
        ctx.stroke();
    }

    const api = {
        redraw() { drawAxis(topCanvas, true); drawAxis(leftCanvas, false); },
    };
    if (containerEl._zoomPan) containerEl._zoomPan.addTransformListener(() => api.redraw());
    if (typeof ResizeObserver !== 'undefined') {
        new ResizeObserver(() => api.redraw()).observe(containerEl);
    }
    imgEl.addEventListener('load', () => api.redraw());
    containerEl._pixelRulers = api;
    return api;
}
