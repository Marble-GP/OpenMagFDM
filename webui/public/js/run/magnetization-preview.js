// Magnetization direction over the input image.
import { AppState } from '../core/state.js';
import { showStatus } from '../core/ui.js';
import { attachPixelRulers, attachZoomPan } from './image-viewer.js';
import { evalMagnetizationDirection, isMagnetMaterial } from './magnetization.js';
import { evalYamlNumber } from './yaml-templates.js';

// Phase I: Magnetization full-image preview modal
// Opens a side-by-side view of the loaded image with sampled M
// vector arrows overlaid. The arrows come from parsing the current
// editor YAML for materials that carry a magnetization block (preset
// references are resolved through AppState.selectedLibrary the same
// way the WebUI server does at analysis launch, so the preview
// matches what the solver will see).

AppState.magPreview = {
    materials: [],   // resolved magnet entries [{ name, rgb:[r,g,b], magnetization }]
    image: null,     // HTMLImageElement
    pixels: null,    // ImageData
    coordSystem: 'cartesian',
    dx: 1e-3,
    dy: 1e-3,
    rStart: 0,               // polar: annulus inner radius [m]
    rEnd: 0.1,               // polar: annulus outer radius [m]
    thetaRange: 2 * Math.PI, // polar: angular extent [rad]
    rOrientation: 'horizontal',
};

export async function openMagnetizationPreviewModal() {
    if (!AppState.uploadedImageFilename) {
        showStatus('solverStatus', 'Select an image first', 'error');
        return;
    }
    if (!AppState.aceEditor) {
        showStatus('solverStatus', 'YAML editor not available', 'error');
        return;
    }
    // Parse YAML
    let doc;
    try {
        doc = jsyaml.load(AppState.aceEditor.getValue()) || {};
    } catch (e) {
        showStatus('solverStatus', `YAML parse error: ${e.message}`, 'error');
        return;
    }
    // Resolve presets via the active library exactly like server.js
    // mergeLibraryIntoConfig does at run time.
    let presets = Object.assign({}, doc.material_presets || {});
    if (AppState.selectedLibrary) {
        try {
            const r = await fetch(`/api/material-libraries/${encodeURIComponent(AppState.selectedLibrary)}?userId=${AppState.userId}`);
            if (r.ok) {
                const lib = jsyaml.load(await r.text()) || {};
                const libPresets = Object.assign({}, lib.material_presets || {});
                for (const [n, p] of Object.entries(lib.materials || {})) {
                    const { rgb: _rgb, ...rest } = (p || {});
                    libPresets[n] = rest;
                }
                presets = Object.assign({}, libPresets, presets);
            }
        } catch (_) { /* best effort */ }
    }
    // Find magnet materials (rgb + magnetization carrying Br/Hc or B-H remanence).
    const magnetMaterials = [];
    const materials = doc.materials || {};
    for (const [name, raw] of Object.entries(materials)) {
        let props = raw || {};
        if (props.preset && presets[props.preset]) {
            // Mirror the solver's mergeMaterialPreset: map-valued keys merge
            // one level deep, so an inline `magnetization: { pattern: ... }`
            // override keeps the preset's Br/Hc instead of dropping them
            // (a shallow merge here made such magnets invisible to the preview).
            const base = presets[props.preset] || {};
            const merged = Object.assign({}, base, props);
            for (const k of Object.keys(props)) {
                const o = props[k], b = base[k];
                if (o && b && typeof o === 'object' && typeof b === 'object' &&
                    !Array.isArray(o) && !Array.isArray(b)) {
                    merged[k] = Object.assign({}, b, o);
                }
            }
            props = merged;
        }
        if (!Array.isArray(props.rgb) || props.rgb.length < 3) continue;
        const m = props.magnetization;
        if (!m || typeof m !== 'object') continue;
        // Preview needs only the DIRECTION field, not the magnitude: accept
        // any magnetization block that carries a pattern even when Br/Hc are
        // unknown (e.g. `preset: NdFeB_N40` whose library isn't loaded in
        // this browser). The unresolved preset is surfaced as a warning so
        // the user knows the RUN still needs the material library selected.
        const hasDirectionInfo = (typeof m.pattern === 'string' && m.pattern !== '') ||
                                 m.Br != null || m.Hc != null;
        if (!hasDirectionInfo && !isMagnetMaterial(props)) continue;
        magnetMaterials.push({
            name,
            rgb: [Number(props.rgb[0]) | 0, Number(props.rgb[1]) | 0, Number(props.rgb[2]) | 0],
            magnetization: m,
            unresolvedPreset: (props.preset && !presets[props.preset]) ? props.preset : null,
        });
    }
    AppState.magPreview.materials = magnetMaterials;
    AppState.magPreview.coordSystem = (doc.coordinate_system === 'polar') ? 'polar' : 'cartesian';
    AppState.magPreview.dx = (doc.mesh && Number(doc.mesh.dx)) || 1e-3;
    AppState.magPreview.dy = (doc.mesh && Number(doc.mesh.dy)) || AppState.magPreview.dx;
    // Polar runs need the physical annulus to evaluate patterns in the true
    // rotor frame (r cosθ, r sinθ) like the solver does. theta_range is often
    // the string "2*pi", so evaluate simple numeric expressions.
    const pd = doc.polar_domain || {};
    AppState.magPreview.rStart = evalYamlNumber(pd.r_start, 0);
    AppState.magPreview.rEnd = evalYamlNumber(pd.r_end, 0.1);
    AppState.magPreview.thetaRange = evalYamlNumber(pd.theta_range, 2 * Math.PI);
    AppState.magPreview.rOrientation = (pd.r_orientation === 'vertical') ? 'vertical' : 'horizontal';
    // Populate sidebar list
    const matList = document.getElementById('magPreviewMaterialList');
    if (magnetMaterials.length === 0) {
        matList.innerHTML = '<div style="color:#856404; background:#fff3cd; padding:6px 8px; border-radius:3px;">No magnet materials found in the current YAML (need rgb + magnetization block).</div>';
    } else {
        matList.innerHTML = magnetMaterials.map(mm => {
            const hex = '#' + mm.rgb.map(v => v.toString(16).padStart(2, '0')).join('');
            const pat = (mm.magnetization && mm.magnetization.pattern) || '?';
            const warn = mm.unresolvedPreset
                ? `<div style="color:#856404; background:#fff3cd; border-radius:3px; padding:2px 6px;
                        font-size:0.8125rem; margin:2px 0 4px 20px;">
                        preset "${mm.unresolvedPreset}" not found — direction previewed from the inline
                        pattern; select its material library before running the solver.</div>`
                : '';
            return `<div style="display:flex; align-items:center; gap:6px; margin-bottom:4px;">
                <div style="width:14px; height:14px; background:${hex}; border:1px solid #aaa;"></div>
                <span style="font-family:monospace; font-size:0.8125rem;">${hex}</span>
                <span style="color:#495057;">${mm.name}</span>
                <span style="color:#6c757d;">(${pat})</span>
            </div>${warn}`;
        }).join('');
    }
    document.getElementById('magPreviewStatus').textContent =
        `coord_system: ${AppState.magPreview.coordSystem}  ·  ${magnetMaterials.length} magnet material(s)`;
    // Show modal + attach zoom-pan (idempotent)
    document.getElementById('magnetizationPreviewModal').style.display = 'flex';
    attachZoomPan(
        document.getElementById('magPreviewContainer'),
        document.getElementById('magPreviewZoomStage'),
        {
            indicatorEl: document.getElementById('magPreviewZoomIndicator'),
            onScaleChange: () => { /* arrows are in image-coord space; no rescale needed */ },
        }
    );
    // Pixel rulers tracking the zoom-pan transform (idempotent).
    const magRulers = attachPixelRulers({
        topCanvas: document.getElementById('magPreviewRulerTop'),
        leftCanvas: document.getElementById('magPreviewRulerLeft'),
        containerEl: document.getElementById('magPreviewContainer'),
        stageEl: document.getElementById('magPreviewZoomStage'),
        imgEl: document.getElementById('magPreviewImg'),
    });
    // Load image into the preview + into a canvas for pixel sampling
    const imgEl = document.getElementById('magPreviewImg');
    await new Promise((resolve, reject) => {
        imgEl.onload = () => {
            // Mirror onto an off-screen canvas so we can read pixels.
            const canvas = document.createElement('canvas');
            canvas.width = imgEl.naturalWidth;
            canvas.height = imgEl.naturalHeight;
            const ctx = canvas.getContext('2d');
            ctx.drawImage(imgEl, 0, 0);
            AppState.magPreview.image = imgEl;
            try {
                AppState.magPreview.pixels = ctx.getImageData(0, 0, canvas.width, canvas.height);
            } catch (e) {
                AppState.magPreview.pixels = null;
            }
            const svg = document.getElementById('magPreviewOverlay');
            svg.setAttribute('viewBox', `0 0 ${imgEl.naturalWidth} ${imgEl.naturalHeight}`);
            resolve();
        };
        imgEl.onerror = () => reject(new Error('image load failed'));
        imgEl.src = `/uploads/${AppState.userId}/${AppState.uploadedImageFilename}?t=${Date.now()}`;
    });
    renderMagnetizationFieldOverlay();
    // Rulers need the final layout (image decoded + modal visible).
    if (magRulers) requestAnimationFrame(() => magRulers.redraw());
}

export function closeMagnetizationPreviewModal() {
    document.getElementById('magnetizationPreviewModal').style.display = 'none';
    AppState.magPreview.image = null;
    AppState.magPreview.pixels = null;
}

// Phase I: paint sampled M-vector arrows onto the modal's SVG overlay
// based on AppState.magPreview state. Cheap to re-run, so the user
// can tweak grid stride / arrow scale without reloading the image.
export function renderMagnetizationFieldOverlay() {
    const pix = AppState.magPreview.pixels;
    const mats = AppState.magPreview.materials || [];
    const svg = document.getElementById('magPreviewOverlay');
    if (!svg) return;
    if (!pix || mats.length === 0) {
        svg.innerHTML = '';
        return;
    }
    const W = pix.width, H = pix.height;
    const data = pix.data;
    const stride = Math.max(2, parseInt(document.getElementById('magPreviewStride').value, 10) || 12);
    const arrowScale = Math.max(0.1, parseFloat(document.getElementById('magPreviewArrowScale').value) || 1.0);
    const arrowLen = stride * 0.6 * arrowScale;
    const isPolar = (AppState.magPreview.coordSystem === 'polar');
    const dx = AppState.magPreview.dx || 1e-3;
    const dy = AppState.magPreview.dy || dx;
    // Index the magnet materials by packed RGB for O(1) per-pixel lookup.
    const matByRgb = new Map();
    for (const mm of mats) {
        const key = (mm.rgb[0] << 16) | (mm.rgb[1] << 8) | mm.rgb[2];
        matByRgb.set(key, mm);
    }
    const parts = [];
    let arrowCount = 0;
    for (let j = Math.floor(stride / 2); j < H; j += stride) {
        for (let i = Math.floor(stride / 2); i < W; i += stride) {
            const p = (j * W + i) * 4;
            const key = (data[p] << 16) | (data[p + 1] << 8) | data[p + 2];
            const mm = matByRgb.get(key);
            if (!mm) continue;
            // Convert image pixel (i, j) to the physical (x, y) in metres
            // that the solver evaluates patterns at.
            // Cartesian: image y is down, analysis y is up (the solver does
            // cv::flip), so flip j here too.
            // Polar: the warped strip's axes are (r, θ); the solver maps
            // image-up to +θ (horizontal r) / +r (vertical r) and evaluates
            // at the true rotor-frame point (r cosθ, r sinθ). Mirror that,
            // and remember θ so the resulting lab-frame vector can be
            // decomposed into strip-local (r̂, θ̂) components for display.
            let x_phys, y_phys, thetaAtPixel = 0;
            if (isPolar) {
                const mp = AppState.magPreview;
                let r_idx, th_idx, nR, nTh;
                if (mp.rOrientation === 'vertical') {
                    r_idx = H - 1 - j; th_idx = i; nR = H; nTh = W;
                } else {
                    r_idx = i; th_idx = H - 1 - j; nR = W; nTh = H;
                }
                const r_phys = mp.rStart + (mp.rEnd - mp.rStart) * (r_idx / Math.max(1, nR - 1));
                thetaAtPixel = mp.thetaRange * (th_idx / Math.max(1, nTh));
                x_phys = r_phys * Math.cos(thetaAtPixel);
                y_phys = r_phys * Math.sin(thetaAtPixel);
            } else {
                x_phys = i * dx;
                y_phys = (H - 1 - j) * dy;
            }
            const m = mm.magnetization;
            const cx = Number(m.cx) || 0;
            const cy = Number(m.cy) || 0;
            const r_local = Math.hypot(x_phys - cx, y_phys - cy);
            const theta_local = Math.atan2(y_phys - cy, x_phys - cx);
            // Use unit-circle-normalised r for polar_anisotropy so its
            // Kn-based Biot-Savart computation works regardless of
            // physical scale.
            const Rm_estimate = Math.max(r_local, 1e-9);
            const res = evalMagnetizationDirection(m, theta_local,
                r_local / (Number(m.R_pc) || Rm_estimate));
            if (!res) continue;
            let angle = res.angle_rad + (res.sign < 0 ? Math.PI : 0);
            if (isPolar) {
                // Lab-frame angle φ → strip-local: components (M_r, M_θ) =
                // (cos(φ−θ), sin(φ−θ)). Horizontal r: x_img = r̂, image-up = θ̂
                // → display angle = φ−θ. Vertical r: x_img = θ̂, image-up = r̂
                // → display angle = π/2 − (φ−θ).
                const rel = angle - thetaAtPixel;
                angle = (AppState.magPreview.rOrientation === 'vertical')
                    ? (Math.PI / 2 - rel) : rel;
            }
            // Render in IMAGE coords (y down) so the arrow visually
            // matches the image. Physical +y is image -y.
            const cos_a = Math.cos(angle);
            const sin_a = Math.sin(angle);
            const x_tip = i + arrowLen * cos_a;
            const y_tip = j - arrowLen * sin_a;   // flip y for SVG
            const colour = (res.sign >= 0) ? '#d63333' : '#3366cc';
            parts.push(`<line x1="${i}" y1="${j}" x2="${x_tip.toFixed(2)}" y2="${y_tip.toFixed(2)}" stroke="${colour}" stroke-width="${(stride * 0.08).toFixed(2)}" stroke-linecap="round" opacity="0.9"/>`);
            // Arrowhead triangle
            const ah = arrowLen * 0.33;
            const tail_x = x_tip - ah * cos_a;
            const tail_y = y_tip + ah * sin_a;   // image-coord flip
            const perp_x =  sin_a * ah * 0.5;
            const perp_y =  cos_a * ah * 0.5;
            parts.push(`<polygon points="${x_tip.toFixed(2)},${y_tip.toFixed(2)} ${(tail_x + perp_x).toFixed(2)},${(tail_y + perp_y).toFixed(2)} ${(tail_x - perp_x).toFixed(2)},${(tail_y - perp_y).toFixed(2)}" fill="${colour}" opacity="0.9"/>`);
            arrowCount++;
        }
    }
    svg.innerHTML = parts.join('');
    document.getElementById('magPreviewStatus').textContent =
        `coord_system: ${AppState.magPreview.coordSystem}  ·  ${mats.length} material(s)  ·  ${arrowCount} arrow(s) painted (stride=${stride}px${isPolar ? ', polar' : ''})`;
}
