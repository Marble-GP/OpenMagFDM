// Image properties and coordinate transform preview.
import { AppState } from '../core/state.js';
import { showStatus } from '../core/ui.js';
import { evalYamlNumber } from './yaml-templates.js';

// Inspect the loaded image: pixel + physical dimensions (pulled from the
// current YAML; sensible defaults when fields are missing), exact-RGB colour
// statistics matched against the YAML's materials, and a nearest-neighbour
// polar <-> cartesian transform preview (client-side canvas, no server call).

function imagePropsFmtM(v) {
    // metres -> readable mm / µm string
    if (!isFinite(v)) return '?';
    const mm = v * 1000;
    if (Math.abs(mm) >= 0.1 || mm === 0) return `${mm.toPrecision(4)} mm`;
    return `${(mm * 1000).toPrecision(4)} µm`;
}

function imagePropsEscape(s) {
    return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}

export function closeImagePropertiesModal() {
    document.getElementById('imagePropsModal').style.display = 'none';
}

export async function openImagePropertiesModal() {
    if (!AppState.uploadedImageFilename) {
        showStatus('solverStatus', 'Select an image first', 'error');
        return;
    }
    const modal = document.getElementById('imagePropsModal');
    modal.style.display = 'flex';
    document.getElementById('imagePropsDims').innerHTML = 'Loading…';
    document.getElementById('imagePropsColorTable').innerHTML = '';
    document.getElementById('imagePropsColorSummary').textContent = '';
    document.getElementById('imagePropsXformCaption').textContent = '';

    // Current YAML (best effort — missing/broken YAML falls back to defaults).
    let doc = {};
    try {
        doc = jsyaml.load(AppState.aceEditor ? AppState.aceEditor.getValue() : '') || {};
    } catch (_) { doc = {}; }

    // Load the image and mirror it onto the source canvas for pixel access.
    const img = new Image();
    try {
        await new Promise((resolve, reject) => {
            img.onload = resolve;
            img.onerror = () => reject(new Error('image load failed'));
            img.src = `/uploads/${AppState.userId}/${AppState.uploadedImageFilename}?t=${Date.now()}`;
        });
    } catch (err) {
        document.getElementById('imagePropsDims').innerHTML =
            `The image could not be read: ${imagePropsEscape(err.message)}`;
        return;
    }
    const W = img.naturalWidth, H = img.naturalHeight;
    const srcCanvas = document.getElementById('imagePropsSrcCanvas');
    srcCanvas.width = W; srcCanvas.height = H;
    const sctx = srcCanvas.getContext('2d');
    sctx.drawImage(img, 0, 0);
    let pix = null;
    try { pix = sctx.getImageData(0, 0, W, H); } catch (_) { pix = null; }

    // ---- Dimensions & representative physical sizes ----
    const isPolar = (doc.coordinate_system === 'polar');
    const lines = [];
    lines.push(`<b>${imagePropsEscape(AppState.uploadedImageFilename)}</b>, ${W} × ${H} px`);
    const pd = doc.polar_domain || {};
    const rOrient = (pd.r_orientation === 'vertical') ? 'vertical' : 'horizontal';
    const rs = evalYamlNumber(pd.r_start, 0);
    const re_ = evalYamlNumber(pd.r_end, 0.1);
    const thr = evalYamlNumber(pd.theta_range, 2 * Math.PI);
    if (isPolar) {
        const nR = (rOrient === 'vertical') ? H : W;
        const nTh = (rOrient === 'vertical') ? W : H;
        const dr = (re_ - rs) / Math.max(1, nR - 1);
        const dth = thr / Math.max(1, nTh);
        const defaulted = (pd.r_start == null || pd.r_end == null)
            ? ' (polar_domain is not complete: the defaults are used)' : '';
        lines.push(`coordinate_system: <b>polar</b>, r_orientation: ${rOrient}${defaulted}`);
        lines.push(`annulus: r = ${imagePropsFmtM(rs)} … ${imagePropsFmtM(re_)}` +
                   ` (radial depth ${imagePropsFmtM(re_ - rs)}), θ range = ${(thr * 180 / Math.PI).toFixed(1)}°`);
        lines.push(`resolution: Δr ≈ ${imagePropsFmtM(dr)}/px, Δθ ≈ ${(dth * 180 / Math.PI).toFixed(4)}°/px,` +
                   ` arc length @ mean radius ≈ ${imagePropsFmtM(dth * (rs + re_) / 2)}/px`);
    } else {
        const mesh = doc.mesh || {};
        const dx = evalYamlNumber(mesh.dx, 1e-3);
        const dy = evalYamlNumber(mesh.dy, dx);
        const defaulted = (mesh.dx == null)
            ? ' (no mesh: dx = dy = 1 mm is used)' : '';
        lines.push(`coordinate_system: <b>cartesian</b>${defaulted}`);
        lines.push(`mesh: dx = ${imagePropsFmtM(dx)}, dy = ${imagePropsFmtM(dy)}` +
                   `, in all ${imagePropsFmtM(W * dx)} × ${imagePropsFmtM(H * dy)}`);
    }
    document.getElementById('imagePropsDims').innerHTML = lines.join('<br>');

    // ---- Colour statistics (exact RGB, matched against YAML materials) ----
    if (pix) {
        const counts = new Map();
        const stride = (W * H > 6e6) ? 2 : 1;   // stay responsive on huge images
        let sampled = 0;
        for (let j = 0; j < H; j += stride) {
            for (let i = 0; i < W; i += stride) {
                const p = (j * W + i) * 4;
                const key = (pix.data[p] << 16) | (pix.data[p + 1] << 8) | pix.data[p + 2];
                counts.set(key, (counts.get(key) || 0) + 1);
                sampled++;
            }
        }
        // Materials in the YAML, by packed RGB, for name badges.
        const matByKey = new Map();
        for (const [name, props] of Object.entries(doc.materials || {})) {
            const rgb = props && props.rgb;
            if (Array.isArray(rgb) && rgb.length >= 3) {
                matByKey.set(((rgb[0] & 255) << 16) | ((rgb[1] & 255) << 8) | (rgb[2] & 255), name);
            }
        }
        const sorted = [...counts.entries()].sort((a, b) => b[1] - a[1]);
        const TOP = 30;
        const rows = [];
        rows.push('<table><tr><th>Colour</th><th>RGB</th><th class="number">Pixels</th><th class="number">Share</th>' +
            '<th>Material in the configuration</th></tr>');
        for (const [key, n] of sorted.slice(0, TOP)) {
            const r = (key >> 16) & 255, g = (key >> 8) & 255, b = key & 255;
            const hex = '#' + [r, g, b].map(v => v.toString(16).padStart(2, '0')).join('');
            const share = (100 * n / sampled).toFixed(2);
            const mat = matByKey.get(key);
            rows.push(`<tr><td><span class="swatch" style="background:${hex}; vertical-align:-3px;"></span> <code>${hex}</code></td>` +
                `<td><code>${r}, ${g}, ${b}</code></td><td class="number">${(n * stride * stride).toLocaleString()}</td>` +
                `<td class="number">${share} %</td><td>${mat ? imagePropsEscape(mat) : '<span class="quiet">none</span>'}</td></tr>`);
        }
        rows.push('</table>');
        document.getElementById('imagePropsColorTable').innerHTML = rows.join('');
        document.getElementById('imagePropsColorSummary').textContent =
            `${counts.size.toLocaleString()} in all` + (counts.size > TOP ? `, the ${TOP} largest are shown` : '') +
            (stride > 1 ? `, counted at every ${stride}nd pixel` : '');
    } else {
        document.getElementById('imagePropsColorTable').innerHTML =
            '<p class="page-intro">This browser does not let the page read the pixels.</p>';
    }

    // ---- Coordinate-transform preview ----
    if (pix) {
        renderImagePropsTransform(pix, { isPolar, rs, re_, thr, rOrient });
    }
}

// Nearest-neighbour coordinate-transform preview.
// polar strip -> wrapped annulus (what the machine section looks like), or
// cartesian section -> unwrapped strip (what the polar solver would see).
// Conventions mirror the solver: image-up is +θ (horizontal r) / +r (vertical).
function renderImagePropsTransform(pix, geo) {
    const W = pix.width, H = pix.height;
    const dst = document.getElementById('imagePropsDstCanvas');
    const label = document.getElementById('imagePropsDstLabel');
    const caption = document.getElementById('imagePropsXformCaption');
    const dctx = dst.getContext('2d');

    const sample = (x, y) => {
        const i = Math.round(x), j = Math.round(y);
        if (i < 0 || i >= W || j < 0 || j >= H) return null;
        const p = (j * W + i) * 4;
        return [pix.data[p], pix.data[p + 1], pix.data[p + 2], pix.data[p + 3]];
    };

    if (geo.isPolar) {
        // Wrap the (r, θ) strip back into an annulus.
        label.textContent = 'As the machine looks';
        const S = 560;
        dst.width = S; dst.height = S;
        const out = dctx.createImageData(S, S);
        const rEndPx = S / 2 - 2;
        const nR = (geo.rOrient === 'vertical') ? H : W;
        const nTh = (geo.rOrient === 'vertical') ? W : H;
        for (let y = 0; y < S; y++) {
            for (let x = 0; x < S; x++) {
                const xc = x - S / 2 + 0.5;
                const yc = (S / 2 - y) - 0.5;   // canvas y down -> physical y up
                const rr = Math.hypot(xc, yc) / rEndPx * geo.re_;
                if (rr < geo.rs || rr > geo.re_) continue;
                let th = Math.atan2(yc, xc);
                if (th < 0) th += 2 * Math.PI;
                if (th > geo.thr) continue;     // sector models: leave the rest empty
                const rIdx = (rr - geo.rs) / Math.max(1e-30, geo.re_ - geo.rs) * (nR - 1);
                const thIdx = th / geo.thr * nTh;
                let sx, sy;
                if (geo.rOrient === 'vertical') { sx = thIdx; sy = H - 1 - rIdx; }
                else { sx = rIdx; sy = H - 1 - thIdx; }
                const c = sample(sx, sy);
                if (!c) continue;
                const q = (y * S + x) * 4;
                out.data[q] = c[0]; out.data[q + 1] = c[1]; out.data[q + 2] = c[2]; out.data[q + 3] = 255;
            }
        }
        dctx.putImageData(out, 0, 0);
        caption.textContent = `with polar_domain of the configuration, r from ${imagePropsFmtM(geo.rs)} to ${imagePropsFmtM(geo.re_)}`;
    } else {
        // Unwrap the section into a (r, θ) strip. Geometry defaults: centre =
        // image centre, r_out = min(W, H)/2 (no YAML fields describe this for
        // a cartesian run, so this is a visual aid, not a measurement).
        label.textContent = 'Unrolled to r and θ';
        const cx = W / 2, cy = H / 2;
        const rOutPx = Math.min(W, H) / 2;
        const rInPx = 0;
        const Wo = 280, Ho = 720;
        dst.width = Wo; dst.height = Ho;
        const out = dctx.createImageData(Wo, Ho);
        for (let j = 0; j < Ho; j++) {
            const th = 2 * Math.PI * (Ho - 1 - j) / Ho;   // image-up = +θ
            const cth = Math.cos(th), sth = Math.sin(th);
            for (let i = 0; i < Wo; i++) {
                const rPx = rInPx + (rOutPx - rInPx) * i / (Wo - 1);
                const sx = cx + rPx * cth;
                const sy = cy - rPx * sth;   // canvas y down
                const c = sample(sx, sy);
                if (!c) continue;
                const q = (j * Wo + i) * 4;
                out.data[q] = c[0]; out.data[q + 1] = c[1]; out.data[q + 2] = c[2]; out.data[q + 3] = 255;
            }
        }
        dctx.putImageData(out, 0, 0);
        caption.textContent = 'about the middle of the image; Unroll to polar takes the true centre';
    }
}
