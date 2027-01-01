// Magnetization controls of Detect Colors.
import { AppState } from '../core/state.js';
import { regenerateDetectYamlPreview } from './detect-colors.js';

// Phase D.7: visibility of the per-pattern parameter group within a
// chip's magnetization row. Called on render and whenever the user
// changes the pattern dropdown.
function showMagPatternParams(item, hex, pattern) {
    const map = {
        parallel:           `parallel-${hex}`,
        radial:             `radial-${hex}`,
        tangential:         `radial-${hex}`,   // shares cx/cy + direction with radial
        halbach_continuous: `halbach-${hex}`,
        polar_anisotropy:   `polar-${hex}`,
        radial_array:       `radialArray-${hex}`,
        parallel_array:     `parallelArray-${hex}`,
        custom:             `custom-${hex}`,
    };
    const target = map[pattern];
    item.querySelectorAll('[data-mag-params]').forEach(el => {
        el.style.display = (el.dataset.magParams === target) ? 'inline-flex' : 'none';
    });
}

// Phase D.7: push the current magnetization sub-state into the visible
// inputs. Called after a render so freshly-created controls show the
// persisted values.
export function applyMagnetizationStateToControls(item, hex, m) {
    if (!item || !m) return;
    showMagPatternParams(item, hex, m.pattern);
    const setVal = (role, v) => {
        const el = item.querySelector(`[data-role="${role}"][data-detect-hex="${hex}"]`);
        if (el) el.value = (v == null) ? '' : v;
    };
    const setSel = (role, v) => {
        const el = item.querySelector(`[data-role="${role}"][data-detect-hex="${hex}"]`);
        if (el) el.value = v;
    };
    setSel('magPattern', m.pattern);
    setVal('magAngle', m.angle);
    setVal('magCx', m.cx);
    setVal('magCy', m.cy);
    setVal('magP',  m.p);
    setVal('magOffset', m.orientation_offset);
    setVal('magCx2', m.cx);
    setVal('magCy2', m.cy);
    setVal('magP3', m.p);
    setVal('magKn', m.Kn);
    setVal('magOffset3', m.orientation_offset);
    setVal('magCx3', m.cx);
    setVal('magCy3', m.cy);
    setVal('magMx', m.Mx);
    setVal('magMy', m.My);
    // Phase E.4: direction radios (shared radial/tangential) + array
    // patterns.
    item.querySelectorAll(`input[data-role="magDir"][data-detect-hex="${hex}"]`).forEach(r => {
        r.checked = (r.value === (m.direction || 'outward'));
    });
    item.querySelectorAll(`input[data-role="magDirArr"][data-detect-hex="${hex}"]`).forEach(r => {
        r.checked = (r.value === (m.direction || 'outward'));
    });
    item.querySelectorAll(`input[data-role="magDirParr"][data-detect-hex="${hex}"]`).forEach(r => {
        r.checked = (r.value === (m.direction || 'outward'));
    });
    setSel('magDirHalbach', m.direction || 'outward');
    setSel('magFieldSide', m.field_side || 'inside');
    setVal('magPArr', m.p);
    setVal('magCxArr', m.cx);
    setVal('magCyArr', m.cy);
    setVal('magOffsetArr', m.orientation_offset);
    setVal('magPParr', m.p);
    setVal('magAngleParr', m.angle);
    setVal('magCxParr', m.cx);
    setVal('magCyParr', m.cy);
    setVal('magOffsetParr', m.orientation_offset);
}

// Phase D.7: wire all the magnetization controls in the chip grid.
// One listener per data-role; updates the per-chip magnetization
// sub-state and re-renders the YAML preview.
export function bindMagnetizationControls(grid) {
    const updateNum = (el, key) => {
        const hex = el.dataset.detectHex;
        const a = AppState.detectAssign[hex];
        if (!a || !a.magnetization) return;
        const v = Number(el.value);
        a.magnetization[key] = Number.isFinite(v) ? v : 0;
        regenerateDetectYamlPreview();
    };
    // Phase G: dedicated p handler. After updating p, reseed the
    // cardinal-aligned offset default so dragging p around keeps the
    // sector boundaries cardinal-aligned until the user takes
    // explicit control of the offset.
    const updateP = (el) => {
        const hex = el.dataset.detectHex;
        const a = AppState.detectAssign[hex];
        if (!a || !a.magnetization) return;
        const v = Number(el.value);
        a.magnetization.p = Number.isFinite(v) ? Math.max(1, Math.round(v)) : 1;
        reseedOffsetIfAuto(a);
        const item = el.closest('[data-magnet-row]') ?
            el.closest('[data-magnet-row]').parentElement : el.parentElement;
        applyMagnetizationStateToControls(item, hex, a.magnetization);
        regenerateDetectYamlPreview();
    };
    // Phase G: dedicated offset handler. The very act of the user
    // typing in any of the offset inputs sets _offset_explicit so
    // subsequent pattern / p edits don't clobber their value.
    const updateOffset = (el) => {
        const hex = el.dataset.detectHex;
        const a = AppState.detectAssign[hex];
        if (!a || !a.magnetization) return;
        const v = Number(el.value);
        a.magnetization.orientation_offset = Number.isFinite(v) ? v : 0;
        a.magnetization._offset_explicit = true;
        regenerateDetectYamlPreview();
    };
    const updateStr = (el, key) => {
        const hex = el.dataset.detectHex;
        const a = AppState.detectAssign[hex];
        if (!a || !a.magnetization) return;
        a.magnetization[key] = el.value;
        regenerateDetectYamlPreview();
    };
    grid.querySelectorAll('select[data-role="magPattern"]').forEach(el => {
        el.addEventListener('change', () => {
            const hex = el.dataset.detectHex;
            const a = AppState.detectAssign[hex];
            if (!a) return;
            a.magnetization.pattern = el.value;
            // Phase G: switching INTO a sector pattern reseeds the
            // orientation_offset to the cardinal default unless the
            // user has explicitly typed a value.
            reseedOffsetIfAuto(a);
            const item = el.closest('[data-magnet-row]') ?
                el.closest('[data-magnet-row]').parentElement : el.parentElement;
            showMagPatternParams(item, hex, el.value);
            applyMagnetizationStateToControls(item, hex, a.magnetization);
            regenerateDetectYamlPreview();
        });
    });
    // angle (parallel)
    grid.querySelectorAll('input[data-role="magAngle"]').forEach(el =>
        el.addEventListener('input', () => updateNum(el, 'angle')));
    // cx, cy (radial / tangential — shared inputs)
    grid.querySelectorAll('input[data-role="magCx"]').forEach(el =>
        el.addEventListener('input', () => updateNum(el, 'cx')));
    grid.querySelectorAll('input[data-role="magCy"]').forEach(el =>
        el.addEventListener('input', () => updateNum(el, 'cy')));
    // halbach: p / offset / cx / cy
    grid.querySelectorAll('input[data-role="magP"]').forEach(el =>
        el.addEventListener('input', () => updateP(el)));
    grid.querySelectorAll('input[data-role="magOffset"]').forEach(el =>
        el.addEventListener('input', () => updateOffset(el)));
    grid.querySelectorAll('input[data-role="magCx2"]').forEach(el =>
        el.addEventListener('input', () => updateNum(el, 'cx')));
    grid.querySelectorAll('input[data-role="magCy2"]').forEach(el =>
        el.addEventListener('input', () => updateNum(el, 'cy')));
    grid.querySelectorAll('select[data-role="magFieldSide"]').forEach(el =>
        el.addEventListener('change', () => updateStr(el, 'field_side')));
    grid.querySelectorAll('select[data-role="magDirHalbach"]').forEach(el =>
        el.addEventListener('change', () => updateStr(el, 'direction')));
    // polar_anisotropy: p / Kn / offset / cx / cy
    grid.querySelectorAll('input[data-role="magP3"]').forEach(el =>
        el.addEventListener('input', () => updateP(el)));
    grid.querySelectorAll('input[data-role="magKn"]').forEach(el =>
        el.addEventListener('input', () => updateNum(el, 'Kn')));
    grid.querySelectorAll('input[data-role="magOffset3"]').forEach(el =>
        el.addEventListener('input', () => updateOffset(el)));
    grid.querySelectorAll('input[data-role="magCx3"]').forEach(el =>
        el.addEventListener('input', () => updateNum(el, 'cx')));
    grid.querySelectorAll('input[data-role="magCy3"]').forEach(el =>
        el.addEventListener('input', () => updateNum(el, 'cy')));
    // custom expressions
    grid.querySelectorAll('input[data-role="magMx"]').forEach(el =>
        el.addEventListener('input', () => updateStr(el, 'Mx')));
    grid.querySelectorAll('input[data-role="magMy"]').forEach(el =>
        el.addEventListener('input', () => updateStr(el, 'My')));
    // Phase E.4: direction radios (radial / tangential share `magDir`,
    // array patterns each have their own role since they're separate
    // visible groups but write to the same state field).
    const wireDirRadios = (role) => {
        grid.querySelectorAll(`input[data-role="${role}"]`).forEach(el => {
            el.addEventListener('change', () => {
                if (!el.checked) return;
                const a = AppState.detectAssign[el.dataset.detectHex];
                if (!a || !a.magnetization) return;
                a.magnetization.direction = el.value;
                regenerateDetectYamlPreview();
            });
        });
    };
    wireDirRadios('magDir');
    wireDirRadios('magDirArr');
    wireDirRadios('magDirParr');
    // Phase E.4: array-pattern-specific param inputs. They share the
    // same magnetization state fields as the polar / halbach controls
    // (p, cx, cy, orientation_offset, angle) so multiple inputs can
    // bind to the same key — that's intentional, the UI just exposes
    // the parameter under whichever pattern is currently visible.
    grid.querySelectorAll('input[data-role="magPArr"]').forEach(el =>
        el.addEventListener('input', () => updateP(el)));
    grid.querySelectorAll('input[data-role="magCxArr"]').forEach(el =>
        el.addEventListener('input', () => updateNum(el, 'cx')));
    grid.querySelectorAll('input[data-role="magCyArr"]').forEach(el =>
        el.addEventListener('input', () => updateNum(el, 'cy')));
    grid.querySelectorAll('input[data-role="magOffsetArr"]').forEach(el =>
        el.addEventListener('input', () => updateOffset(el)));
    grid.querySelectorAll('input[data-role="magPParr"]').forEach(el =>
        el.addEventListener('input', () => updateP(el)));
    grid.querySelectorAll('input[data-role="magAngleParr"]').forEach(el =>
        el.addEventListener('input', () => updateNum(el, 'angle')));
    grid.querySelectorAll('input[data-role="magCxParr"]').forEach(el =>
        el.addEventListener('input', () => updateNum(el, 'cx')));
    grid.querySelectorAll('input[data-role="magCyParr"]').forEach(el =>
        el.addEventListener('input', () => updateNum(el, 'cy')));
    grid.querySelectorAll('input[data-role="magOffsetParr"]').forEach(el =>
        el.addEventListener('input', () => updateOffset(el)));
}

// Phase D.7: initial magnetization sub-state for a chip. Parameters are
// kept so toggling pattern doesn't lose values. Defaults follow
// Kano 2025 §3.2 (Kn=1.6 → near-sinusoidal gap density, THD<1%).
export function defaultMagnetizationState() {
    return {
        pattern: 'parallel',
        angle: 0,           // [deg]
        p: 4,               // Phase J: number of poles (4-pole machine default)
        Kn: 1.6,            // = R_pc / Rm
        cx: 0,              // [m]
        cy: 0,              // [m]
        orientation_offset: 0,  // [deg] -- auto-seeded to -180/p when a
                                //         sector pattern is first picked
        // Phase G: false until the user types in the offset input directly.
        // When false, switching pattern / editing p re-applies the
        // cardinal-aligned -180/(2p) default. Once the user has set an
        // explicit offset we stop overwriting it.
        _offset_explicit: false,
        direction: 'outward',
        field_side: 'inside',   // halbach_continuous
        Mx: '',             // tinyexpr expression
        My: '',
    };
}

// Phase G: patterns whose magnetisation structure is defined in terms
// of pole sectors. For these the natural cardinal-aligned default is
// orientation_offset = -180°/(2p) (sector 0 centred on θ=0).
const SECTOR_PATTERNS = new Set([
    'halbach_continuous', 'polar_anisotropy', 'radial_array', 'parallel_array',
]);

// Phase G: recompute orientation_offset to its cardinal-aligned default
// for the current pattern + p, unless the user has explicitly set the
// offset (_offset_explicit = true). Called from the pattern dropdown
// change handler and from every p input handler.
export function reseedOffsetIfAuto(assign) {
    const m = assign && assign.magnetization;
    if (!m || m._offset_explicit) return;
    if (!SECTOR_PATTERNS.has(m.pattern)) return;
    // Phase J: p = poles; sector 0 centred on θ=0 wants -180/p.
    const p = Math.max(1, Math.round(Number(m.p) || 1));
    m.orientation_offset = -180 / p;
}

// Phase D.7: classify whether a library entry (preset or material) is a
// permanent magnet, i.e., whether the per-chip magnetization UI should
// be shown when this entry is the kind selection. Checks:
//   1. an explicit magnetization block with Br or Hc
//   2. a B-H array containing a non-zero B at H=0 (any format)
export function isMagnetMaterial(props) {
    if (!props || typeof props !== 'object') return false;
    const m = props.magnetization;
    if (m && typeof m === 'object' && (m.Br != null || m.Hc != null)) return true;
    const bh = props['B-H'];
    if (Array.isArray(bh) && bh.length === 2 && Array.isArray(bh[0]) && Array.isArray(bh[1])) {
        const H = bh[0], B = bh[1];
        for (let i = 0; i < H.length && i < B.length; i++) {
            if (Math.abs(Number(H[i]) || 0) < 1e-6 && Math.abs(Number(B[i]) || 0) > 1e-9) {
                return true;
            }
        }
    }
    return false;
}

// Phase D.7: physical-coordinate context from Polar Preprocess (if any
// detection has been run) used to suggest cx/cy and R_pc defaults.
// Returns { dx_per_px, cx_phys, cy_phys, Rm_phys, polar_origin } or
// nulls when the modal hasn't been run.
function detectMagnetizationContext() {
    const pp = AppState.polarPreprocess;
    if (!pp || !pp.detection) {
        return { dx_per_px: 0, cx_phys: 0, cy_phys: 0, Rm_phys: 0, polar_origin: false };
    }
    const cur = pp.current || {};
    const det = pp.detection || {};
    const r_outer_px = (cur.r_outer_px > 0) ? cur.r_outer_px : (det.r_outer_px || 0);
    const r_outer_m  = (cur.r_outer_physical > 0) ? cur.r_outer_physical : 1.0;
    const dx_per_px = (r_outer_px > 0) ? (r_outer_m / r_outer_px) : 0;
    // For polar save target the warp re-centres on the rotor axis so
    // (cx, cy) = (0, 0) is the physically correct default. For
    // cartesian save the rotor centre stays at its image-px position
    // multiplied by the auto-derived dx.
    const polar_origin = (cur.save_as === 'polar');
    const cx_phys = polar_origin ? 0 : (cur.center_x || det.center_x || 0) * dx_per_px;
    const cy_phys = polar_origin ? 0 : (cur.center_y || det.center_y || 0) * dx_per_px;
    return { dx_per_px, cx_phys, cy_phys, Rm_phys: r_outer_m, polar_origin };
}

// Phase H: evaluate the magnetisation direction at a normalised polar
// position (theta_rad, r_norm) in the magnet's reference frame. The
// preview SVG works on a unit-circle schematic so cx/cy are implicitly
// (0,0) and r_norm is normalised to the magnet outer radius. Returns
// { angle_rad, sign } — `sign` is the alternating-pole sign factor and
// the renderer translates it into either an arrow flip (180°) or a
// colour change so the user can visually trace the N/S layout.
export function evalMagnetizationDirection(m, theta_rad, r_norm) {
    if (!m || !m.pattern) return { angle_rad: 0, sign: 1 };
    const orient_rad = (Number(m.orientation_offset) || 0) * Math.PI / 180;
    const dirSign = (m.direction === 'inward') ? -1 : 1;
    if (m.pattern === 'parallel') {
        return { angle_rad: (Number(m.angle) || 0) * Math.PI / 180, sign: 1 };
    }
    if (m.pattern === 'radial') {
        return { angle_rad: theta_rad, sign: dirSign };
    }
    if (m.pattern === 'tangential') {
        return { angle_rad: theta_rad + Math.PI / 2, sign: dirSign };
    }
    if (m.pattern === 'halbach_continuous') {
        // M turns by p/2 rounds against the radius: forwards for a field
        // inside the ring, backwards for one outside. It is radial at the
        // middle of the first pole, which begins at the offset.
        const p = Math.max(1, Math.round(Number(m.p) || 1));
        const turn = (m.field_side === 'outside' ? -1 : 1) * p / 2;
        return { angle_rad: theta_rad + turn * (theta_rad - orient_rad - Math.PI / p), sign: dirSign };
    }
    if (m.pattern === 'radial_array' || m.pattern === 'parallel_array') {
        // Phase J: p sectors of 2π/p each.
        const p = Math.max(1, Math.round(Number(m.p) || 1));
        const twopi = 2 * Math.PI;
        let theta_pos = theta_rad - orient_rad;
        theta_pos = ((theta_pos % twopi) + twopi) % twopi;
        const pole_span = twopi / p;
        let k_pole = Math.floor(theta_pos / pole_span);
        if (k_pole < 0) k_pole = 0;
        if (k_pole >= p) k_pole = p - 1;
        const sign = ((k_pole % 2) === 0) ? dirSign : -dirSign;
        if (m.pattern === 'radial_array') {
            return { angle_rad: theta_rad, sign };
        }
        const angle_mid = (k_pole + 0.5) * pole_span + orient_rad
                        + (Number(m.angle) || 0) * Math.PI / 180;
        return { angle_rad: angle_mid, sign };
    }
    if (m.pattern === 'polar_anisotropy') {
        // Phase J: p OJ centres on the pitch circle.
        const p = Math.max(1, Math.round(Number(m.p) || 1));
        const Kn = (Number(m.Kn) > 0) ? Number(m.Kn) : 1.6;
        const x = r_norm * Math.cos(theta_rad);
        const y = r_norm * Math.sin(theta_rad);
        let Bx = 0, By = 0;
        for (let k = 0; k < p; k++) {
            const theta_k = 2 * Math.PI * k / p + orient_rad;
            const sgn = (k % 2 === 0) ? 1 : -1;
            const dx_w = x - Kn * Math.cos(theta_k);
            const dy_w = y - Kn * Math.sin(theta_k);
            const r2 = dx_w * dx_w + dy_w * dy_w;
            if (r2 < 1e-20) continue;
            Bx += sgn * (-dy_w) / r2;
            By += sgn * dx_w / r2;
        }
        const norm = Math.hypot(Bx, By);
        return {
            angle_rad: norm > 1e-12 ? Math.atan2(By, Bx) : 0,
            sign: 1,
        };
    }
    // custom: cannot eval without a tinyexpr runtime in browser — flat
    // schematic so the preview at least shows something.
    return { angle_rad: 0, sign: 1 };
}

// Phase H: draw a compact schematic of the magnetisation vector field
// into the chip's `<svg class="mag-preview">`. Red arrows mark sign=+1
// (N-out / outward / pole 0 + direction), blue arrows sign=-1
// (S-out / inward / alternating poles). Sector boundary dotted lines
// are drawn for the discrete array patterns so the user can read off
// the pole geometry at a glance.
export function renderMagnetizationPreview(svg, m) {
    if (!svg) return;
    const W = 80, H = 80;
    const r_view = 1.18;
    const scale = W / (2 * r_view);
    // SVG y-axis is down; mathematical θ=90° should appear UP. The
    // outer <g> applies scale(1, -1) on y so cos/sin renders match the
    // standard polar convention.
    const parts = [];
    parts.push(`<g transform="translate(${W/2},${H/2}) scale(${scale},${-scale})">`);
    parts.push('<circle cx="0" cy="0" r="1" fill="#fafafa" stroke="#aaa" stroke-width="0.02"/>');
    if (!m || !m.pattern) {
        parts.push('</g>');
        svg.innerHTML = parts.join('');
        return;
    }
    // Sector boundaries for the discrete patterns. Phase J: p sectors.
    if (m.pattern === 'radial_array' || m.pattern === 'parallel_array') {
        const orient_rad = (Number(m.orientation_offset) || 0) * Math.PI / 180;
        const p = Math.max(1, Math.round(Number(m.p) || 1));
        for (let k = 0; k < p; k++) {
            const theta_k = 2 * Math.PI * k / p + orient_rad;
            const x = 1.05 * Math.cos(theta_k);
            const y = 1.05 * Math.sin(theta_k);
            parts.push(`<line x1="0" y1="0" x2="${x.toFixed(3)}" y2="${y.toFixed(3)}" stroke="#c8c8c8" stroke-width="0.015" stroke-dasharray="0.05,0.04"/>`);
        }
    }
    // For polar_anisotropy, show the p OJ centres. Phase J.
    if (m.pattern === 'polar_anisotropy') {
        const orient_rad = (Number(m.orientation_offset) || 0) * Math.PI / 180;
        const p = Math.max(1, Math.round(Number(m.p) || 1));
        const Kn = (Number(m.Kn) > 0) ? Number(m.Kn) : 1.6;
        for (let k = 0; k < p; k++) {
            const theta_k = 2 * Math.PI * k / p + orient_rad;
            const cx = Kn * Math.cos(theta_k);
            const cy = Kn * Math.sin(theta_k);
            if (Math.hypot(cx, cy) < r_view * 1.5) {
                const fill = (k % 2 === 0) ? '#d63333' : '#3366cc';
                parts.push(`<circle cx="${cx.toFixed(3)}" cy="${cy.toFixed(3)}" r="0.05" fill="${fill}"/>`);
            }
        }
    }
    // Sample arrows around the unit circle.
    const r_sample = 0.62;
    const arrowLen = 0.24;
    const useDense = (m.pattern === 'halbach_continuous' || m.pattern === 'polar_anisotropy');
    const nSamples = useDense ? 16 : 12;
    for (let i = 0; i < nSamples; i++) {
        const theta_deg = i * 360 / nSamples;
        const theta_rad = theta_deg * Math.PI / 180;
        const px = r_sample * Math.cos(theta_rad);
        const py = r_sample * Math.sin(theta_rad);
        const res = evalMagnetizationDirection(m, theta_rad, r_sample);
        const angle = res.angle_rad + (res.sign < 0 ? Math.PI : 0);
        const x2 = px + arrowLen * Math.cos(angle);
        const y2 = py + arrowLen * Math.sin(angle);
        const colour = (res.sign >= 0) ? '#d63333' : '#3366cc';
        parts.push(`<line x1="${px.toFixed(3)}" y1="${py.toFixed(3)}" x2="${x2.toFixed(3)}" y2="${y2.toFixed(3)}" stroke="${colour}" stroke-width="0.035"/>`);
        // Arrowhead — small triangle at the tip.
        const ah = 0.08;
        const cosA = Math.cos(angle), sinA = Math.sin(angle);
        const tailX = x2 - ah * cosA;
        const tailY = y2 - ah * sinA;
        const perpX = -sinA * (ah * 0.5);
        const perpY =  cosA * (ah * 0.5);
        parts.push(`<polygon points="${x2.toFixed(3)},${y2.toFixed(3)} ${(tailX + perpX).toFixed(3)},${(tailY + perpY).toFixed(3)} ${(tailX - perpX).toFixed(3)},${(tailY - perpY).toFixed(3)}" fill="${colour}"/>`);
    }
    parts.push('</g>');
    svg.innerHTML = parts.join('');
}

// Phase D.7: emit a magnetization: block at the given indent for the
// per-chip state. Pattern-specific fields are emitted; Kn is converted
// to R_pc using the Polar Preprocess context (Rm). Inline comments
// reference the Kano 2025 §3.2 framing where relevant so users can
// trace the parameter meaning back to the paper.
export function appendMagnetizationBlock(lines, indent, m) {
    if (!m || !m.pattern) return;
    lines.push(`${indent}magnetization:`);
    const sub = `${indent}  `;
    lines.push(`${sub}pattern: ${m.pattern}`);
    const dir = (m.direction === 'inward') ? 'inward' : 'outward';
    if (m.pattern === 'parallel') {
        lines.push(`${sub}angle: ${Number(m.angle) || 0}`);
    } else if (m.pattern === 'radial' || m.pattern === 'tangential') {
        lines.push(`${sub}cx: ${Number(m.cx) || 0}`);
        lines.push(`${sub}cy: ${Number(m.cy) || 0}`);
        // Phase E.4: emit direction only when non-default so backward-
        // compatible YAML stays minimal for the common outward case.
        if (dir !== 'outward') lines.push(`${sub}direction: ${dir}`);
    } else if (m.pattern === 'halbach_continuous') {
        lines.push(`${sub}p: ${Math.max(1, Math.round(Number(m.p) || 1))}`);
        lines.push(`${sub}field_side: ${m.field_side === 'outside' ? 'outside' : 'inside'}    # the side of the ring with the field`);
        // Always named: without it the direction of a preset would stay in force.
        lines.push(`${sub}direction: ${dir}    # of the first pole`);
        lines.push(`${sub}cx: ${Number(m.cx) || 0}`);
        lines.push(`${sub}cy: ${Number(m.cy) || 0}`);
        if (Number(m.orientation_offset) !== 0) {
            lines.push(`${sub}orientation_offset: ${Number(m.orientation_offset)}`);
        }
    } else if (m.pattern === 'polar_anisotropy') {
        const ctx = detectMagnetizationContext();
        const Rm = ctx.Rm_phys || 1.0;
        const Kn = (Number(m.Kn) > 0) ? Number(m.Kn) : 1.6;
        const R_pc = Kn * Rm;
        lines.push(`${sub}p: ${Math.max(1, Math.round(Number(m.p) || 1))}`);
        lines.push(`${sub}# R_pc sets where the polar-anisotropy pattern is anchored; Kn=${Kn} is a starting point.`);
        lines.push(`${sub}R_pc: ${R_pc}`);
        lines.push(`${sub}cx: ${Number(m.cx) || 0}`);
        lines.push(`${sub}cy: ${Number(m.cy) || 0}`);
        if (Number(m.orientation_offset) !== 0) {
            lines.push(`${sub}orientation_offset: ${Number(m.orientation_offset)}`);
        }
    } else if (m.pattern === 'radial_array') {
        lines.push(`${sub}p: ${Math.max(1, Math.round(Number(m.p) || 1))}`);
        lines.push(`${sub}cx: ${Number(m.cx) || 0}`);
        lines.push(`${sub}cy: ${Number(m.cy) || 0}`);
        lines.push(`${sub}direction: ${dir}    # pole 0 is ${dir}-pointing; alternates per sector`);
        if (Number(m.orientation_offset) !== 0) {
            lines.push(`${sub}orientation_offset: ${Number(m.orientation_offset)}`);
        }
    } else if (m.pattern === 'parallel_array') {
        lines.push(`${sub}p: ${Math.max(1, Math.round(Number(m.p) || 1))}`);
        lines.push(`${sub}angle: ${Number(m.angle) || 0}    # extra rotation off sector mid-axis`);
        lines.push(`${sub}cx: ${Number(m.cx) || 0}`);
        lines.push(`${sub}cy: ${Number(m.cy) || 0}`);
        lines.push(`${sub}direction: ${dir}    # pole 0 sign; alternates per sector`);
        if (Number(m.orientation_offset) !== 0) {
            lines.push(`${sub}orientation_offset: ${Number(m.orientation_offset)}`);
        }
    } else if (m.pattern === 'custom') {
        if (m.Mx) lines.push(`${sub}Mx: "${String(m.Mx).replace(/"/g, '\\"')}"`);
        if (m.My) lines.push(`${sub}My: "${String(m.My).replace(/"/g, '\\"')}"`);
    }
}

// Phase D.7: pull library magnetization defaults (if any) into the
// per-chip state when a magnet preset is freshly picked. Non-destructive:
// keeps any field the user already edited.
export function seedMagnetizationFromLibrary(assign, libProps) {
    const m = assign.magnetization;
    if (!m) return;
    // Apply Polar Preprocess context defaults first so library values can
    // still override them (the user's library is the authoritative
    // source, the Polar Preprocess is just a sensible fallback for the
    // rotor centre when the library didn't say).
    const ctx = detectMagnetizationContext();
    if (m.cx === 0) m.cx = ctx.cx_phys;
    if (m.cy === 0) m.cy = ctx.cy_phys;
    const lm = libProps && libProps.magnetization;
    // What the magnet picked before gave does not stay for one that does not name it.
    const before = m._library || {};
    m._library = {};
    for (const [key, values] of [['direction', ['outward', 'inward']], ['field_side', ['inside', 'outside']]]) {
        if (values.includes(lm?.[key])) m[key] = m._library[key] = lm[key];
        else if (before[key] && m[key] === before[key]) m[key] = values[0];
    }
    if (!lm) return;
    if (lm.pattern && m.pattern === 'parallel' && lm.pattern !== 'parallel') {
        m.pattern = lm.pattern;
    }
    if (lm.angle != null && m.angle === 0) m.angle = Number(lm.angle) || 0;
    if (lm.p != null && m.p === 4) m.p = Math.max(1, Math.round(Number(lm.p) || 4));
    if (lm.cx != null) m.cx = Number(lm.cx) || 0;
    if (lm.cy != null) m.cy = Number(lm.cy) || 0;
    if (lm.orientation_offset != null && m.orientation_offset === 0) {
        m.orientation_offset = Number(lm.orientation_offset) || 0;
    }
    if (lm.R_pc != null && ctx.Rm_phys > 0) {
        m.Kn = Number(lm.R_pc) / ctx.Rm_phys;
    }
}
