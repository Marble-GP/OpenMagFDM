// Detect Colors: material settings from the colours of the image.
import { AppState } from '../core/state.js';
import { showStatus } from '../core/ui.js';
import { switchTab } from '../router.js';
import {
    appendMagnetizationBlock, applyMagnetizationStateToControls, bindMagnetizationControls,
    defaultMagnetizationState, isMagnetMaterial, renderMagnetizationPreview, reseedOffsetIfAuto,
    seedMagnetizationFromLibrary,
} from './magnetization.js';
import { ensureSolverHintBlock } from './yaml-templates.js';

// Detect Colors Feature

// Internal color detection: POSTs /api/materials/detect with the currently
// selected image. Returns the parsed result or throws. Separated from the
// modal opener so the Polar Preprocess Modal (v1.5) can request the same
// detection in parallel with /api/preprocess-polar/detect without opening
// the Detect Colors modal.
export async function detectColorsInternal(opts = {}) {
    if (!AppState.uploadedImageFilename) {
        throw new Error('No image selected');
    }
    const rareThreshold = opts.rareThreshold != null
        ? opts.rareThreshold
        : (parseFloat(document.getElementById('detectRareThreshold').value || '5') / 100);
    const blendTolerance = opts.blendTolerance != null
        ? opts.blendTolerance
        : parseInt(document.getElementById('detectBlendTolerance').value || '8', 10);

    const imgResponse = await fetch(`/uploads/${AppState.userId}/${AppState.uploadedImageFilename}`);
    if (!imgResponse.ok) throw new Error('Failed to fetch image');
    const blob = await imgResponse.blob();

    const formData = new FormData();
    formData.append('image', blob, AppState.uploadedImageFilename);
    formData.append('userId', AppState.userId);

    const params = new URLSearchParams({
        rareThreshold: String(rareThreshold),
        blendTolerance: String(blendTolerance),
    });
    const response = await fetch(`/api/materials/detect?${params}`, {
        method: 'POST',
        body: formData,
    });
    if (!response.ok) {
        const err = await response.json().catch(() => ({ error: response.statusText }));
        throw new Error(err.error || 'Detection failed');
    }
    return await response.json();
}

export async function detectColors() {
    try {
        const result = await detectColorsInternal();
        AppState.lastDetectResult = result;
        // Phase D.4: reset assignments to 'none' for every freshly-
        // detected colour. The user can pick library presets / Coil
        // per chip after the modal opens.
        AppState.detectAssign = {};
        (result.colors || []).forEach(c => {
            const hex = `#${c.rgb.map(v => v.toString(16).padStart(2, '0')).join('')}`;
            AppState.detectAssign[hex] = {
                kind: 'none',
                coilGroup: 'A',
                coilSign: '+',
                // Phase D.7: per-chip magnetization sub-state. Shown only
                // when kind references a magnet preset (isMagnetMaterial).
                // Parameters are kept across pattern switches so the user
                // doesn't lose typed values when toggling.
                magnetization: defaultMagnetizationState(),
            };
        });
        // Phase D.4: default the modal's library picker to the globally
        // active library (if any). The dropdown lets the user override.
        AppState.detectLibraryName = AppState.selectedLibrary || null;
        await detectRefreshLibraryList();
        await detectLoadLibraryByName(AppState.detectLibraryName);
        renderDetectModal(result);
        document.getElementById('detectColorsModal').style.display = 'flex';
    } catch (error) {
        showStatus('solverStatus', `Detect error: ${error.message}`, 'error');
    }
}

// Phase D.4: populate the library picker dropdown from
// /api/material-libraries. Idempotent; preserves the current
// selection across reloads.
export async function detectRefreshLibraryList() {
    const sel = document.getElementById('detectActiveLibrary');
    if (!sel) return;
    const previous = sel.value || AppState.detectLibraryName || '';
    try {
        const r = await fetch(`/api/material-libraries?userId=${AppState.userId}`).then(r => r.json());
        const libs = (r && Array.isArray(r.libraries)) ? r.libraries : [];
        sel.innerHTML = '<option value="">(none — preset references will fail)</option>';
        for (const lib of libs) {
            const opt = document.createElement('option');
            opt.value = lib.filename;
            opt.textContent = lib.filename;
            sel.appendChild(opt);
        }
        // Restore prior selection if it still exists in the list.
        const stillThere = Array.from(sel.options).some(o => o.value === previous);
        sel.value = stillThere ? previous : '';
        if (!sel._ppBound) {
            sel.addEventListener('change', async () => {
                AppState.detectLibraryName = sel.value || null;
                await detectLoadLibraryByName(AppState.detectLibraryName);
                renderDetectChips();
                regenerateDetectYamlPreview();
            });
            sel._ppBound = true;
        }
    } catch (e) {
        // Leave the dropdown with the single (none) option so the modal
        // still works without a library.
    }
}

// Phase D.4: fetch + parse the chosen library YAML. Populates
// AppState.detectLibraryPresets / Materials / Raw. Passing null
// clears them so the per-chip dropdowns fall back to (none) / Coil.
async function detectLoadLibraryByName(name) {
    AppState.detectLibraryPresets = {};
    AppState.detectLibraryMaterials = {};
    AppState.detectLibraryRaw = '';
    if (!name) return;
    try {
        const r = await fetch(`/api/material-libraries/${encodeURIComponent(name)}?userId=${AppState.userId}`);
        if (!r.ok) return;
        const text = await r.text();
        AppState.detectLibraryRaw = text;
        const doc = jsyaml.load(text) || {};
        if (doc && typeof doc === 'object') {
            if (doc.material_presets && typeof doc.material_presets === 'object') {
                AppState.detectLibraryPresets = doc.material_presets;
            }
            if (doc.materials && typeof doc.materials === 'object') {
                AppState.detectLibraryMaterials = doc.materials;
            }
        }
    } catch (e) {
        // Silent: the picker is a convenience, not load-critical.
    }
}

function renderDetectModal(result) {
    // Noise / AA-heavy warning banner. Heuristic: a CAD image typically
    // has 5-50 unique RGB values; if we see thousands the image is
    // either JPEG-derived or aggressively anti-aliased and the uniform-
    // colour filter is the recommended cleanup before downstream use.
    const banner = document.getElementById('detectNoisyBanner');
    const detail = document.getElementById('detectNoisyBannerDetail');
    const unique = Number(result.uniqueColors) || 0;
    const aaTotal = Number(result.aaBlendsTotal) || 0;
    if (unique > 1000) {
        detail.textContent =
            `(Number of unique colors: ${unique.toLocaleString()} / AA blends: ${aaTotal.toLocaleString()}).`;
        banner.style.display = 'flex';
    } else {
        banner.style.display = 'none';
    }

    // Sync the picker dropdown to whatever detectColors() set up.
    const libSel = document.getElementById('detectActiveLibrary');
    if (libSel) libSel.value = AppState.detectLibraryName || '';

    // Render dominant color grid (delegated so the chip block can be
    // re-rendered on library change without recomputing the banner).
    renderDetectChips();

    // Render AA blends section
    const aaSection = document.getElementById('detectAASection');
    const aaList = document.getElementById('detectAAList');
    aaList.innerHTML = '';
    const blends = result.aaBlends || [];
    if (blends.length > 0) {
        blends.forEach(b => {
            const hexC = `#${b.rgb.map(v => v.toString(16).padStart(2, '0')).join('')}`;
            const hexA = `#${b.baseA.map(v => v.toString(16).padStart(2, '0')).join('')}`;
            const hexB = `#${b.baseB.map(v => v.toString(16).padStart(2, '0')).join('')}`;
            const row = document.createElement('div');
            row.style.cssText = 'display:flex; align-items:center; gap:8px; font-size:0.8125rem; margin-bottom:5px;';
            row.innerHTML = `
                <div style="width:18px; height:18px; background:${hexC}; border:1px solid #ccc; border-radius:2px;"></div>
                <span style="font-family:monospace;">${hexC}</span>
                <span style="color:#6c757d;">(${(b.ratio * 100).toFixed(1)}%)</span>
                <span style="color:#aaa;">≈</span>
                <div style="width:14px; height:14px; background:${hexA}; border:1px solid #ccc; border-radius:2px;"></div>
                <span style="font-family:monospace; color:#6c757d;">${hexA}</span>
                <span style="color:#aaa;">×${(1 - b.t).toFixed(2)} + </span>
                <div style="width:14px; height:14px; background:${hexB}; border:1px solid #ccc; border-radius:2px;"></div>
                <span style="font-family:monospace; color:#6c757d;">${hexB}</span>
                <span style="color:#aaa;">×${b.t.toFixed(2)}</span>
            `;
            aaList.appendChild(row);
        });
        aaSection.style.display = 'block';
    } else {
        aaSection.style.display = 'none';
    }

    // Phase D.4: YAML preview is regenerated from the per-chip
    // assignments rather than echoing the server's stock template.
    regenerateDetectYamlPreview();
}

// Phase D.4: render the dominant colour grid with per-chip kind /
// Coil-group / Coil-sign dropdowns. Splits out of renderDetectModal so
// that picking a different library can re-render only the chips.
function renderDetectChips() {
    const result = AppState.lastDetectResult;
    const grid = document.getElementById('detectColorGrid');
    if (!grid) return;
    grid.innerHTML = '';
    const presetNames = Object.keys(AppState.detectLibraryPresets || {});
    const materialNames = Object.keys(AppState.detectLibraryMaterials || {});
    const libNames = [...presetNames, ...materialNames];
    const presetsAll = AppState.detectLibraryPresets || {};
    const materialsAll = AppState.detectLibraryMaterials || {};
    (result && result.colors || []).forEach(c => {
        const hex = `#${c.rgb.map(v => v.toString(16).padStart(2, '0')).join('')}`;
        const isAA = c.antialias === true;
        const assign = AppState.detectAssign[hex] ||
            (AppState.detectAssign[hex] = {
                kind: 'none', coilGroup: 'A', coilSign: '+',
                magnetization: defaultMagnetizationState(),
            });
        // Older chip records may pre-date Phase D.7 — backfill the
        // magnetization sub-state if it is missing.
        if (!assign.magnetization) assign.magnetization = defaultMagnetizationState();
        // If the prior selection is no longer in the active library,
        // fall back to (none) so the dropdown stays consistent.
        if (assign.kind !== 'none' && assign.kind !== 'Coil' && !libNames.includes(assign.kind)) {
            assign.kind = 'none';
        }
        // Phase D.7: classify whether this kind is a magnet preset to
        // decide whether the magnetization sub-row should be rendered.
        const libProps = presetsAll[assign.kind] || materialsAll[assign.kind] || null;
        const isMagnet = (assign.kind !== 'none' && assign.kind !== 'Coil' && isMagnetMaterial(libProps));
        const item = document.createElement('div');
        item.style.cssText = 'display:flex; flex-direction:column; gap:6px; background:#f8f9fa; border-radius:4px; padding:6px 8px; font-size:0.8125rem;';
        const optsKind = ['<option value="none">(none)</option>',
                          '<option value="Coil">Coil</option>']
            .concat(libNames.map(n => `<option value="${n}">${n}</option>`))
            .join('');
        const groupOpts = Array.from({ length: 26 }, (_, i) => {
            const L = String.fromCharCode(65 + i);
            return `<option value="${L}">${L}</option>`;
        }).join('');
        const patternOpts = [
            ['parallel',           'parallel (uniform angle)'],
            ['radial',             'radial (outward/inward from centre)'],
            ['tangential',         'tangential (CCW/CW around centre)'],
            ['halbach_continuous', 'halbach_continuous (p, centre, offset)'],
            ['polar_anisotropy',   'polar_anisotropy (p, Kn=Fn/Rm, centre, offset)'],
            ['radial_array',       'radial_array (NS alternating radial, p poles)'],
            ['parallel_array',     'parallel_array (NS alternating sector-parallel, p poles)'],
            ['custom',             'custom (Mx, My expressions)'],
        ].map(([v, t]) => `<option value="${v}">${t}</option>`).join('');
        item.innerHTML = `
          <div style="display:flex; align-items:center; gap:6px; flex-wrap:wrap;">
            <div style="width:20px; height:20px; background:${hex}; border:1px solid #ccc; border-radius:2px; flex-shrink:0;"></div>
            <span style="font-family:monospace;">${hex}</span>
            <span style="color:#6c757d;">${(c.ratio * 100).toFixed(1)}%</span>
            ${isAA ? '<span style="background:#fff3cd; color:#856404; border-radius:10px; padding:1px 6px; font-size:0.8125rem;">AA base</span>' : ''}
            <select data-detect-hex="${hex}" data-role="kind" style="padding:2px 4px; font-size:0.8125rem;">${optsKind}</select>
            <span data-coil-extras="${hex}" style="display:none; gap:4px; align-items:center;">
                <span style="color:#6c757d;">group</span>
                <select data-detect-hex="${hex}" data-role="coilGroup" style="padding:2px 4px; font-size:0.8125rem;">${groupOpts}</select>
                <label style="display:inline-flex; align-items:center; gap:2px;"><input type="radio" name="coilSign-${hex}" data-detect-hex="${hex}" data-role="coilSign" value="+"> +</label>
                <label style="display:inline-flex; align-items:center; gap:2px;"><input type="radio" name="coilSign-${hex}" data-detect-hex="${hex}" data-role="coilSign" value="-"> −</label>
            </span>
          </div>
          <div data-magnet-row="${hex}" style="display:none; padding-left:28px; gap:8px; align-items:center; flex-wrap:wrap; font-size:0.8125rem;">
            <svg class="mag-preview" data-detect-hex="${hex}" width="80" height="80"
                 viewBox="0 0 80 80"
                 style="border:1px solid #c8c8c8; border-radius:4px; background:#fff; flex-shrink:0;"></svg>
            <span style="color:#6c757d; font-weight:600;">Magnetization</span>
            <select data-detect-hex="${hex}" data-role="magPattern" style="padding:2px 4px; font-size:0.8125rem;">${patternOpts}</select>
            <span data-mag-params="parallel-${hex}" style="display:none; gap:4px; align-items:center;">
                <label>angle <input type="number" step="1" data-detect-hex="${hex}" data-role="magAngle" style="width:64px; padding:1px 3px;"> deg</label>
            </span>
            <span data-mag-params="radial-${hex}" style="display:none; gap:4px; align-items:center;">
                <label>cx <input type="number" step="0.001" data-detect-hex="${hex}" data-role="magCx" style="width:80px; padding:1px 3px;"> m</label>
                <label>cy <input type="number" step="0.001" data-detect-hex="${hex}" data-role="magCy" style="width:80px; padding:1px 3px;"> m</label>
                <label><input type="radio" name="magDir-${hex}" data-detect-hex="${hex}" data-role="magDir" value="outward"> outward</label>
                <label><input type="radio" name="magDir-${hex}" data-detect-hex="${hex}" data-role="magDir" value="inward"> inward</label>
            </span>
            <span data-mag-params="radialArray-${hex}" style="display:none; gap:4px; align-items:center;">
                <label>p <input type="number" min="1" step="1" data-detect-hex="${hex}" data-role="magPArr" style="width:48px; padding:1px 3px;"></label>
                <label>cx <input type="number" step="0.001" data-detect-hex="${hex}" data-role="magCxArr" style="width:80px; padding:1px 3px;"> m</label>
                <label>cy <input type="number" step="0.001" data-detect-hex="${hex}" data-role="magCyArr" style="width:80px; padding:1px 3px;"> m</label>
                <label>offset <input type="number" step="1" data-detect-hex="${hex}" data-role="magOffsetArr" style="width:64px; padding:1px 3px;"> deg</label>
                <label><input type="radio" name="magDirArr-${hex}" data-detect-hex="${hex}" data-role="magDirArr" value="outward"> outward</label>
                <label><input type="radio" name="magDirArr-${hex}" data-detect-hex="${hex}" data-role="magDirArr" value="inward"> inward</label>
            </span>
            <span data-mag-params="parallelArray-${hex}" style="display:none; gap:4px; align-items:center;">
                <label>p <input type="number" min="1" step="1" data-detect-hex="${hex}" data-role="magPParr" style="width:48px; padding:1px 3px;"></label>
                <label title="extra rotation off the sector mid-axis">angle <input type="number" step="1" data-detect-hex="${hex}" data-role="magAngleParr" style="width:64px; padding:1px 3px;"> deg</label>
                <label>cx <input type="number" step="0.001" data-detect-hex="${hex}" data-role="magCxParr" style="width:80px; padding:1px 3px;"> m</label>
                <label>cy <input type="number" step="0.001" data-detect-hex="${hex}" data-role="magCyParr" style="width:80px; padding:1px 3px;"> m</label>
                <label>offset <input type="number" step="1" data-detect-hex="${hex}" data-role="magOffsetParr" style="width:64px; padding:1px 3px;"> deg</label>
                <label><input type="radio" name="magDirParr-${hex}" data-detect-hex="${hex}" data-role="magDirParr" value="outward"> outward</label>
                <label><input type="radio" name="magDirParr-${hex}" data-detect-hex="${hex}" data-role="magDirParr" value="inward"> inward</label>
            </span>
            <span data-mag-params="halbach-${hex}" style="display:none; gap:4px; align-items:center;">
                <label>p <input type="number" min="1" step="1" data-detect-hex="${hex}" data-role="magP" style="width:48px; padding:1px 3px;"></label>
                <label>offset <input type="number" step="1" data-detect-hex="${hex}" data-role="magOffset" style="width:64px; padding:1px 3px;"> deg</label>
                <label>cx <input type="number" step="0.001" data-detect-hex="${hex}" data-role="magCx2" style="width:80px; padding:1px 3px;"> m</label>
                <label>cy <input type="number" step="0.001" data-detect-hex="${hex}" data-role="magCy2" style="width:80px; padding:1px 3px;"> m</label>
            </span>
            <span data-mag-params="polar-${hex}" style="display:none; gap:4px; align-items:center;">
                <label>p <input type="number" min="1" step="1" data-detect-hex="${hex}" data-role="magP3" style="width:48px; padding:1px 3px;"></label>
                <label title="Kn = Fn/Rm (Kano 2025 §3.2). 1.6 ≈ sinusoidal gap density">Kn <input type="number" min="0.1" step="0.1" data-detect-hex="${hex}" data-role="magKn" style="width:60px; padding:1px 3px;"></label>
                <label>offset <input type="number" step="1" data-detect-hex="${hex}" data-role="magOffset3" style="width:64px; padding:1px 3px;"> deg</label>
                <label>cx <input type="number" step="0.001" data-detect-hex="${hex}" data-role="magCx3" style="width:80px; padding:1px 3px;"> m</label>
                <label>cy <input type="number" step="0.001" data-detect-hex="${hex}" data-role="magCy3" style="width:80px; padding:1px 3px;"> m</label>
            </span>
            <span data-mag-params="custom-${hex}" style="display:none; gap:4px; align-items:center;">
                <label>Mx <input type="text" data-detect-hex="${hex}" data-role="magMx" style="width:160px; padding:1px 3px;" placeholder="Hc * cos(2*theta)"></label>
                <label>My <input type="text" data-detect-hex="${hex}" data-role="magMy" style="width:160px; padding:1px 3px;" placeholder="Hc * sin(2*theta)"></label>
            </span>
          </div>
        `;
        grid.appendChild(item);
        // Apply persisted state to the freshly-built controls
        item.querySelector('select[data-role="kind"]').value = assign.kind;
        item.querySelector('select[data-role="coilGroup"]').value = assign.coilGroup || 'A';
        item.querySelectorAll('input[data-role="coilSign"]').forEach(r => {
            r.checked = (r.value === (assign.coilSign || '+'));
        });
        const extras = item.querySelector(`span[data-coil-extras="${hex}"]`);
        if (extras) extras.style.display = (assign.kind === 'Coil') ? 'inline-flex' : 'none';
        // Phase D.7: hydrate the magnetization sub-row visibility and
        // input values from the current state.
        const magRow = item.querySelector(`[data-magnet-row="${hex}"]`);
        if (magRow) magRow.style.display = isMagnet ? 'flex' : 'none';
        applyMagnetizationStateToControls(item, hex, assign.magnetization);
        // Phase H: paint the per-chip vector preview on initial render.
        if (isMagnet) {
            const svgPrev = item.querySelector(`svg.mag-preview[data-detect-hex="${hex}"]`);
            if (svgPrev) renderMagnetizationPreview(svgPrev, assign.magnetization);
        }
    });
    // Wire kind / coil controls (Phase D.4)
    // Wire all per-chip controls to update AppState.detectAssign and
    // regenerate the YAML preview.
    grid.querySelectorAll('select[data-role="kind"]').forEach(el => {
        el.addEventListener('change', () => {
            const hex = el.dataset.detectHex;
            const assign = AppState.detectAssign[hex];
            assign.kind = el.value;
            const extras = grid.querySelector(`span[data-coil-extras="${hex}"]`);
            if (extras) extras.style.display = (el.value === 'Coil') ? 'inline-flex' : 'none';
            // Phase D.7: surface / hide the magnetization sub-row and
            // seed defaults from the library preset on first transition
            // to a magnet kind.
            const libProps = presetsAll[assign.kind] || materialsAll[assign.kind] || null;
            const becomingMagnet = (assign.kind !== 'none' && assign.kind !== 'Coil'
                                    && isMagnetMaterial(libProps));
            const magRow = grid.querySelector(`[data-magnet-row="${hex}"]`);
            if (magRow) magRow.style.display = becomingMagnet ? 'flex' : 'none';
            if (becomingMagnet) {
                seedMagnetizationFromLibrary(assign, libProps);
                // Phase G: also reseed orientation_offset to the
                // cardinal-aligned default if the chip is sitting on a
                // sector pattern and the user hasn't taken control yet.
                reseedOffsetIfAuto(assign);
                applyMagnetizationStateToControls(magRow.parentElement, hex, assign.magnetization);
            }
            regenerateDetectYamlPreview();
        });
    });
    grid.querySelectorAll('select[data-role="coilGroup"]').forEach(el => {
        el.addEventListener('change', () => {
            AppState.detectAssign[el.dataset.detectHex].coilGroup = el.value;
            regenerateDetectYamlPreview();
        });
    });
    grid.querySelectorAll('input[data-role="coilSign"]').forEach(el => {
        el.addEventListener('change', () => {
            if (!el.checked) return;
            AppState.detectAssign[el.dataset.detectHex].coilSign = el.value;
            regenerateDetectYamlPreview();
        });
    });
    // Phase D.7: wire the per-chip magnetization controls.
    bindMagnetizationControls(grid);
}

// Phase D.4: regenerate the YAML preview based on the current per-chip
// assignments + the picked library presets. The result is stashed back
// onto AppState.lastDetectResult.generatedYaml so insertMaterialsSection
// uses it instead of the server's stock template.
export function regenerateDetectYamlPreview() {
    const yaml = buildDetectYamlFromAssignments();
    AppState.lastDetectResult.generatedYaml = yaml;
    document.getElementById('detectYamlPreview').textContent = yaml;
    // Phase H: refresh every per-chip magnetisation vector preview.
    document.querySelectorAll('svg.mag-preview[data-detect-hex]').forEach(svg => {
        const hex = svg.dataset.detectHex;
        const a = AppState.detectAssign && AppState.detectAssign[hex];
        if (a && a.magnetization) renderMagnetizationPreview(svg, a.magnetization);
    });
}

// Phase D.4: emit material_presets + materials blocks. Library presets
// referenced by any chip are copied in verbatim; the rest of the
// library's content is left untouched. Coil chips emit
// `jz: ${sign}$J_Coil_${group}` plus a one-line comment so users can
// trace each entry back to its group/sign decision.
function buildDetectYamlFromAssignments() {
    const result = AppState.lastDetectResult;
    if (!result) return '';
    const colors = result.colors || [];
    const assign = AppState.detectAssign || {};
    const presetsAll = AppState.detectLibraryPresets || {};
    const materialsAll = AppState.detectLibraryMaterials || {};

    const usedPresetNames = new Set();
    const lines = [];

    // Preserve the existing header lines from the server's template
    // (coordinate_system + comments) so users still see the framing.
    const stockYaml = result.yamlTemplate || '';
    const headerLines = [];
    for (const raw of stockYaml.split('\n')) {
        if (raw.startsWith('materials:')) break;
        headerLines.push(raw);
    }
    lines.push(...headerLines);

    // Phase F.3: scan the assignments for every Coil group letter used.
    // Each group is paired with a J_Coil_<letter> entry in the
    // variables: block so the $J_Coil_<letter> tokens emitted under
    // materials:.jz actually resolve. insertMaterialsSection merges this
    // into the editor doc's existing variables non-destructively.
    const coilGroupsUsed = new Set();
    for (const c of colors) {
        const hex = `#${c.rgb.map(v => v.toString(16).padStart(2, '0')).join('')}`;
        const a = assign[hex];
        if (a && a.kind === 'Coil') coilGroupsUsed.add(a.coilGroup || 'A');
    }
    if (coilGroupsUsed.size > 0) {
        lines.push('variables:');
        const sorted = Array.from(coilGroupsUsed).sort();
        for (const g of sorted) {
            lines.push(`  J_Coil_${g}: 1.0e6    # Coil-${g} current density [A/m^2] — adjust to match your drive`);
        }
        lines.push('');
    }

    // Phase E.3: material_presets are NOT emitted inline. server.js
    // already merges AppState.selectedLibrary into the config YAML at
    // analysis launch via mergeLibraryIntoConfig (server.js ~L189), so
    // copying the preset definitions here would just produce stale
    // duplicates that drift from the library file the user edits in
    // the Library Manager. We emit a one-line note instead pointing
    // at which presets the materials: block depends on, and the
    // active library that resolves them.
    const referencedPresets = [];
    for (const c of colors) {
        const hex = `#${c.rgb.map(v => v.toString(16).padStart(2, '0')).join('')}`;
        const kind = assign[hex] && assign[hex].kind;
        if (kind && kind !== 'none' && kind !== 'Coil' && presetsAll[kind]) {
            if (!usedPresetNames.has(kind)) {
                usedPresetNames.add(kind);
                referencedPresets.push(kind);
            }
        }
    }
    if (referencedPresets.length > 0) {
        const lib = AppState.detectLibraryName || '(none)';
        lines.push(`# Uses preset(s) ${referencedPresets.join(', ')} from active library "${lib}".`);
        lines.push('# Change the preset or library to change the assigned material properties.');
        lines.push('');
    }

    // Now the materials: block. For each detected colour we either copy
    // the library material verbatim (kind in materialsAll) with rgb
    // overridden to the detected value, reference a preset (kind in
    // presetsAll), emit a Coil expression, or fall back to the default.
    lines.push('materials:');
    for (const c of colors) {
        const [r, g, b] = c.rgb;
        const hex = `#${c.rgb.map(v => v.toString(16).padStart(2, '0')).join('')}`;
        const a = assign[hex] || { kind: 'none' };
        const ratio = (c.ratio * 100).toFixed(1);
        if (a.kind === 'Coil') {
            const grp = a.coilGroup || 'A';
            const sign = (a.coilSign === '-') ? '-' : '';
            const dir = (a.coilSign === '-') ? '-' : '+';
            lines.push(`  coil_${grp}_${sign === '-' ? 'neg' : 'pos'}_${hex.slice(1)}:`);
            lines.push(`    rgb: [${r}, ${g}, ${b}]`);
            lines.push(`    mu_r: 1.0       # coverage: ${ratio}%`);
            lines.push(`    jz: ${sign}$J_Coil_${grp}    # Coil-${grp}, J direction: ${dir}Z`);
            if (c.antialias === true) lines.push(`    anti_aliasing: true`);
        } else if (a.kind && a.kind !== 'none' && presetsAll[a.kind]) {
            lines.push(`  material_${hex.slice(1)}:`);
            lines.push(`    rgb: [${r}, ${g}, ${b}]`);
            lines.push(`    preset: ${a.kind}    # coverage: ${ratio}%`);
            if (c.antialias === true) lines.push(`    anti_aliasing: true`);
            // Phase D.7: append per-chip magnetization block when the
            // selected preset is a magnet. This overrides the preset's
            // own magnetization direction with the user's choice while
            // keeping Br / mu_r etc. inherited from the preset.
            if (isMagnetMaterial(presetsAll[a.kind])) {
                appendMagnetizationBlock(lines, '    ', a.magnetization);
            }
        } else if (a.kind && a.kind !== 'none' && materialsAll[a.kind]) {
            // Library material picked directly (no preset): copy props
            // verbatim but override rgb to the detected colour.
            lines.push(`  material_${hex.slice(1)}:`);
            lines.push(`    rgb: [${r}, ${g}, ${b}]`);
            const props = materialsAll[a.kind] || {};
            const skipMag = isMagnetMaterial(props);
            for (const k of Object.keys(props)) {
                if (k === 'rgb') continue;
                // Phase D.7: skip the library's magnetization block; we
                // emit the user-edited one explicitly below.
                if (skipMag && k === 'magnetization') continue;
                const sub = jsyaml.dump({ [k]: props[k] }, { indent: 2, lineWidth: -1 }).replace(/\n$/, '');
                for (const ln of sub.split('\n')) lines.push('    ' + ln);
            }
            if (c.antialias === true) lines.push(`    anti_aliasing: true`);
            if (skipMag) appendMagnetizationBlock(lines, '    ', a.magnetization);
        } else {
            lines.push(`  material_${hex.slice(1)}:`);
            lines.push(`    rgb: [${r}, ${g}, ${b}]`);
            lines.push(`    mu_r: 1.0       # Set permeability  (coverage: ${ratio}%)`);
            lines.push(`    jz: 0.0`);
            if (c.antialias === true) lines.push(`    anti_aliasing: true`);
        }
    }

    // Auto-emit one flux_linkage entry for every Coil group. A full model
    // normally has both + and - cross-sections; an antiperiodic one-pole
    // model may contain only one. The solver evaluates the signed area mean
    // of whichever side is present.
    const coilByGroup = {};   // { 'A': { pos: '#hex', neg: '#hex' }, ... }
    for (const c of colors) {
        const hex = `#${c.rgb.map(v => v.toString(16).padStart(2, '0')).join('')}`;
        const a = assign[hex];
        if (!a || a.kind !== 'Coil') continue;
        const grp = a.coilGroup || 'A';
        if (!coilByGroup[grp]) coilByGroup[grp] = { pos: null, neg: null };
        if (a.coilSign === '-') coilByGroup[grp].neg = hex;
        else                    coilByGroup[grp].pos = hex;
    }
    const groupsWithCoil = Object.keys(coilByGroup)
        .filter(g => coilByGroup[g].pos || coilByGroup[g].neg)
        .sort();
    if (groupsWithCoil.length > 0) {
        lines.push('');
        lines.push('# Flux linkage: both sides use ⟨Az⟩(+X) - ⟨Az⟩(-X).');
        lines.push('# A single visible side is valid for an antiperiodic half-period model:');
        lines.push('# material_a alone gives +⟨Az⟩; material_b alone gives -⟨Az⟩.');
        lines.push('# Cartesian uses uniform per-cell weight; polar uses the r·dr·dθ');
        lines.push('# Jacobian, so the average is area-weighted in either coord system.');
        lines.push('flux_linkage:');
        for (const g of groupsWithCoil) {
            lines.push(`  - name: Phi_Coil_${g}`);
            if (coilByGroup[g].pos) {
                const posHex = coilByGroup[g].pos.slice(1);
                lines.push(`    material_a: coil_${g}_pos_${posHex}`);
            }
            if (coilByGroup[g].neg) {
                const negHex = coilByGroup[g].neg.slice(1);
                lines.push(`    material_b: coil_${g}_neg_${negHex}`);
            }
        }
    }

    // Preserve the trailing AA-blends comment block from the stock
    // template so the user still has the AA diagnostic info.
    const aaIdx = stockYaml.indexOf('# Anti-aliasing blends detected');
    if (aaIdx >= 0) {
        lines.push('');
        lines.push(stockYaml.slice(aaIdx).replace(/\n$/, ''));
    }
    return lines.join('\n');
}

export async function rerunDetect() {
    await detectColors();
}

export function closeDetectColorsModal() {
    document.getElementById('detectColorsModal').style.display = 'none';
}

export async function copyDetectedYaml() {
    if (!AppState.lastDetectResult) return;
    // Phase D.4: copy the regenerated YAML (assignments + presets) when
    // available so the clipboard matches the preview.
    const text = AppState.lastDetectResult.generatedYaml ||
                 AppState.lastDetectResult.yamlTemplate || '';
    if (!text) return;
    try {
        await navigator.clipboard.writeText(text);
        showStatus('solverStatus', 'YAML template copied to clipboard', 'success');
    } catch (e) {
        showStatus('solverStatus', 'Clipboard write failed', 'error');
    }
}

export function insertMaterialsSection() {
    if (!AppState.lastDetectResult) return;
    // Phase D.4: prefer the regenerated YAML (carries the per-chip
    // assignments + library presets) over the server's stock template.
    const sourceYaml = AppState.lastDetectResult.generatedYaml ||
                       AppState.lastDetectResult.yamlTemplate || '';
    if (!sourceYaml) return;
    if (!AppState.aceEditor) {
        showStatus('solverStatus', 'Config editor not initialized', 'error');
        return;
    }

    try {
        // Parse detected materials
        const detectedDoc = jsyaml.load(sourceYaml);
        if (!detectedDoc || !detectedDoc.materials) {
            showStatus('solverStatus', 'No materials found in detected template', 'error');
            return;
        }

        // Parse current editor content
        const currentYaml = AppState.aceEditor.getValue();
        let currentDoc = {};
        try {
            currentDoc = jsyaml.load(currentYaml) || {};
        } catch (e) {
            currentDoc = {};
        }

        // Replace only the materials section
        currentDoc.materials = detectedDoc.materials;
        // Phase E.3: material_presets are intentionally NOT merged here
        // — the server merges AppState.selectedLibrary at run time, so
        // inlining the presets would create a stale copy of the library
        // contents inside every config file. The user keeps the library
        // YAML authoritative.
        // Phase F.3: merge detected variables (J_Coil_<group>) into the
        // editor's existing variables non-destructively. The user's
        // previously-set values win; only missing keys are added so
        // re-running Detect Colors doesn't clobber drive-tuned current
        // densities the user already set.
        if (detectedDoc.variables && typeof detectedDoc.variables === 'object') {
            if (!currentDoc.variables || typeof currentDoc.variables !== 'object') {
                currentDoc.variables = {};
            }
            for (const k of Object.keys(detectedDoc.variables)) {
                if (currentDoc.variables[k] == null) {
                    currentDoc.variables[k] = detectedDoc.variables[k];
                }
            }
        }
        // Phase L: merge auto-generated Phi_Coil_X flux_linkage entries
        // into the editor's existing array by name. Re-running Detect
        // Colors after the user tuned an entry won't reset that entry,
        // and the entries from new Coil chips get appended.
        if (Array.isArray(detectedDoc.flux_linkage) && detectedDoc.flux_linkage.length > 0) {
            if (!Array.isArray(currentDoc.flux_linkage)) currentDoc.flux_linkage = [];
            const existing = new Set(
                currentDoc.flux_linkage.map(e => (e && e.name) || '').filter(Boolean));
            for (const entry of detectedDoc.flux_linkage) {
                if (entry && entry.name && !existing.has(entry.name)) {
                    currentDoc.flux_linkage.push(entry);
                    existing.add(entry.name);
                }
            }
        }

        // Phase BA: jsyaml.dump strips every comment from the document,
        // including the polar / cartesian Insert YAML's hint block. Re-
        // append it so the user keeps seeing the optional-controls
        // section after every Detect Colors round-trip. ensureSolverHintBlock
        // is idempotent so running Detect Colors twice in a row doesn't
        // duplicate the block.
        const merged = ensureSolverHintBlock(
            jsyaml.dump(currentDoc, { indent: 2, lineWidth: -1 }));
        AppState.aceEditor.setValue(merged, -1);

        closeDetectColorsModal();
        switchTab('config');
        showStatus('configStatus', 'materials: section updated from detected colors', 'success');
    } catch (e) {
        showStatus('solverStatus', `Insert failed: ${e.message}`, 'error');
    }
}
