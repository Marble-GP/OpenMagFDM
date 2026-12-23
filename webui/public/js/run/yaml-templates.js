// YAML blocks written into the configuration.
import { loadConfig, refreshConfigList } from '../config/documents.js';
import { AppState } from '../core/state.js';
import { showStatus } from '../core/ui.js';
import { switchTab } from '../router.js';
import { detectColors, detectColorsInternal } from './detect-colors.js';
import { airGapEffectiveR } from './polar-preprocess.js';

// Evaluate a YAML numeric field that may be a simple expression such as
// "2*pi" (only digits, ., + - * / ( ) and `pi` are allowed).
export function evalYamlNumber(v, fallback) {
    if (typeof v === 'number' && isFinite(v)) return v;
    if (typeof v === 'string') {
        const s = v.replace(/\bpi\b/gi, '(' + Math.PI + ')');
        if (/^[0-9eE+\-*/(). ]+$/.test(s)) {
            try {
                const r = Function('"use strict"; return (' + s + ')')();
                if (isFinite(r)) return r;
            } catch (_) { /* fall through */ }
        }
    }
    return fallback;
}

// "Insert YAML" -- writes coordinate_system + polar_domain + image_path
// (polar mode) or coordinate_system + image_path + mesh (cartesian) into
// the YAML editor. Independent from "Save image"; the polar branch
// prefers the most recently saved image, falling back to the preview
// filename and warning the user that they're referring to a transient
// preview file.
// Pick the θ boundary condition from Δθ relative to the detected polar
// pitch Θp = 2π/N. Even-integer multiples → periodic, odd-integer →
// anti-periodic (sign-flipped periodic), otherwise → Dirichlet.
// Returns { kind, label, bcFlow } where bcFlow is the inline yaml fragment
// "type: ..., value: ..." that goes inside `{ ... }`.
function pickThetaBoundary(theta_range, N) {
    if (!(N >= 2)) {
        return {
            kind: 'dirichlet',
            label: 'no rotational period detected — defaulting to Az = 0 on θ boundaries',
            bcFlow: 'type: dirichlet, value: 0.0',
        };
    }
    const Theta_p = 2 * Math.PI / N;
    const ratio = Math.abs(theta_range) / Theta_p;
    const rounded = Math.round(ratio);
    const tol = 0.05;
    if (Math.abs(ratio - rounded) > tol || rounded < 1) {
        return {
            kind: 'dirichlet',
            label: `Δθ / Θp = ${ratio.toFixed(3)} (Θp = 2π/${N}), not an integer multiple → Az = 0 on θ boundaries`,
            bcFlow: 'type: dirichlet, value: 0.0',
        };
    }
    if (rounded % 2 === 0) {
        return {
            kind: 'periodic',
            label: `Δθ = ${rounded}·Θp (even multiple of pole pitch 2π/${N}) → periodic θ boundary`,
            bcFlow: 'type: periodic,  value: 1.0',
        };
    }
    return {
        kind: 'antiperiodic',
        label: `Δθ = ${rounded}·Θp (odd multiple of pole pitch 2π/${N}) → anti-periodic θ boundary`,
        bcFlow: 'type: periodic,  value: -1.0',
    };
}

// Phase F.4 / N: render a numeric theta_range value as a tinyexpr
// expression using bare `pi` (tinyexpr built-in) when it matches a
// simple rational multiple of π. `pi` works directly inside any field
// that the solver routes through tinyexpr (Phase N moved transient
// fields onto that path); $pi also works via the global substitution
// pass, but `pi` is shorter and renders cleaner in the editor.
function thetaToTinyExpr(theta_range) {
    if (!isFinite(theta_range) || theta_range <= 0) return String(theta_range);
    const r = theta_range / Math.PI;
    const tol = 1e-6;
    const intMul = Math.round(r);
    if (Math.abs(r - intMul) < tol && intMul >= 1 && intMul <= 12) {
        return (intMul === 1) ? 'pi' : `${intMul}*pi`;
    }
    for (let den = 2; den <= 16; den++) {
        for (let num = 1; num < den * 4; num++) {
            if (Math.abs(r - num / den) < tol) {
                if (num === 1) return `pi/${den}`;
                return `${num}*pi/${den}`;
            }
        }
    }
    return String(theta_range);
}

// Phase BA: optional-controls hint block
//
// A canonical block of commented YAML that surfaces the existence of
// nonlinear-solver + coarsening knobs the solver supports but that
// don't need to be on in every config. We append it to every YAML
// emitted by the polar / cartesian "Insert YAML" path AND re-append
// it after Detect Colors's jsyaml.dump round-trip (which strips
// comments). The marker on the first line lets ensureSolverHintBlock
// detect prior insertion so we never append twice.
const SOLVER_HINT_MARKER = '# --- Optional controls (uncomment + edit as needed) ---';

const SOLVER_HINT_BLOCK = `
${SOLVER_HINT_MARKER}
# These controls matter only when a material has a B-H curve or field-dependent
# permeability. Uncomment the block when you want to trade accuracy, robustness,
# and run time explicitly; for linear materials, leaving it commented is best.
#
# nonlinear_solver:
#   enabled: true                   # enables the nonlinear material response
#   solver_type: newton-krylov      # picard is slower but can be more forgiving
#   max_iterations: 100             # reaching this limit completes with a nonlinear convergence warning (exit code 2)
#   tolerance: 1.0e-3               # accept results only when the reported residual is below this
#   verbose: false                  # true prints iteration diagnostics for troubleshooting
#   anderson:
#     enabled: false                # safest NK baseline; safeguarded AA remains experimental
#     depth: 5
#     beta: 0.3                     # NK default when omitted; smaller is more conservative
#   # Eisenstat-Walker adapts the inner linear-solver tolerance: usually faster,
#   # while preserving the requested outer tolerance. Disable only for diagnostics.
#   eisenstat_walker:
#     enabled: true
#     gamma: 0.9
#     alpha: 2.0
#     eta_min: 1.0e-6
#     eta_max: 0.1
#
# If a step says NOT CONVERGED, its fields are diagnostic only. Increase the
# iteration limit, justify a looser tolerance, or disable EW for comparison.
# Never compare field maps from runs unless both satisfy their tolerance.
#
# Do not add the old coarsen/coarsening keys: they are ignored in v1.6.1.
`;

// Append the SOLVER_HINT_BLOCK to the YAML string iff the marker isn't
// already present. Used by every code path that hands the user a YAML
// document so the hint survives Detect Colors' jsyaml.dump round-trip
// (which would otherwise drop every comment in the file).
export function ensureSolverHintBlock(yamlString) {
    if (typeof yamlString !== 'string') return yamlString;
    if (yamlString.indexOf(SOLVER_HINT_MARKER) !== -1) return yamlString;
    const sep = yamlString.endsWith('\n') ? '' : '\n';
    return yamlString + sep + SOLVER_HINT_BLOCK;
}

// v1.6 domain decomposition: optional, COMMENTED-OUT block appended to the
// auto-generated POLAR config (polar only -- DD is a polar feature). The user
// uncomments + tunes the bands to enable a variable-resolution Schwarz solve.
const DD_HINT_MARKER = '# --- Optional: domain decomposition (polar, variable-resolution accuracy mode) ---';

const DD_HINT_BLOCK = `
${DD_HINT_MARKER}
# Opt-in accuracy mode for polar models. It keeps the air gap and coils fine
# while reducing resolution in smooth iron. This can lower memory, but is not
# guaranteed to be faster. Band limits are RADIAL PIXEL INDICES (0..nr).
# Keep every material interface inside a cf=1 band; cf>1 means fewer cells.
# domain_decomposition:
#   enabled: true
#   bands:
#     - [0, 52, 4, 4]      # example only: replace limits for your image
#     - [52, 330, 1, 1]    # example active band: preserve full resolution
#     - [330, 450, 4, 4]   # example smooth yoke
#   robin_p: 12.0          # larger couples bands more strongly, but costs work
#   overlap: 4             # larger is more stable, but uses more memory
#   max_outer: 8           # more sweeps improve agreement between bands
#   tol: 1.0e-3            # smaller gives a stricter interface match
`;

function ensureDDHintBlock(yamlString) {
    if (typeof yamlString !== 'string') return yamlString;
    if (yamlString.indexOf(DD_HINT_MARKER) !== -1) return yamlString;
    const sep = yamlString.endsWith('\n') ? '' : '\n';
    return yamlString + sep + DD_HINT_BLOCK;
}

// Commented FEM switch of the generated YAML (cartesian and polar models can
// run on the image-based FEM engine; mesh_only checks the mesh in Results >
// FEM Mesh before a full solve). Pure function: shared with the tests.
function femSwitchCommentLines() {
    return [
        '# --- Optional: image-based FEM engine (cartesian or polar; domain decomposition is ignored) ---',
        '# solver:',
        '#   engine: fem',
        '#   fem:',
        '#     mesh_only: true             # build + check the mesh only; open the "FEM Mesh" plot, then remove',
        '#     mesh:',
        '#       min_angle_deg: 25         # triangle quality gate',
        '#       gap_layers: 2             # element layers across narrow air gaps (needed for forces)',
        '#       max_growth_ratio: 1.3     # grade the element size away from interfaces (omit: no grading)',
        '#       # per material: materials.<name>.fem_max_spacing: 0.0005 (element size [m] inside it)',
        '#     refinement:                 # with calc_force the mesh is refined for the forces by default',
        '#       force_tolerance: 0.05     # stop when the forces change by less than 5 % between rounds',
    ];
}

// Build the polar coordinate_system / polar_domain / boundary block as a
// hand-rolled YAML string. `jsyaml.dump` strips comments, so the block
// has to be assembled as text instead of through the dumper.
export function buildPolarYamlBlock(filename, polarDomain) {
    const pp = AppState.polarPreprocess;
    const det = pp.detection || {};
    const per = det.periodicity || {};
    const N = (per.grouped && per.grouped.n_integer)
           || (per.rgb && per.rgb.n_integer)
           || (per.grayscale && per.grayscale.n_integer)
           || null;
    const theta_range = (polarDomain && polarDomain.theta_range) || 2 * Math.PI;
    const bc = pickThetaBoundary(theta_range, N);
    const rs = (polarDomain && polarDomain.r_start  != null) ? polarDomain.r_start  : 0;
    const re = (polarDomain && polarDomain.r_end    != null) ? polarDomain.r_end    : 1;
    const ro = (polarDomain && polarDomain.r_orientation)    ? polarDomain.r_orientation : 'horizontal';
    const lines = [];
    lines.push('# Auto-generated starting point. Review scale, materials, and boundaries before solving.');
    if (N) {
        const Theta_p_deg = (360 / N).toFixed(3);
        const dtheta_deg = (theta_range * 180 / Math.PI).toFixed(3);
        lines.push(`# Detected periodicity N = ${N} → polar pitch Θp = 360°/${N} ≈ ${Theta_p_deg}°.`);
        lines.push(`# Sector Δθ = ${dtheta_deg}°.`);
        lines.push(`# ${bc.label}`);
    } else {
        lines.push('# No rotational periodicity detected; θ boundaries set to Dirichlet (Az = 0).');
    }
    lines.push('coordinate_system: polar');
    lines.push('polar_domain:');
    lines.push('  # Physical radii in metres: changing them changes the image scale and field gradients.');
    lines.push('  # r_start: 0 models the full disc; use a positive value for an annular cutout.');
    lines.push(`  r_start: ${rs}`);
    lines.push(`  r_end: ${re}`);
    lines.push(`  r_orientation: ${ro}`);
    lines.push(`  theta_range: ${thetaToTinyExpr(theta_range)}`);
    lines.push('polar_boundary_conditions:');
    lines.push('  inner:     { type: dirichlet, value: 0.0 }   # rotor axis / r_inner — Az = 0');
    lines.push('  outer:     { type: dirichlet, value: 0.0 }   # stator OD / r_outer — Az = 0');
    lines.push(`  theta_min: { ${bc.bcFlow} }`);
    lines.push(`  theta_max: { ${bc.bcFlow} }`);
    // Phase E.2: image_path here is documentation only — the solver
    // takes the image as argv[2] from the CLI (which the WebUI auto-
    // sets to AppState.uploadedImageFilename = the saved warp output).
    // We still write the filename so the YAML self-describes which
    // image the polar_domain was authored for, and so re-importing the
    // YAML elsewhere preserves that link.
    lines.push('# The CLI image argument is authoritative; this filename records the image used to size the mesh.');
    lines.push(`image_path: ${filename}`);
    lines.push(...femSwitchCommentLines());

    // Phase D.3 / Phase F.2: optional transient slide skeleton from the
    // air-gap marker. Polar save target only; the cartesian path emits
    // nothing here (the slide region wouldn't map cleanly without a
    // per-row angular axis). Phase F.2 switched to the legacy single-
    // slide format so the inserted transient block uses
    // `slide_direction / slide_region_* / slide_pixels_per_step` with
    // `total_steps: $N_step` -- the N_step variable is auto-added to
    // the editor's variables block by insertPolarYaml.
    const cur = AppState.polarPreprocess.current;
    const rAG = airGapEffectiveR();
    if (cur.air_gap_as_slide && rAG > 0) {
        const inside = (cur.air_gap_slide_side === 'inside');
        const rOuter = Math.max(1, cur.r_outer_px || 0);
        const region_start = inside ? 0   : rAG;
        const region_end   = inside ? rAG : Math.max(rAG + 1, rOuter);
        // Emit the slide region as PHYSICAL radii in metres (consistent with
        // polar_domain). Decimal literals are the solver's metre marker;
        // integer literals keep the legacy pixel meaning.
        // The air-gap marker is measured in SOURCE image pixels, while nr is
        // the user-selected OUTPUT resolution.  Do not divide by nr: that
        // makes changing nr silently move the physical slide band.  Map the
        // source radius through the actual warp interval instead.
        const warpStartPx = Math.max(0, Math.round(Number(cur.r_inner_px) || 0));
        const warpEndPx = Math.max(warpStartPx + 1, Math.round(Number(cur.r_outer_px) || 0));
        const pxToR = (px) => {
            const t = Math.max(0, Math.min(1, (Number(px) - warpStartPx) / (warpEndPx - warpStartPx)));
            return (rs + (re - rs) * t).toPrecision(8);
        };
        // Phase K: derive N_step / N_slide from ntheta so the slide
        // simulates one full rotation in N_step steps of N_slide pixels
        // each (subject to 32 ≤ N_step ≤ 256). The values themselves
        // live in the variables: block; this YAML only references the
        // $N_step / $N_slide tokens so the user can retune by editing
        // a single variable.
        // Slide direction = the warp axis perpendicular to r.
        const slideDir = (ro === 'horizontal') ? 'vertical' : 'horizontal';
        lines.push('');
        lines.push(`# Sliding ${inside ? 'the inner' : 'the outer'} air-gap band changes the field at each transient step.`);
        lines.push(`# Side: ${inside ? 'inside the air gap' : 'outside the air gap'}`);
        lines.push('# Decimal slide bounds are metres; integer bounds are legacy pixel indices.');
        lines.push('#   decimal literal (0.05)  = PHYSICAL metres — the solver converts to pixels');
        lines.push('#                             via the mesh (polar: radius; cartesian: x/y)');
        lines.push('#   integer literal (212)   = pixel index (legacy)');
        lines.push('# Increase total_steps for smoother motion (longer runtime); increase slide_pixels_per_step for larger jumps.');
        lines.push('transient:');
        lines.push('  enabled: true');
        lines.push('  enable_sliding: true');
        lines.push('  total_steps: $N_step');
        lines.push(`  slide_direction: ${slideDir}`);
        lines.push(`  slide_region_start: ${pxToR(region_start)}`);
        lines.push(`  slide_region_end: ${pxToR(region_end)}`);
        lines.push('  slide_pixels_per_step: $N_slide');
        lines.push('  # parallel_chunks: 3   # optional: shorter wall time, but roughly 3x memory');
    }
    // Phase BA: surface the nonlinear_solver / coarsening knobs even when
    // they aren't active in this template, so a user reading the inserted
    // YAML in Ace sees them as a discoverable optional section.
    // v1.6: also append the optional (commented) domain_decomposition block --
    // polar only, so the DD accuracy mode is discoverable from the generated YAML.
    return ensureDDHintBlock(ensureSolverHintBlock(lines.join('\n') + '\n'));
}

// Build the cartesian coordinate_system / mesh block. mesh.dx and .dy are
// auto-sized from the detected r_outer (in pixels) and the user-supplied
// r_outer_physical (in metres) so the user gets a meaningful default.
// Build a cartesian coordinate_system / mesh block. Used by two callers:
//   1) the Polar Preprocess modal's "save as cartesian" target (opts omitted;
//      the mesh is sized from the detected outer radius), and
//   2) the standalone "Cartesian / Linear template" button (opts carries the
//      image dimensions + physical scale so a linear-motor-style config —
//      periodic travel axis, linear slide skeleton — is emitted directly,
//      without going through polar detection).
// v1.6.1: enriched to emit boundary_conditions, a commented linear-slide
// transient skeleton, and a materials hint so the generated cartesian config
// is a usable starting point rather than a bare mesh.
export function buildCartesianYamlBlock(filename, opts) {
    opts = opts || {};
    const lines = [];
    let dxdy;
    if (opts.dxdy != null && opts.dxdy > 0) {
        // Standalone path: mesh sized from a user-supplied physical width.
        dxdy = opts.dxdy;
        lines.push('# Auto-generated starting point for a Cartesian/linear model. Review scale and materials before solving.');
        if (opts.widthPx > 0 && opts.widthM > 0) {
            lines.push('# Smaller dx/dy resolves finer features but increases memory and runtime:');
            lines.push(`#   dx = dy = width_m / width_px = ${opts.widthM} / ${opts.widthPx} ≈ ${dxdy.toExponential(4)} m`);
        } else {
            lines.push(`# Mesh: dx = dy = ${dxdy.toExponential(4)} m (edit to match your image scale).`);
        }
    } else {
        // Polar-modal "save as cartesian" path: size from the detected radius.
        const pp = AppState.polarPreprocess;
        const cur = (pp && pp.current) || {};
        const det = (pp && pp.detection) || {};
        const r_outer_px = (cur.r_outer_px > 0) ? cur.r_outer_px : (det.r_outer_px || 0);
        const r_outer_m  = (cur.r_outer_physical > 0) ? cur.r_outer_physical : 1.0;
        lines.push('# Auto-generated by Polar Preprocess (cartesian save target).');
        if (r_outer_px > 0) {
            dxdy = r_outer_m / r_outer_px;
            lines.push('# Initial cell size from the detected physical radius; smaller cells increase resolution and cost:');
            lines.push(`#   dx = dy = r_outer_physical / r_outer_px = ${r_outer_m} / ${r_outer_px} ≈ ${dxdy.toExponential(4)} m`);
        } else {
            dxdy = 0.2e-3;
            lines.push('# Outer radius detection unavailable; falling back to dx = dy = 0.2 mm.');
            lines.push('# Adjust mesh.dx / mesh.dy to match your image scale.');
        }
    }
    lines.push('coordinate_system: cartesian');
    lines.push('mesh:');
    lines.push(`  dx: ${dxdy}`);
    lines.push(`  dy: ${dxdy}`);
    // Boundary conditions. For a linear machine (or an unwrapped rotary strip)
    // the travel axis is periodic (one pole pitch => anti-periodic via value: -1)
    // and the cross-stack axis is Dirichlet (Az = 0 on the outer yoke surfaces).
    lines.push('boundary_conditions:');
    lines.push('  # Travel axis (direction of motion): periodic for an infinite linear array.');
    lines.push('  # Use value: -1.0 for ANTI-periodic when the image is a single pole pitch.');
    lines.push('  left:   { type: periodic,  value: 1.0 }');
    lines.push('  right:  { type: periodic,  value: 1.0 }');
    lines.push('  # Cross-stack axis (across the air gap / yokes): Az = 0 on the outer surfaces.');
    lines.push('  top:    { type: dirichlet, value: 0.0 }');
    lines.push('  bottom: { type: dirichlet, value: 0.0 }');
    // Phase E.2: image_path is documentation only (solver reads argv[2]).
    lines.push('# The CLI image argument is authoritative; this filename records the image used to choose the mesh scale.');
    lines.push(`image_path: ${filename}`);
    // Materials: when the caller supplied a colour-detection result, embed a
    // materials: entry per detected colour (defaults: mu_r 1.0 / jz 0) so the
    // template is runnable immediately; the Detect Colors modal (opened right
    // after) refines these into presets / coils / magnets and its insert
    // REPLACES this block. Fall back to the old hint comment when detection
    // was unavailable.
    const detCols = opts.detectedColors;
    if (Array.isArray(detCols) && detCols.length > 0) {
        lines.push('# Detected regions start as air-like (mu_r 1, jz 0). Set steel, coil, and magnet properties before solving.');
        lines.push('materials:');
        for (const c of detCols) {
            const [r, g, b] = c.rgb;
            const hex = c.rgb.map(v => v.toString(16).padStart(2, '0')).join('');
            const ratio = (typeof c.ratio === 'number') ? ` (coverage: ${(c.ratio * 100).toFixed(1)}%)` : '';
            lines.push(`  material_${hex}:`);
            lines.push(`    rgb: [${r}, ${g}, ${b}]`);
            lines.push(`    mu_r: 1.0       # Set permeability${ratio}`);
            lines.push('    jz: 0.0');
            if (c.antialias === true) lines.push('    anti_aliasing: true');
        }
    } else {
        lines.push('# materials: run "Detect Colors & Generate YAML Template" on this image to');
        lines.push('#            populate rgb -> {mu_r | B-H | magnetization | jz} for each region.');
    }
    lines.push(...femSwitchCommentLines());
    // Commented LINEAR-slide transient skeleton (the linear-motor analogue of the
    // rotary sweep). Left commented because the slide region is image-specific.
    lines.push('# --- Optional: linear motion (mover translation along the travel axis) ---');
    lines.push('# transient:');
    lines.push('#   enabled: true');
    lines.push('#   enable_sliding: true');
    lines.push('#   total_steps: $N_step');
    lines.push('#   slide_direction: horizontal   # shift columns along the travel axis');
    lines.push('#   # UNITS: decimal literal (0.05) = PHYSICAL metres (auto-converted to pixels');
    lines.push('#   #        via mesh dx/dy); integer literal (110) = pixel index (legacy).');
    lines.push('#   slide_region_start: 0.0       # start of the moving band [m]');
    lines.push(`#   slide_region_end: ${(opts.heightPx > 0 && opts.dxdy > 0 ? (opts.heightPx * opts.dxdy).toPrecision(6) : '0.1')}    # end of the moving band [m] (= full image height)`);
    lines.push('#   slide_pixels_per_step: $N_slide');
    lines.push('#   # parallel_chunks: 3          # shorter wall time, but roughly 3x memory');
    lines.push('# variables:');
    lines.push('#   N_step: 100');
    lines.push('#   N_slide: 2');
    // Optional-controls hint block (nonlinear_solver defaults, EW recommended).
    return ensureSolverHintBlock(lines.join('\n') + '\n');
}

// Standalone "Cartesian / Linear template" entry point. Generates a usable
// cartesian config from the currently uploaded image WITHOUT the polar
// detection flow (the user's linear-motor / unwrapped-strip use case). Mesh
// scale comes from a physical-width prompt; the rest is a linear-machine
// skeleton (periodic travel axis, Dirichlet cross-stack, commented linear
// slide). Saved as a new config and loaded, mirroring insertPolarYaml.
export async function insertCartesianTemplate() {
    const filename = AppState.uploadedImageFilename;
    if (!filename) {
        showStatus('solverStatus', 'Upload an image first', 'error');
        return;
    }
    // Image pixel dimensions from the already-loaded preview element.
    const imgEl = document.getElementById('uploadedImage');
    const widthPx  = (imgEl && imgEl.naturalWidth)  || 0;
    const heightPx = (imgEl && imgEl.naturalHeight) || 0;
    // Physical width sets the mesh scale (the single most important number for
    // a cartesian run). Prompt with a sensible default; blank -> 0.2 mm,
    // Cancel -> abort without inserting anything.
    let dxdy = 0.2e-3, widthM = 0;
    const ans = window.prompt(
        'Physical width of the image in millimetres?\n' +
        '(sets the mesh: dx = dy = width / pixels. Leave blank for a 0.2 mm default.)',
        '100');
    if (ans === null) return;   // user pressed Cancel
    if (ans.trim() !== '' && widthPx > 0) {
        const mm = Number(ans);
        if (isFinite(mm) && mm > 0) { widthM = mm / 1000; dxdy = widthM / widthPx; }
    }
    // Colour detection (same engine as the Detect Colors modal) so the
    // generated template ships with a materials: entry per region — parity
    // with the polar flow's detection-driven material setup. Best-effort:
    // on failure the template falls back to the hint comment.
    showStatus('solverStatus', 'Detecting material colors…', 'info');
    let detectedColors = null;
    try {
        const det = await detectColorsInternal({ rareThreshold: 0.05, blendTolerance: 8 });
        if (det && Array.isArray(det.colors) && det.colors.length > 0) {
            detectedColors = det.colors;
        }
    } catch (_) { /* fall back to hint comment */ }

    const block = buildCartesianYamlBlock(filename, { dxdy, widthPx, heightPx, widthM, detectedColors });

    const baseName = String(filename).replace(/\.[^./\\]+$/, '');
    const newConfigName = `${baseName}_cartesian.yaml`;
    try {
        const res = await fetch('/api/config', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ userId: AppState.userId, file: newConfigName, content: block }),
        }).then(r => r.json());
        if (!res.success) throw new Error(res.error || 'save failed');
    } catch (err) {
        showStatus('solverStatus', `Failed to save "${newConfigName}": ${err.message}`, 'error');
        return;
    }
    try { await refreshConfigList(); } catch (_) { /* best effort */ }
    const select = document.getElementById('configFileSelect');
    if (select) { select.value = newConfigName; try { await loadConfig(); } catch (_) {} }
    else if (AppState.aceEditor) { AppState.aceEditor.setValue(block, -1); }
    switchTab('config');
    if (detectedColors) {
        showStatus('solverStatus',
            `New config "${newConfigName}" created with ${detectedColors.length} detected material(s). ` +
            `Assign presets / coils / magnetization in the Detect Colors dialog.`,
            'success');
        // Open the full assignment UI (library presets, coil groups,
        // magnetization editors). Its "Insert" REPLACES the placeholder
        // materials block we just wrote, so there is no duplication.
        try { await detectColors(); } catch (_) { /* modal is optional */ }
    } else {
        showStatus('solverStatus',
            `New config "${newConfigName}" created and loaded. ` +
            `Run Detect Colors to fill in materials, then adjust boundary_conditions / mesh.`,
            'success');
    }
}
