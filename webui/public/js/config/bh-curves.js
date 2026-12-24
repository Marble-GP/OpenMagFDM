// B-H and mu_r curves of the active material library.
import { loadLibraries } from '../core/libraries.js';
import { AppState } from '../core/state.js';
import {
    createBHRenderContext, isRenderContextCurrent, newPlotForRender, preparePlotlyContainer,
    showPlotMessage,
} from '../results/render-context.js';

// Evaluate a tinyexpr-style mu_r formula string at a given H value.
// Replaces $H with the numeric value and maps tinyexpr names to JS Math.
function evaluateMuFormula(formula, H) {
    const expr = formula
        .replace(/\$H/g, `(${H})`)
        .replace(/\bmu0\b/g, '(4*Math.PI*1e-7)')  // vacuum permeability
        .replace(/\bpi\b/g, 'Math.PI')
        .replace(/\bexp\s*\(/g, 'Math.exp(')
        .replace(/\bsin\s*\(/g, 'Math.sin(')
        .replace(/\bcos\s*\(/g, 'Math.cos(')
        .replace(/\bsqrt\s*\(/g, 'Math.sqrt(')
        .replace(/\babs\s*\(/g, 'Math.abs(')
        .replace(/\bln\s*\(/g, 'Math.log(')      // ln = natural log
        .replace(/\blog\s*\(/g, 'Math.log10(')   // tinyexpr log = log10
        .replace(/\bpow\s*\(/g, 'Math.pow(')
        .replace(/\^/g, '**');                    // tinyexpr power operator
    try {
        // eslint-disable-next-line no-new-func
        const v = Function(`'use strict'; return (${expr})`)();
        return (isFinite(v) && v > 0) ? v : NaN;
    } catch (_) {
        return NaN;
    }
}

// Load the active library (AppState.selectedLibrary) and populate the
// material list in the B-H Curves pane left column.
export async function loadBHMaterialList() {
    const listEl    = document.getElementById('libBHMaterialList');
    const plotEl    = document.getElementById('libBHPlotContainer');
    AppState.bhListController?.abort();
    const listController = new AbortController();
    const listGeneration = ++AppState.bhListGeneration;
    const selectedLibrary = AppState.selectedLibrary;
    AppState.bhListController = listController;
    const isListCurrent = () =>
        !listController.signal.aborted &&
        AppState.bhListGeneration === listGeneration &&
        AppState.bhListController === listController &&
        AppState.selectedLibrary === selectedLibrary;

    AppState.bhRenderController?.abort();
    AppState.bhRenderController = null;
    AppState.bhRenderGeneration++;
    AppState.currentBHMaterial = null;
    const toolbar = document.getElementById('libBHToolbar');
    if (toolbar) toolbar.style.display = 'none';
    listEl.innerHTML = '';
    preparePlotlyContainer(plotEl);

    if (!selectedLibrary) {
        listEl.innerHTML = `<div style="color:#888; font-size:0.82rem; padding:8px; line-height:1.5;">
            No active library.<br>
            Open a library file,<br>click <em>Use This Library</em>,<br>then return here.</div>`;
        if (AppState.bhListController === listController) {
            AppState.bhListController = null;
        }
        return;
    }

    try {
        await loadLibraries('plotly');
        const response = await fetch(
            `/api/material-libraries/${encodeURIComponent(selectedLibrary)}?userId=${AppState.userId}`,
            { signal: listController.signal }
        );
        if (!response.ok) throw new Error('Failed to load library');
        const content = await response.text();
        if (!isListCurrent()) return;

        const doc = jsyaml.load(content) || {};
        // Combine material_presets and materials sections
        const presets = Object.assign({}, doc.material_presets || {}, doc.materials || {});
        const names   = Object.keys(presets);

        if (names.length === 0) {
            listEl.innerHTML = '<div style="color:#888; font-size:0.82rem; padding:8px;">No materials in library.</div>';
            return;
        }

        // Header showing which library is active
        const hdr = document.createElement('div');
        hdr.style.cssText = 'font-weight:600; font-size:0.8125rem; margin-bottom:8px; color:#495057; word-break:break-all;';
        hdr.textContent   = selectedLibrary;
        listEl.appendChild(hdr);

        // Build clickable material list
        let firstItem = null;
        for (const name of names) {
            const props = presets[name];
            const mur   = props && props.mu_r;
            const bh    = props && props['B-H'];
            const mag   = props && props.magnetization;
            // Classify: B-H array / mu_r array / formula / constant / magnet (Br)
            const isBH      = (Array.isArray(bh) && bh.length === 2 && Array.isArray(bh[0]))
                           || (typeof bh === 'string' && bh.trim() !== '');
            const isArray   = !isBH && Array.isArray(mur) && mur.length === 2 && Array.isArray(mur[0]);
            const isFormula = !isBH && !isArray && typeof mur === 'string' && mur.trim() !== '';
            // isMagnet: has constant Br (no explicit B-H), treated as linear demagnetization curve
            const isMagnet  = !isBH && mag && typeof mag.Br === 'number';
            const isConst   = !isBH && !isMagnet && typeof mur === 'number';
            const hasPlot   = isBH || isArray || isFormula || isConst || isMagnet;

            const item = document.createElement('div');
            item.className  = 'lib-file-item';
            item.dataset.matname = name;
            item.style.cssText = 'padding:5px 8px; cursor:pointer; border-radius:3px;'
                               + ' font-size:0.82rem; word-break:break-all; line-height:1.4;';
            item.title = isBH      ? 'B-H curve [[H],[B]]'
                       : isArray   ? 'Array μr(H)'
                       : isFormula ? 'Formula μr($H)'
                       : isMagnet  ? `Permanent magnet  Br = ${mag.Br} T`
                       : isConst   ? `Constant μr = ${mur}`
                       :             'No B-H / μr data';

            // Badge
            const badge = document.createElement('span');
            badge.style.cssText = 'float:right; font-size:0.8125rem; border-radius:8px; padding:1px 5px; margin-left:4px;'
                                + (isBH      ? 'background:#fff3cd; color:#856404;'
                                  : isArray   ? 'background:#d4edda; color:#155724;'
                                  : isFormula ? 'background:#cce5ff; color:#004085;'
                                  : isMagnet  ? 'background:#fce4ec; color:#880e4f;'
                                  : isConst   ? 'background:#f8d7da; color:#721c24;'
                                  :             'background:#f0f0f0; color:#888;');
            badge.textContent = isBH      ? 'B-H'
                              : isArray   ? 'arr'
                              : isFormula ? 'fn'
                              : isMagnet  ? 'Br'
                              : isConst   ? 'const'
                              :             '—';
            item.appendChild(badge);
            item.appendChild(document.createTextNode(name));

            item.onclick = () => {
                listEl.querySelectorAll('.lib-file-item[data-matname]').forEach(el => el.classList.remove('active'));
                item.classList.add('active');
                // The renderer owns both plot and no-data states, so it can
                // abort/purge an older Plotly render and reset the toolbar.
                requestBHCurveRender(name, props);
            };

            listEl.appendChild(item);
            if (!firstItem) firstItem = { item, name, props, hasPlot };
        }

        // Auto-select the first material with plottable data (or just first)
        const autoSelect = names.reduce((found, name) => {
            if (found) return found;
            const p   = presets[name];
            const bh  = p && p['B-H'];
            const mur = p && p.mu_r;
            const mg  = p && p.magnetization;
            if ((Array.isArray(bh) && bh.length === 2 && Array.isArray(bh[0]))
                || (typeof bh === 'string' && bh.trim() !== '')
                || (Array.isArray(mur) && mur.length === 2 && Array.isArray(mur[0]))
                || typeof mur === 'string' || typeof mur === 'number'
                || (mg && typeof mg.Br === 'number')) {
                return { name, props: p };
            }
            return null;
        }, null) || (names.length > 0 ? { name: names[0], props: presets[names[0]] } : null);

        if (autoSelect) {
            if (!isListCurrent()) return;
            const target = listEl.querySelector(`[data-matname="${CSS.escape(autoSelect.name)}"]`);
            if (target) target.classList.add('active');
            requestBHCurveRender(autoSelect.name, autoSelect.props);
        }

    } catch (e) {
        if (e && e.name === 'AbortError') return;
        if (isListCurrent()) {
            listEl.innerHTML = `<div style="color:#c62828; font-size:0.82rem; padding:8px;">Error: ${e.message}</div>`;
        }
    } finally {
        if (AppState.bhListController === listController) {
            AppState.bhListController = null;
        }
    }
}

// Render dual-axis B-H / μr-H Plotly chart for a single material.
// Handles three data sources:
//   1. B-H: [[H,...],[B,...]]   — B values are direct; μr derived from B/μ₀H
//   2. mu_r: [[H,...],[μr,...]] — μr direct; B = μ₀·μr·H
//   3. mu_r: formula / constant
function requestBHCurveRender(name, props) {
    void renderBHCurveForMaterial(name, props).catch(error => {
        if (!error || error.name !== 'AbortError') console.error('B-H render failed:', error);
    });
}

async function renderBHCurveForMaterial(name, props) {
    const host = document.getElementById('libBHPlotContainer');
    const toolbar   = document.getElementById('libBHToolbar');
    if (!host) return;
    preparePlotlyContainer(host);
    const container = document.createElement('div');
    container.style.cssText = 'width:100%; height:100%;';
    host.appendChild(container);
    const renderContext = createBHRenderContext(container);
    preparePlotlyContainer(container, renderContext);

    AppState.currentBHMaterial = { name, props };

    const MU_0   = 4 * Math.PI * 1e-7;
    const bh     = props && props['B-H'];
    const mur    = props && props.mu_r;
    const bhType = (props && props['bh_type']) || 'auto';

    // Determine X-axis type from checkbox (default: log)
    const logCb = document.getElementById('libBHLogX');
    const xtype = (logCb && !logCb.checked) ? 'linear' : 'log';

    // Log-spaced H axis for formula / constant evaluation (1 to 1e5 A/m)
    const H_log = Array.from({ length: 200 }, (_, i) => Math.pow(10, i * 5 / 199));

    let H_arr = null, B_arr = null, mur_arr = null;
    let isDashed = false;
    let isDemag = false;  // demagnetization curve (H < 0)

    // --- Case 1a: B-H: formula string "expr($H)" ---
    if (typeof bh === 'string' && bh.trim() !== '') {
        // Evaluate over H range 1e-3..1e5 A/m (real materials saturate well below 1e5)
        const H_log = Array.from({ length: 200 }, (_, i) => Math.pow(10, -3 + i * 8 / 199));
        const bhFormula = bh.trim();
        const evalB = (H) => {
            const expr = bhFormula
                .replace(/\$H/g, `(${H})`)
                .replace(/\bmu0\b/g, '(4*Math.PI*1e-7)')  // vacuum permeability
                .replace(/\bpi\b/g, 'Math.PI')
                .replace(/\bexp\s*\(/g, 'Math.exp(')
                .replace(/\bsin\s*\(/g, 'Math.sin(')
                .replace(/\bcos\s*\(/g, 'Math.cos(')
                .replace(/\btanh\s*\(/g, 'Math.tanh(')
                .replace(/\bsqrt\s*\(/g, 'Math.sqrt(')
                .replace(/\babs\s*\(/g, 'Math.abs(')
                .replace(/\bln\s*\(/g, 'Math.log(')
                .replace(/\blog\s*\(/g, 'Math.log10(')
                .replace(/\bpow\s*\(/g, 'Math.pow(')
                .replace(/\^/g, '**');
            try { return Function(`'use strict'; return (${expr})`)(); }
            catch (_) { return NaN; }
        };
        const Br            = evalB(0);
        const treatAsMagnet = (bhType === 'magnet') || (bhType === 'auto' && isFinite(Br) && Math.abs(Br) > 1e-9);
        const treatAsSoft   = (bhType === 'soft');

        if (treatAsMagnet && !treatAsSoft) {
            // Demagnetization formula: sample H ∈ [-1e6, -1] A/m, log-spaced in |H|
            // Extended to 5 MA/m to cover strong demagnetizing fields
            const N = 200;
            const H_neg = Array.from({ length: N }, (_, i) =>
                -Math.pow(10, i * Math.log10(1e6) / (N - 1)));  // magnitude: 1 → 1e6
            const pairs = H_neg.map(H => [H, evalB(H)]).filter(([, B]) => isFinite(B));
            if (isFinite(Br)) pairs.push([0, Br]);   // remanence point at H=0
            pairs.sort((a, b) => a[0] - b[0]);        // ascending H (most-negative first)
            if (pairs.length > 1) {
                H_arr   = pairs.map(p => p[0]);
                B_arr   = pairs.map(p => p[1]);
                mur_arr = null;
                isDemag = true;
            }
        } else {
            // Soft magnet or no remanence: sample H ∈ [1e-3, 1e5] A/m
            const useBr = treatAsSoft ? 0 : (isFinite(Br) ? Br : 0);
            const H_ok  = H_log.filter(H => isFinite(evalB(H)));
            if (H_ok.length > 1) {
                H_arr   = H_ok;
                B_arr   = H_arr.map(H => evalB(H));
                mur_arr = H_arr.map((H, i) => Math.max(1, (B_arr[i] - useBr) / (MU_0 * H)));
            }
        }

    // --- Case 1b: B-H: [[H],[B]] ---
    } else if (Array.isArray(bh) && bh.length === 2 &&
        Array.isArray(bh[0]) && Array.isArray(bh[1]) &&
        bh[0].length === bh[1].length && bh[0].length >= 2) {

        if (bh[0].some(h => h < -1e-12)) {
            // --- Demagnetization curve (H < 0, second quadrant) ---
            // Sort by H ascending (most negative first → H≈0 at end)
            const pairs = bh[0].map((h, i) => [h, bh[1][i]]).sort((a, b) => a[0] - b[0]);
            H_arr   = pairs.map(p => p[0]);
            B_arr   = pairs.map(p => p[1]);
            mur_arr = null;
            isDemag = true;

        } else {
            // --- Normal magnetization curve (H >= 0) ---
            const H_raw = [...bh[0]];
            const B_raw = [...bh[1]];

            // Detect remanence: if H[0]=0 and B[0]≠0
            const Br = (Math.abs(H_raw[0]) < 1e-12 && Math.abs(B_raw[0]) > 1e-12) ? B_raw[0] : 0;

            // Prepend implicit (0,0) if first H > 0
            if (H_raw[0] > 1e-12) { H_raw.unshift(0); B_raw.unshift(0); }

            B_arr = B_raw;

            // Compute μr: μr(H=0) from initial slope; μr(H>0) = (B-Br)/(μ₀H)
            mur_arr = [];
            if (H_raw.length >= 2 && H_raw[1] > 0) {
                const mu0_val = (B_raw[1] - Br) / (MU_0 * H_raw[1]);
                mur_arr.push(Math.max(1, mu0_val));
            } else {
                mur_arr.push(1);
            }
            for (let i = 1; i < H_raw.length; i++) {
                if (H_raw[i] <= 1e-15) continue;
                mur_arr.push(Math.max(1, (B_raw[i] - Br) / (MU_0 * H_raw[i])));
            }

            H_arr = H_raw;
        }

    // --- Case 2: mu_r: [[H],[μr]] ---
    } else if (Array.isArray(mur) && mur.length === 2 &&
               Array.isArray(mur[0]) && Array.isArray(mur[1]) &&
               mur[0].length === mur[1].length && mur[0].length > 0) {
        H_arr   = mur[0];
        mur_arr = mur[1];
        B_arr   = H_arr.map((H, i) => MU_0 * mur_arr[i] * H);

    // --- Case 3: mu_r: formula string ---
    } else if (typeof mur === 'string' && mur.trim() !== '') {
        const pts = H_log
            .map(H => ({ H, mu: evaluateMuFormula(mur, H) }))
            .filter(p => !isNaN(p.mu) && p.mu > 0);
        if (pts.length > 0) {
            H_arr   = pts.map(p => p.H);
            mur_arr = pts.map(p => p.mu);
            B_arr   = H_arr.map((H, i) => MU_0 * mur_arr[i] * H);
        }

    // --- Case 4: magnetization.Br: constant (linear permanent magnet, no explicit B-H) ---
    // Must come before the "constant mu_r" case: NdFeB presets have both mu_r:1.05
    // and magnetization.Br, so magnet detection must take priority.
    // Models the linear second-quadrant demagnetization line: B = Br + μ₀·μr·H
    // Hcb = Br / (μ₀·μr)   (coercive field where B = 0)
    } else if (props && props.magnetization && typeof props.magnetization.Br === 'number') {
        const Br_val   = props.magnetization.Br;
        const mu_r_val = (typeof mur === 'number') ? mur : 1.05;  // default recoil μr for NdFeB
        const Hcb      = Br_val / (MU_0 * mu_r_val);
        const H_max_demag = 1e6;  // extend to 1 MA/m to cover strong demagnetizing fields
        const H_min = -Math.max(Hcb, H_max_demag);
        const N = 200;
        H_arr   = Array.from({ length: N + 1 }, (_, i) => H_min + i * (-H_min) / N);
        B_arr   = H_arr.map(H => Br_val + MU_0 * mu_r_val * H);
        mur_arr = null;
        isDemag = true;
        isDashed = true;  // straight line → dashed style

    // --- Case 5: mu_r: constant (non-magnet soft material) ---
    } else if (typeof mur === 'number') {
        H_arr   = [1, 1e5];
        mur_arr = [mur, mur];
        B_arr   = H_arr.map(H => MU_0 * mur * H);
        isDashed = true;
    }

    if (!H_arr || !B_arr) {
        showPlotMessage(
            container,
            '<div style="color:#888; text-align:center; padding:40px; font-size:0.9rem;">'
                + 'No plottable B-H / μr data for this material.</div>',
            renderContext
        );
        if (toolbar) toolbar.style.display = 'none';
        return;
    }

    const plotH = Math.max(350, host.offsetHeight || 0);

    // Keep checkbox label in sync: "Log |H| axis" for demagnetization, "Log X axis" otherwise
    const logLabelNode = logCb && logCb.nextSibling;
    if (logLabelNode) logLabelNode.textContent = isDemag ? ' Log |H| axis' : ' Log X axis';

    // ---- Demagnetization curve (H < 0): single B trace ----
    if (isDemag) {
        if (toolbar) toolbar.style.display = '';  // show log/linear checkbox

        const useLogH  = logCb && logCb.checked;
        const Br_demag = B_arr[B_arr.length - 1];  // B at H=0 (remanence)

        // Find Hcb: interpolate the H where B crosses zero.
        // H_arr is sorted ascending (most-negative first); data may extend beyond Hcb.
        let Hcb_demag = H_arr[0];  // fallback: leftmost H
        for (let i = 0; i < B_arr.length - 1; i++) {
            if (B_arr[i] <= 0 && B_arr[i + 1] > 0) {
                const t = -B_arr[i] / (B_arr[i + 1] - B_arr[i]);
                Hcb_demag = H_arr[i] + t * (H_arr[i + 1] - H_arr[i]);
                break;
            }
        }

        let x_data, y_data, x_title, x_type;
        if (useLogH) {
            // Show |H| on log scale (exclude H=0)
            const filtered = H_arr.map((h, i) => [Math.abs(h), B_arr[i]])
                                   .filter(([h]) => h > 1e-12)
                                   .sort((a, b) => a[0] - b[0]);  // ascending |H|
            x_data  = filtered.map(p => p[0]);
            y_data  = filtered.map(p => p[1]);
            x_title = '|H| [A/m]';
            x_type  = 'log';
        } else {
            x_data  = H_arr;
            y_data  = B_arr;
            x_title = 'H [A/m]';
            x_type  = 'linear';
        }

        // log|H| mode: axis is reversed (Hcb on left, Br on right).
        // ax offsets are flipped vs the non-reversed case so text stays inside the plot.
        const annotations = useLogH ? [
            { x: x_data[0], y: y_data[0], xref: 'x', yref: 'y',
              text: `Br ≈ ${Br_demag.toFixed(3)} T`,
              showarrow: true, arrowhead: 2, ax: -50, ay: -20,
              font: { color: '#e05252', size: 12 } },
            { x: Math.abs(Hcb_demag), y: 0,
              xref: 'x', yref: 'y',
              text: `Hcb = ${(Math.abs(Hcb_demag) / 1000).toFixed(0)} kA/m`,
              showarrow: true, arrowhead: 2, ax: 30, ay: -25,
              font: { color: '#555', size: 12 } }
        ] : [
            { x: 0, y: Br_demag, xref: 'x', yref: 'y',
              text: `Br = ${Br_demag.toFixed(3)} T`,
              showarrow: true, arrowhead: 2, ax: 40, ay: -20,
              font: { color: '#e05252', size: 12 } },
            { x: Hcb_demag, y: 0, xref: 'x', yref: 'y',
              text: `Hcb = ${(Math.abs(Hcb_demag) / 1000).toFixed(0)} kA/m`,
              showarrow: true, arrowhead: 2, ax: 30, ay: -25,
              font: { color: '#555', size: 12 } }
        ];

        try {
            await newPlotForRender(container, [{
            x: x_data, y: y_data,
            mode: isDashed ? 'lines' : 'lines+markers',
            name: 'B [T]',
            line:   { width: 2, color: '#e05252', ...(isDashed ? { dash: 'dash' } : {}) },
            ...(isDashed ? {} : { marker: { size: 4, color: '#e05252' } }),
            hovertemplate: `${useLogH ? '|H|' : 'H'}=%{x:.4g} A/m<br>B=%{y:.4g} T<extra></extra>`
        }], {
            title:  { text: `<b>${name}</b>`, font: { size: 14 } },
            xaxis:  { title: x_title, type: x_type, exponentformat: 'power',
                      ...(useLogH ? { autorange: 'reversed' } : {}) },
            yaxis:  { title: 'B [T]', rangemode: 'tozero', exponentformat: 'power',
                      titlefont: { color: '#e05252' }, tickfont: { color: '#e05252' } },
            shapes: useLogH ? [
                { type: 'line', x0: 0, x1: 1, y0: 0, y1: 0,
                  xref: 'paper', yref: 'y',
                  line: { color: '#bbb', dash: 'dot', width: 1 } }
            ] : [
                { type: 'line', x0: 0, x1: 0, y0: 0, y1: 1,
                  xref: 'x', yref: 'paper',
                  line: { color: '#bbb', dash: 'dot', width: 1 } },
                { type: 'line', x0: 0, x1: 1, y0: 0, y1: 0,
                  xref: 'paper', yref: 'y',
                  line: { color: '#bbb', dash: 'dot', width: 1 } }
            ],
            annotations,
            margin:     { t: 45, l: 65, r: 30, b: 55 },
            height:     plotH,
            showlegend: false
            }, { responsive: true, displayModeBar: false }, renderContext);
        } catch (error) {
            if ((error && error.name === 'AbortError') ||
                !isRenderContextCurrent(renderContext, container)) return;
            console.error('B-H demagnetization plot failed:', error);
            showPlotMessage(container, '<div style="color:#c62828; padding:40px; text-align:center;">Failed to render B-H plot</div>', renderContext);
        }
        return;
    }

    // ---- Normal B-H / μr curve ----
    const markerSize = (Array.isArray(bh) || Array.isArray(mur)) ? 4 : 0;
    const mode = isDashed ? 'lines' : (markerSize > 0 ? 'lines+markers' : 'lines');

    // B on left axis (y1), μr on right axis (y2)
    // For log X axis: skip H=0 point (Plotly handles gracefully but avoids log(0))
    const useLog = xtype === 'log';
    const hFilter = (_, i) => !useLog || H_arr[i] > 0;

    const H_plot    = H_arr.filter(hFilter);
    const B_plot    = B_arr.filter((_, i) => hFilter(null, i));
    const mur_plot  = mur_arr.filter((_, i) => hFilter(null, i));

    const traceB = {
        x: H_plot, y: B_plot,
        mode, name: 'B [T]', yaxis: 'y1',
        line: { width: 2, color: '#e05252', dash: isDashed ? 'dash' : 'solid' },
        ...(markerSize > 0 ? { marker: { size: markerSize, color: '#e05252' } } : {}),
        hovertemplate: 'H=%{x:.4g} A/m<br>B=%{y:.4g} T<extra></extra>'
    };

    const traceMur = {
        x: H_plot, y: mur_plot,
        mode, name: 'μr', yaxis: 'y2',
        line: { width: 2, color: '#667eea', dash: isDashed ? 'dash' : 'solid' },
        ...(markerSize > 0 ? { marker: { size: markerSize, color: '#667eea' } } : {}),
        hovertemplate: 'H=%{x:.4g} A/m<br>μr=%{y:.4g}<extra></extra>'
    };

    try {
        await newPlotForRender(container, [traceB, traceMur], {
        title:  { text: `<b>${name}</b>`, font: { size: 14 } },
        xaxis:  { title: 'H [A/m]', type: xtype, exponentformat: 'power' },
        yaxis:  { title: 'B [T]', exponentformat: 'power',
                  titlefont: { color: '#e05252' }, tickfont: { color: '#e05252' } },
        yaxis2: { title: 'μr', overlaying: 'y', side: 'right', exponentformat: 'power',
                  titlefont: { color: '#667eea' }, tickfont: { color: '#667eea' } },
        margin:     { t: 45, l: 65, r: 70, b: 55 },
        height:     plotH,
        legend:     { x: 0.02, y: 0.98, bgcolor: 'rgba(255,255,255,0.8)', bordercolor: '#ccc', borderwidth: 1 },
        showlegend: true
        }, { responsive: true, displayModeBar: false }, renderContext);
    } catch (error) {
        if ((error && error.name === 'AbortError') ||
            !isRenderContextCurrent(renderContext, container)) return;
        console.error('B-H plot failed:', error);
        showPlotMessage(container, '<div style="color:#c62828; padding:40px; text-align:center;">Failed to render B-H plot</div>', renderContext);
        return;
    }

    if (toolbar && isRenderContextCurrent(renderContext, container)) toolbar.style.display = '';
}

// Called when the log/linear checkbox changes.
export function onLibBHAxisChange() {
    if (AppState.currentBHMaterial) {
        requestBHCurveRender(AppState.currentBHMaterial.name, AppState.currentBHMaterial.props);
    }
}
