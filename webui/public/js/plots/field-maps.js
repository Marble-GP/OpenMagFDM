// Colour maps: Az, Jz, |B|, |H|, permeability, energy density.
import { AppState } from '../core/state.js';
import { getCoarseningMaskArray } from './coarsening-mask.js';
import { plotHeatmap } from './plotly-base.js';
import { loadFieldData } from '../results/field-data.js';
import { calculateMagneticField, flipVertical } from '../results/field-math.js';
import { ensureDashboardRenderContext, isRenderContextCurrent } from '../results/render-context.js';

export async function renderAzHeatmap(containerId, step, renderContext = null) {
    renderContext = ensureDashboardRenderContext(containerId, step, renderContext);
    const data = await loadFieldData(
        'Az', step, renderContext.resultPath, renderContext.controller.signal
    );
    // Flip data from analysis coordinate system (y-up) to image coordinate system (y-down)
    const flipped = flipVertical(data);
    // C++ solver already outputs fully-interpolated Az grid (bilinear at inactive cells).
    // No JS re-interpolation needed — Gauss-Seidel would create visible dots at active cells.
    await plotHeatmap(containerId, flipped, 'Az [Wb/m]', true, false, renderContext, true);
}

export async function renderJzDistribution(containerId, step, renderContext = null) {
    renderContext = ensureDashboardRenderContext(containerId, step, renderContext);
    const data = await loadFieldData(
        'Jz', step, renderContext.resultPath, renderContext.controller.signal
    );
    // Flip data from analysis coordinate system (y-up) to image coordinate system (y-down)
    const flipped = flipVertical(data);
    await plotHeatmap(containerId, flipped, 'Jz [A/m²]', true, false, renderContext, true);
}

export async function renderBMagnitude(containerId, step, renderContext = null) {
    renderContext = ensureDashboardRenderContext(containerId, step, renderContext);
    const analysisConditions = AppState.analysisConditions;
    // Use grid spacing from analysis conditions
    const dx = analysisConditions ? analysisConditions.dx : 0.001;
    const dy = analysisConditions ? analysisConditions.dy : 0.001;

    // Load Az and Mu with caching
    const azData = await loadFieldData(
        'Az', step, renderContext.resultPath, renderContext.controller.signal
    );
    const muData = await loadFieldData(
        'Mu', step, renderContext.resultPath, renderContext.controller.signal
    );

    // Flip data from analysis coordinate system (y-up) to image coordinate system (y-down)
    const azFlipped = flipVertical(azData);
    const muFlipped = flipVertical(muData);

    // Load coarsening mask for coarsening-aware B computation (image coords, matches flipped Az)
    const resultPath = renderContext.resultPath;
    const maskResult = await getCoarseningMaskArray(
        resultPath,
        step,
        renderContext.controller.signal
    ).catch(error => {
        if ((error && error.name === 'AbortError') ||
            error?.code === 'FIELD_MEMORY_BUDGET') throw error;
        return null;
    });
    const activeMask = maskResult ? maskResult.mask : null;

    const { B } = calculateMagneticField(
        azFlipped, muFlipped, dx, dy, activeMask, renderContext.analysisConditions
    );

    await plotHeatmap(containerId, B, '|B| [T]', true, false, renderContext);
}

export async function renderHMagnitude(containerId, step, renderContext = null) {
    renderContext = ensureDashboardRenderContext(containerId, step, renderContext);
    const analysisConditions = AppState.analysisConditions;
    // Check if nonlinear materials are present and enabled
    const hasNonlinear = analysisConditions?.nonlinear_solver?.has_nonlinear_materials;
    const nlEnabled = analysisConditions?.nonlinear_solver?.enabled;

    if (hasNonlinear && nlEnabled) {
        // For nonlinear materials: load H directly from solver output (H.csv)
        try {
            const hData = await loadFieldData(
                'H', step, renderContext.resultPath, renderContext.controller.signal
            );
            // Flip data from analysis coordinate system (y-up) to image coordinate system (y-down)
            const hFlipped = flipVertical(hData);
            await plotHeatmap(containerId, hFlipped, '|H| [A/m] (solver)', true, false, renderContext);
            return;
        } catch (error) {
            if ((error && error.name === 'AbortError') || !isRenderContextCurrent(renderContext)) throw error;
            console.warn('H.csv not found, falling back to calculation from Az and Mu:', error);
        }
    }

    // For linear materials: calculate H from Az and Mu
    const dx = analysisConditions ? analysisConditions.dx : 0.001;
    const dy = analysisConditions ? analysisConditions.dy : 0.001;

    // Load Az and Mu with caching
    const azData = await loadFieldData(
        'Az', step, renderContext.resultPath, renderContext.controller.signal
    );
    const muData = await loadFieldData(
        'Mu', step, renderContext.resultPath, renderContext.controller.signal
    );

    // Flip data from analysis coordinate system (y-up) to image coordinate system (y-down)
    const azFlipped = flipVertical(azData);
    const muFlipped = flipVertical(muData);

    // Load coarsening mask for coarsening-aware H computation
    const resultPath = renderContext.resultPath;
    const maskResult = await getCoarseningMaskArray(
        resultPath,
        step,
        renderContext.controller.signal
    ).catch(error => {
        if ((error && error.name === 'AbortError') ||
            error?.code === 'FIELD_MEMORY_BUDGET') throw error;
        return null;
    });
    const activeMask = maskResult ? maskResult.mask : null;

    const { H } = calculateMagneticField(
        azFlipped, muFlipped, dx, dy, activeMask, renderContext.analysisConditions
    );

    await plotHeatmap(containerId, H, '|H| [A/m] (calculated)', true, false, renderContext);
}

export async function renderMuDistribution(containerId, step, renderContext = null) {
    renderContext = ensureDashboardRenderContext(containerId, step, renderContext);
    const data = await loadFieldData(
        'Mu', step, renderContext.resultPath, renderContext.controller.signal
    );
    // Flip data from analysis coordinate system (y-up) to image coordinate system (y-down)
    let flipped = flipVertical(data);

    // C++ solver outputs fully-interpolated Mu grid — no frontend interpolation needed

    await plotHeatmap(containerId, flipped, 'μ [H/m]', true, true, renderContext);
}

export async function renderEnergyDensity(containerId, step, renderContext = null) {
    renderContext = ensureDashboardRenderContext(containerId, step, renderContext);
    const data = await loadFieldData(
        'EnergyDensity', step, renderContext.resultPath, renderContext.controller.signal
    );
    // Flip data from analysis coordinate system (y-up) to image coordinate system (y-down)
    const flipped = flipVertical(data);
    await plotHeatmap(containerId, flipped, 'Energy [J/m³]', true, false, renderContext);
}
