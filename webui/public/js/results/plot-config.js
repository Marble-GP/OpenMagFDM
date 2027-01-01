// Plot configuration dialog.
import { AppState } from '../core/state.js';
import { escapeHtml } from '../core/ui.js';
import { fluxFilterControls } from '../plots/flux-linkage.js';
import { plotDefinitions } from './dashboard.js';
import { getCurrentResultPath } from './field-data.js';
import { refreshAllPlots } from './polar-view.js';

const PLOT_THEME_CHOICES = ['Viridis','Cividis','Rainbow','Hot','Bluered','RdBu','Electric'];

function plotColorPicker(plotId, selected) {
    const value = selected || 'Viridis';
    const names = PLOT_THEME_CHOICES.includes(value) ? PLOT_THEME_CHOICES : [value, ...PLOT_THEME_CHOICES];
    const swatch = name => `<span class="plot-color-swatch" aria-hidden="true" style="background:${PlotColorThemes[name] || '#ddd'}"></span>`;
    return `<details class="plot-color-picker"><summary><span class="plot-color-current">${escapeHtml(value)}</span>${swatch(value)}</summary>
        <input type="hidden" id="colorscale_${plotId}" value="${escapeHtml(value)}">
        <div class="plot-color-options">${names.map(name => `<button type="button" data-color-theme="${escapeHtml(name)}" onclick="selectPlotColor(this)">${escapeHtml(name)}${swatch(name)}</button>`).join('')}</div></details>`;
}

export function selectPlotColor(button) {
    const picker = button.closest('.plot-color-picker'), name = button.dataset.colorTheme;
    picker.querySelector('input').value = name;
    picker.querySelector('.plot-color-current').textContent = name;
    picker.querySelector('summary .plot-color-swatch').style.background = PlotColorThemes[name] || '#ddd';
    picker.open = false;
    picker.querySelector('summary').focus();
}

/**
 * Open plot configuration modal
 */
export function openPlotConfigModal() {
    const modal = document.getElementById('plotConfigModal');
    const listDiv = document.getElementById('plotConfigList');

    // Get dashboard plots
    const items = AppState.gridStack ? AppState.gridStack.getGridItems() : [];

    if (items.length === 0) {
        listDiv.innerHTML = '<p>No plots on dashboard</p>';
        modal.style.display = 'flex';
        return;
    }

    let html = '';
    items.forEach(item => {
        const plotId = item.getAttribute('data-plot-id');
        const plotType = item.getAttribute('data-plot-type');
        const title = plotDefinitions[plotType]?.name || plotType || 'Unknown Plot';

        // Debug: log if plotType or plotId is undefined
        if (!plotType || !plotId) {
            console.warn('Missing attributes for item:', {
                plotId: plotId,
                plotType: plotType,
                element: item,
                allAttributes: Array.from(item.attributes).map(a => `${a.name}="${a.value}"`)
            });
        }

        const config = AppState.plotConfigs[plotId] || {};
        const isHeatmap = ['az_heatmap', 'b_magnitude', 'h_magnitude', 'mu_distribution', 'energy_density', 'jz_distribution', 'iron_loss_density'].includes(plotType);
        const isTimeSeries = ['force_x_time', 'force_y_time', 'torque_time', 'energy_time', 'virtual_work'].includes(plotType);

        html += `
            <div class="plot-config-item" data-plot-id="${plotId}">
                <h4>${title}</h4>

                <!-- X-axis range -->
                <div class="config-row">
                    <label>X-axis:</label>
                    <input type="radio" name="xRange_${plotId}" value="auto" ${!config.xRange || config.xRange === 'auto' ? 'checked' : ''}
                           onchange="toggleRangeInputs('${plotId}', 'x', 'auto')">
                    <label>Auto</label>
                    <input type="radio" name="xRange_${plotId}" value="fixed" ${config.xRange && config.xRange !== 'auto' ? 'checked' : ''}
                           onchange="toggleRangeInputs('${plotId}', 'x', 'fixed')">
                    <label>Fixed:</label>
                    <input type="number" id="xMin_${plotId}" value="${config.xRange && config.xRange !== 'auto' ? config.xRange[0] : ''}"
                           placeholder="min" ${!config.xRange || config.xRange === 'auto' ? 'disabled' : ''}>
                    <span>to</span>
                    <input type="number" id="xMax_${plotId}" value="${config.xRange && config.xRange !== 'auto' ? config.xRange[1] : ''}"
                           placeholder="max" ${!config.xRange || config.xRange === 'auto' ? 'disabled' : ''}>
                </div>

                <!-- Y-axis range -->
                <div class="config-row">
                    <label>Y-axis:</label>
                    <input type="radio" name="yRange_${plotId}" value="auto" ${!config.yRange || config.yRange === 'auto' ? 'checked' : ''}
                           onchange="toggleRangeInputs('${plotId}', 'y', 'auto')">
                    <label>Auto</label>
                    <input type="radio" name="yRange_${plotId}" value="fixed" ${config.yRange && config.yRange !== 'auto' ? 'checked' : ''}
                           onchange="toggleRangeInputs('${plotId}', 'y', 'fixed')">
                    <label>Fixed:</label>
                    <input type="number" id="yMin_${plotId}" value="${config.yRange && config.yRange !== 'auto' ? config.yRange[0] : ''}"
                           placeholder="min" ${!config.yRange || config.yRange === 'auto' ? 'disabled' : ''}>
                    <span>to</span>
                    <input type="number" id="yMax_${plotId}" value="${config.yRange && config.yRange !== 'auto' ? config.yRange[1] : ''}"
                           placeholder="max" ${!config.yRange || config.yRange === 'auto' ? 'disabled' : ''}>
                </div>
        `;

        if (['flux_linkage_time', 'back_emf_time'].includes(plotType)) {
            html += fluxFilterControls(plotId);
        }

        if (isHeatmap) {
            html += `
                <!-- Z-axis (colorscale) range -->
                <div class="config-row">
                    <label>Colour scale:</label>
                    <input type="radio" name="zRange_${plotId}" value="auto" ${!config.zRange || config.zRange === 'auto' ? 'checked' : ''}
                           onchange="toggleRangeInputs('${plotId}', 'z', 'auto')">
                    <label>Auto</label>
                    <input type="radio" name="zRange_${plotId}" value="fixed" ${config.zRange && config.zRange !== 'auto' ? 'checked' : ''}
                           onchange="toggleRangeInputs('${plotId}', 'z', 'fixed')">
                    <label>Fixed:</label>
                    <input type="number" id="zMin_${plotId}" value="${config.zRange && config.zRange !== 'auto' ? config.zRange[0] : ''}"
                           placeholder="min" ${!config.zRange || config.zRange === 'auto' ? 'disabled' : ''}>
                    <span>to</span>
                    <input type="number" id="zMax_${plotId}" value="${config.zRange && config.zRange !== 'auto' ? config.zRange[1] : ''}"
                           placeholder="max" ${!config.zRange || config.zRange === 'auto' ? 'disabled' : ''}>
                </div>

                <!-- Colorscale theme -->
                <div class="config-row">
                    <label>Colour theme:</label>
                    ${plotColorPicker(plotId, config.colorscale)}
                </div>
            `;
        }

        html += `
            </div>
        `;
    });

    listDiv.innerHTML = html;
    modal.style.display = 'flex';
}

/**
 * Close plot configuration modal
 */
export function closePlotConfigModal() {
    const modal = document.getElementById('plotConfigModal');
    modal.style.display = 'none';
}

/**
 * Toggle range input fields based on auto/fixed selection
 */
export function toggleRangeInputs(plotId, axis, mode) {
    const minInput = document.getElementById(`${axis}Min_${plotId}`);
    const maxInput = document.getElementById(`${axis}Max_${plotId}`);

    if (mode === 'auto') {
        minInput.disabled = true;
        maxInput.disabled = true;
    } else {
        minInput.disabled = false;
        maxInput.disabled = false;
    }
}

/**
 * Apply plot configurations
 */
export function applyPlotConfigs() {
    const items = AppState.gridStack ? AppState.gridStack.getGridItems() : [];

    const fluxFilters = new Map();
    for (const item of items) {
        const plotId = item.getAttribute('data-plot-id');
        if (!document.getElementById('fluxMode_' + plotId)) continue;
        const errorBox = document.getElementById('fluxError_' + plotId);
        errorBox.textContent = '';
        try {
            fluxFilters.set(plotId, {...FluxFilter.options({
                mode: document.getElementById('fluxMode_' + plotId).value,
                window: document.getElementById('fluxWindow_' + plotId).value,
                period: document.getElementById('fluxPeriod_' + plotId).value
            }), resultPath: getCurrentResultPath()});
        } catch (error) { errorBox.textContent = error.message; errorBox.focus(); return; }
    }

    items.forEach(item => {
        const plotId = item.getAttribute('data-plot-id');
        const plotType = item.getAttribute('data-plot-type');

        const config = {};

        // X-axis range
        const xRangeMode = document.querySelector(`input[name="xRange_${plotId}"]:checked`)?.value;
        if (xRangeMode === 'fixed') {
            const xMin = parseFloat(document.getElementById(`xMin_${plotId}`)?.value);
            const xMax = parseFloat(document.getElementById(`xMax_${plotId}`)?.value);
            if (!isNaN(xMin) && !isNaN(xMax)) {
                config.xRange = [xMin, xMax];
            }
        } else {
            config.xRange = 'auto';
        }

        // Y-axis range
        const yRangeMode = document.querySelector(`input[name="yRange_${plotId}"]:checked`)?.value;
        if (yRangeMode === 'fixed') {
            const yMin = parseFloat(document.getElementById(`yMin_${plotId}`)?.value);
            const yMax = parseFloat(document.getElementById(`yMax_${plotId}`)?.value);
            if (!isNaN(yMin) && !isNaN(yMax)) {
                config.yRange = [yMin, yMax];
            }
        } else {
            config.yRange = 'auto';
        }

        // Z-axis range (heatmaps only)
        const isHeatmap = ['az_heatmap', 'b_magnitude', 'h_magnitude', 'mu_distribution', 'energy_density', 'jz_distribution', 'iron_loss_density'].includes(plotType);
        if (isHeatmap) {
            const zRangeMode = document.querySelector(`input[name="zRange_${plotId}"]:checked`)?.value;
            if (zRangeMode === 'fixed') {
                const zMin = parseFloat(document.getElementById(`zMin_${plotId}`)?.value);
                const zMax = parseFloat(document.getElementById(`zMax_${plotId}`)?.value);
                if (!isNaN(zMin) && !isNaN(zMax)) {
                    config.zRange = [zMin, zMax];
                }
            } else {
                config.zRange = 'auto';
            }

            // Colorscale
            const colorscale = document.getElementById(`colorscale_${plotId}`)?.value;
            config.colorscale = colorscale || 'Viridis';
        }

        if (fluxFilters.has(plotId)) config.fluxFilter = fluxFilters.get(plotId);

        // Save config
        AppState.plotConfigs[plotId] = config;
    });

    // Refresh all plots with new configurations
    refreshAllPlots();

    // Close modal
    closePlotConfigModal();
}

/**
 * Reset all plot configurations to auto
 */
export function resetAllPlotConfigs() {
    AppState.plotConfigs = {};
    refreshAllPlots();
    closePlotConfigModal();
}
