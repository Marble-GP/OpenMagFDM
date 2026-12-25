// Polar display options.
import { recall, remember } from '../core/remember.js';
import { AppState } from '../core/state.js';
import { updateAllPlots } from './dashboard.js';
import { calculateFullModelMultiplier } from './polar-transform.js';

/**
 * Update polar controls visibility and info based on loaded conditions
 */
export function updatePolarControls() {
    const polarControls = document.getElementById('polarControls');
    const polarInfo = document.getElementById('polarInfo');
    const fullModelMultiplier = document.getElementById('fullModelMultiplier');

    if (!AppState.analysisConditions) {
        polarControls.style.display = 'none';
        polarInfo.textContent = '';
        return;
    }

    const isPolar = AppState.analysisConditions.coordinate_system === 'polar';
    AppState.isPolarCoordinates = isPolar;

    if (!isPolar) {
        polarControls.style.display = 'none';
        polarInfo.textContent = ''; // it stands in the menu, not among the controls
        return;
    }

    // Show polar controls
    polarControls.style.display = '';

    // Calculate full model multiplier from theta_range
    // Check both locations: top-level theta_range and polar.theta_range
    const thetaRange = AppState.analysisConditions.polar?.theta_range
        || AppState.analysisConditions.theta_range
        || 0;
    const multiplier = calculateFullModelMultiplier(thetaRange);
    AppState.polarFullModelMultiplier = multiplier;

    if (multiplier > 1) {
        fullModelMultiplier.textContent = multiplier;
        polarInfo.textContent = `The model covers ${(thetaRange * 180 / Math.PI).toFixed(1)}°, 1/${multiplier} of the machine.`;
    } else {
        fullModelMultiplier.textContent = '1';
        polarInfo.textContent = `The model covers ${(thetaRange * 180 / Math.PI).toFixed(1)}${Math.abs(thetaRange - 2 * Math.PI) < 0.02 ? '°, the whole machine.' : '°. The full machine cannot be drawn from it.'}`;
    }
    document.getElementById('polarFullModel').disabled = multiplier <= 1;
    if (multiplier <= 1) { AppState.polarFullModel = false; document.getElementById('polarFullModel').checked = false; }
}

const keepView = () => remember('view', { arc: AppState.polarCartesianTransform, full: AppState.polarFullModel });

/**
 * Toggle cartesian transform for polar coordinates
 */
export function toggleCartesianTransform() {
    const checkbox = document.getElementById('polarCartesianTransform');
    AppState.polarCartesianTransform = checkbox.checked;
    // the full machine is drawn in the arc view only
    if (!checkbox.checked && AppState.polarFullModel) {
        AppState.polarFullModel = false;
        document.getElementById('polarFullModel').checked = false;
    }
    keepView();

    // Refresh all plots including dashboard
    refreshAllPlots();
}

/**
 * Same scale on both axes of the arc view; remembered by the browser
 */
export function togglePolarAspectLock(checked) {
    AppState.polarAspectLocked = checked;
    try { localStorage.setItem('omfdm.polarAspectLocked', String(checked)); } catch {}
    refreshAllPlots();
}

export function initPolarView() {
    const view = recall('view') || {};
    AppState.polarCartesianTransform = document.getElementById('polarCartesianTransform').checked = view.arc === true;
    AppState.polarFullModel = document.getElementById('polarFullModel').checked = view.full === true;
    try { AppState.polarAspectLocked = localStorage.getItem('omfdm.polarAspectLocked') !== 'false'; } catch {}
    document.getElementById('polarAspectLocked').checked = AppState.polarAspectLocked;
}

/**
 * Toggle full model expansion for polar coordinates
 */
export function toggleFullModel() {
    const checkbox = document.getElementById('polarFullModel');
    AppState.polarFullModel = checkbox.checked;

    // If full model is enabled, cartesian transform should also be enabled
    if (AppState.polarFullModel && !AppState.polarCartesianTransform) {
        document.getElementById('polarCartesianTransform').checked = true;
        AppState.polarCartesianTransform = true;
    }
    keepView();

    // Refresh all plots including dashboard
    refreshAllPlots();
}

/**
 * Refresh all plots in the dashboard (for when polar transform settings change)
 */
export function refreshAllPlots() {
    void updateAllPlots().catch(error => {
        if (!error || error.name !== 'AbortError') {
            console.error('Dashboard refresh failed:', error);
        }
    });
}
