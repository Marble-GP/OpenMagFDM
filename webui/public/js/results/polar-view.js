// Polar display options.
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
        return;
    }

    const isPolar = AppState.analysisConditions.coordinate_system === 'polar';
    AppState.isPolarCoordinates = isPolar;

    if (!isPolar) {
        polarControls.style.display = 'none';
        return;
    }

    // Show polar controls
    polarControls.style.display = 'block';

    // Calculate full model multiplier from theta_range
    // Check both locations: top-level theta_range and polar.theta_range
    const thetaRange = AppState.analysisConditions.polar?.theta_range
        || AppState.analysisConditions.theta_range
        || 0;
    const multiplier = calculateFullModelMultiplier(thetaRange);
    AppState.polarFullModelMultiplier = multiplier;

    if (multiplier > 1) {
        fullModelMultiplier.textContent = multiplier;
        polarInfo.textContent = `θ range: ${(thetaRange * 180 / Math.PI).toFixed(1)}° ≈ 2π/${multiplier} → Full model available`;
    } else {
        fullModelMultiplier.textContent = 'N';
        polarInfo.textContent = `θ range: ${(thetaRange * 180 / Math.PI).toFixed(1)}° → Full model not available`;
        // Disable full model checkbox if not available
        document.getElementById('polarFullModel').disabled = (multiplier === 1);
    }
}

/**
 * Toggle cartesian transform for polar coordinates
 */
export function toggleCartesianTransform() {
    const checkbox = document.getElementById('polarCartesianTransform');
    AppState.polarCartesianTransform = checkbox.checked;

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

export function initPolarAspectLock() {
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
