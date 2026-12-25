// Page "Model & Run".
import { AppState } from '../core/state.js';
import {
    closeDetectColorsModal, copyDetectedYaml, detectColors, detectRefreshLibraryList,
    insertMaterialsSection, rerunDetect,
} from '../run/detect-colors.js';
import { refreshImageList } from '../run/image-list.js';
import { closeImagePropertiesModal, openImagePropertiesModal } from '../run/image-properties.js';
import {
    deleteSelectedImage, handleImageUpload, initInputImageViewer, loadSelectedImage, openLastImage,
} from '../run/images.js';
import {
    closeMagnetizationPreviewModal, openMagnetizationPreviewModal, renderMagnetizationFieldOverlay,
} from '../run/magnetization-preview.js';
import {
    applyPolarTransform, closePolarPreprocessModal, insertPolarYaml, openPolarPreprocessModal,
    rerunPolarDetect, savePolarImage, snapToDetectedPeriod, switchPolarView, useAirGapAsInner,
} from '../run/polar-preprocess.js';
import {
    applyQuantizeFilter, closeQuantizeFilterModal, openQuantizeFilterModal, runAutoTune,
} from '../run/quantize.js';
import { checkModel3d, refreshModel3d, uploadModel3d } from '../run/model3d.js';
import { drawReview, followLastRun, readImage } from '../run/review.js';
import { runMeshOnly, runSolver } from '../run/solver.js';
import { insertCartesianTemplate } from '../run/yaml-templates.js';
import { Workbench } from '../shell/workbench.js';

export const handlers = {
    applyPolarTransform, applyQuantizeFilter, checkModel3d, closeDetectColorsModal, closeImagePropertiesModal,
    closeMagnetizationPreviewModal, closePolarPreprocessModal, closeQuantizeFilterModal,
    copyDetectedYaml, deleteSelectedImage, detectColors, detectRefreshLibraryList, handleImageUpload,
    insertCartesianTemplate, insertMaterialsSection, insertPolarYaml, loadSelectedImage,
    openImagePropertiesModal, openMagnetizationPreviewModal, openPolarPreprocessModal,
    openQuantizeFilterModal, renderMagnetizationFieldOverlay, rerunDetect, rerunPolarDetect,
    runAutoTune, runMeshOnly, runSolver, savePolarImage, snapToDetectedPeriod, switchPolarView,
    uploadModel3d, useAirGapAsInner,
};

export async function init() {
    initInputImageViewer();
    document.getElementById('uploadedImage').addEventListener('load', readImage);
    followLastRun();
    Workbench.onChange(() => {
        drawReview();
        if (AppState.currentTab !== 'run') return;
        void refreshModel3d();
        void showLoadedResult(); // a 3D configuration may have given way to a 2D one
    });
    await refreshImageList();
    openLastImage();
}

export function enter() {
    document.getElementById('inputImagePanel').classList.remove('opened'); // Files opens it for an image
    Workbench.refresh();
    void refreshModel3d(true); // files may have come or gone on another page
    void showLoadedResult();
}

// The result that the results page has loaded, when there is one.
async function showLoadedResult() {
    if (!AppState.resultsData.currentResult) return;
    const { showResultPreview } = await import('../results/load-result.js');
    await showResultPreview();
}
