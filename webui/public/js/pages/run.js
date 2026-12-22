// Page "Model & Run".
import {
    closeDetectColorsModal, copyDetectedYaml, detectColors, detectRefreshLibraryList,
    insertMaterialsSection, rerunDetect,
} from '../run/detect-colors.js';
import { refreshImageList } from '../run/image-list.js';
import { closeImagePropertiesModal, openImagePropertiesModal } from '../run/image-properties.js';
import {
    deleteSelectedImage, handleImageUpload, initInputImageViewer, loadSelectedImage,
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
import { runSolver, stopSolver } from '../run/solver.js';
import { insertCartesianTemplate } from '../run/yaml-templates.js';

export const handlers = {
    applyPolarTransform, applyQuantizeFilter, closeDetectColorsModal, closeImagePropertiesModal,
    closeMagnetizationPreviewModal, closePolarPreprocessModal, closeQuantizeFilterModal,
    copyDetectedYaml, deleteSelectedImage, detectColors, detectRefreshLibraryList, handleImageUpload,
    insertCartesianTemplate, insertMaterialsSection, insertPolarYaml, loadSelectedImage,
    openImagePropertiesModal, openMagnetizationPreviewModal, openPolarPreprocessModal,
    openQuantizeFilterModal, renderMagnetizationFieldOverlay, rerunDetect, rerunPolarDetect,
    runAutoTune, runSolver, savePolarImage, snapToDetectedPeriod, stopSolver, switchPolarView,
    useAirGapAsInner,
};

export async function init() {
    initInputImageViewer();
    await refreshImageList();
}
