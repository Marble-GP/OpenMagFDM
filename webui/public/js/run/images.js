// Input image: upload, selection and display.
import { AppState } from '../core/state.js';
import { showStatus } from '../core/ui.js';
import { workspaceFileMeta } from '../core/workspace-files.js';
import { refreshImageList } from './image-list.js';
import { attachPixelRulers, attachZoomPan } from './image-viewer.js';
import { checkInputImageNoise } from './polar-preprocess.js';

export async function handleImageUpload(event) {
    const file = event.target.files[0];
    if (!file) return;

    // Show preview
    const reader = new FileReader();
    reader.onload = (e) => {
        const img = document.getElementById('uploadedImage');
        img.src = e.target.result;
        img.classList.remove('hidden');
        AppState.uploadedImage = file;
    };
    reader.readAsDataURL(file);

    // Upload to server
    try {
        const formData = new FormData();
        formData.append('image', file);
        formData.append('userId', AppState.userId);

        const response = await fetch('/api/upload-image', {
            method: 'POST',
            body: formData
        });

        if (!response.ok) {
            const errorData = await response.json();
            throw new Error(errorData.error || 'Failed to upload image');
        }

        const result = await response.json();
        AppState.uploadedImageFilename = result.filename;
        showStatus('solverStatus', `Image uploaded: ${result.filename}`, 'success');
        document.getElementById('detectColorsBtn').style.display = 'block';
        document.getElementById('polarizeBtn').style.display = 'block';
        document.getElementById('magPreviewBtn').style.display = 'block';
        document.getElementById('cartesianTemplateBtn').style.display = 'block';
        document.getElementById('imagePropsBtn').style.display = 'block';

        // Refresh image list
        await refreshImageList();
        // Probe for AA-noise so the warning banner + filter button can
        // surface in the Input Image panel without the user having to
        // open Detect Colors or Polar Preprocess first.
        checkInputImageNoise(result.filename);
    } catch (error) {
        showStatus('solverStatus', `Upload error: ${error.message}`, 'error');
    }
}

export function loadSelectedImage() {
    const select = document.getElementById('imageSelect');
    const filename = select.value;
    if (!filename) {
        showStatus('solverStatus', 'Please select an image', 'error');
        return;
    }

    AppState.uploadedImageFilename = filename;
    const img = document.getElementById('uploadedImage');
    img.src = `/uploads/${AppState.userId}/${filename}?reload=${Date.now()}`;
    AppState.imageSelectedAt = Date.now();
    img.classList.remove('hidden');
    document.getElementById('detectColorsBtn').style.display = 'block';
    document.getElementById('polarizeBtn').style.display = 'block';
    document.getElementById('cartesianTemplateBtn').style.display = 'block';
    const _mpb = document.getElementById('magPreviewBtn'); if (_mpb) _mpb.style.display = 'block';
    const _ipb = document.getElementById('imagePropsBtn'); if (_ipb) _ipb.style.display = 'block';
    showStatus('solverStatus', `Image loaded: ${filename}`, 'success');
    checkInputImageNoise(filename);
}

export async function deleteSelectedImage() {
    const select = document.getElementById('imageSelect');
    const filename = select.value;
    if (!filename) {
        showStatus('solverStatus', 'Please select an image to delete', 'error');
        return;
    }

    if (!confirm(`Delete ${filename}?`)) return;

    try {
        const response = await fetch(`/api/images/${filename}?userId=${AppState.userId}`, {
            method: 'DELETE', headers: {'If-Match': (await workspaceFileMeta(`images/${filename}`)).revision}
        });

        if (!response.ok) throw new Error('Failed to delete image');

        showStatus('solverStatus', 'Image deleted successfully', 'success');
        await refreshImageList();

        // Clear if this was the selected image
        if (AppState.uploadedImageFilename === filename) {
            AppState.uploadedImageFilename = null;
            document.getElementById('uploadedImage').classList.add('hidden');
            document.getElementById('detectColorsBtn').style.display = 'none';
            document.getElementById('polarizeBtn').style.display = 'none';
            document.getElementById('magPreviewBtn').style.display = 'none';
            document.getElementById('cartesianTemplateBtn').style.display = 'none';
            document.getElementById('imagePropsBtn').style.display = 'none';
            document.getElementById('quantizeFilterBtn').style.display = 'none';
            document.getElementById('inputImageNoiseBanner').style.display = 'none';
        }
    } catch (error) {
        showStatus('solverStatus', `Delete error: ${error.message}`, 'error');
    }
}

// Wire the Run & Preview tab's Input Image into the zoom-pan viewer with
// pixel rulers. The wrapper's visibility mirrors the img's 'hidden' class
// (kept in sync via MutationObserver so the existing show/hide sites work).
export function initInputImageViewer() {
    const wrap = document.getElementById('inputImageRulerWrap');
    const container = document.getElementById('inputImageZoomContainer');
    const stage = document.getElementById('inputImageZoomStage');
    const img = document.getElementById('uploadedImage');
    if (!wrap || !container || !stage || !img) return;
    attachZoomPan(container, stage, {
        indicatorEl: document.getElementById('inputImageZoomIndicator'),
    });
    const rulers = attachPixelRulers({
        topCanvas: document.getElementById('inputImageRulerTop'),
        leftCanvas: document.getElementById('inputImageRulerLeft'),
        containerEl: container, stageEl: stage, imgEl: img,
    });
    const sync = () => {
        const hidden = img.classList.contains('hidden');
        wrap.style.display = hidden ? 'none' : 'grid';
        if (!hidden && rulers) requestAnimationFrame(() => rulers.redraw());
    };
    new MutationObserver(sync).observe(img, { attributes: true, attributeFilter: ['class'] });
    img.addEventListener('load', () => {
        // A newly loaded image gets a fresh viewport.
        if (container._zoomPan) container._zoomPan.reset();
    });
    sync();
}
