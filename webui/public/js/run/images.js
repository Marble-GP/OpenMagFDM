// Input image: upload, selection and display.
import { recall, remember } from '../core/remember.js';
import { AppState } from '../core/state.js';
import { clearProblem, showStatus } from '../core/ui.js';
import { workspaceFileMeta } from '../core/workspace-files.js';
import { refreshImageList } from './image-list.js';
import { attachPixelRulers, attachZoomPan } from './image-viewer.js';
import { checkInputImageNoise } from './polar-preprocess.js';

export async function handleImageUpload(event) {
    const file = event.target.files[0];
    if (!file) return;

    // Show preview
    const reader = new FileReader();
    let failed = false;
    reader.onload = (e) => {
        if (failed) return;
        const img = document.getElementById('uploadedImage');
        img.src = e.target.result;
        AppState.uploadedImage = file;
        showImage(true);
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
        remember('image', result.filename);
        showStatus('solverStatus', `Image uploaded: ${result.filename}`, 'success');

        // Refresh image list
        await refreshImageList();
        document.getElementById('imageSelect').value = result.filename;
        document.getElementById('uploadedImage').dispatchEvent(new Event('load')); // its name is known now
        // Probe for AA-noise so the warning banner + filter button can
        // surface in the Input Image panel without the user having to
        // open Detect Colors or Polar Preprocess first.
        checkInputImageNoise(result.filename);
    } catch (error) {
        failed = true;
        // Not on the server: show the image that a run would take, if there is one.
        if (AppState.uploadedImageFilename) {
            document.getElementById('uploadedImage').src = `/uploads/${AppState.userId}/${AppState.uploadedImageFilename}?reload=${Date.now()}`;
        } else {
            document.getElementById('uploadedImage').removeAttribute('src');
            showImage(false);
        }
        showStatus('solverStatus', `Upload error: ${error.message}`, 'error');
    }
}

export function loadSelectedImage() {
    const select = document.getElementById('imageSelect');
    const filename = select.value;
    if (!filename) return;

    AppState.uploadedImageFilename = filename;
    remember('image', filename);
    const img = document.getElementById('uploadedImage');
    img.src = `/uploads/${AppState.userId}/${filename}?reload=${Date.now()}`;
    AppState.imageSelectedAt = Date.now();
    showImage(true);
    clearProblem('solverStatus');
    checkInputImageNoise(filename);
}

// The image of the last visit, or the only one there is, while no other one was chosen.
export function openLastImage() {
    const select = document.getElementById('imageSelect'), last = recall('image');
    const images = [...select.options].map(option => option.value).filter(Boolean);
    const image = images.includes(last) ? last : images.length === 1 ? images[0] : null;
    if (AppState.uploadedImageFilename || !image) return;
    select.value = image;
    loadSelectedImage();
}

function showImage(shown) {
    document.getElementById('uploadedImage').classList.toggle('hidden', !shown);
    for (const id of ['imageTools', 'imageMore']) document.getElementById(id).hidden = !shown;
    document.getElementById('imageDrop').hidden = shown;
    if (!shown) document.getElementById('inputImageNoiseBanner').hidden = true;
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
            remember('image', null);
            showImage(false);
            document.getElementById('imageFacts').textContent = '';
            document.getElementById('uploadedImage').dispatchEvent(new Event('load')); // the review forgets its size and colours
        }
    } catch (error) {
        showStatus('solverStatus', `Delete error: ${error.message}`, 'error');
    }
}

// Wire the input image of the run page into the zoom-pan viewer with
// pixel rulers. The wrapper's visibility mirrors the img's 'hidden' class
// (kept in sync via MutationObserver so the existing show/hide sites work).
export function initInputImageViewer() {
    const wrap = document.getElementById('inputImageRulerWrap');
    const container = document.getElementById('inputImageZoomContainer');
    const stage = document.getElementById('inputImageZoomStage');
    const img = document.getElementById('uploadedImage');
    if (!wrap || !container || !stage || !img) return;
    attachZoomPan(container, stage, {
        indicatorEl: document.getElementById('inputImageZoomIndicator'), fitEl: img,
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
