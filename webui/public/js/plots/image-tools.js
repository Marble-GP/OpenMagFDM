// Image loading and filters for plot backgrounds.
import { createAbortError } from '../core/abort.js';
import { polarLookup } from '../results/polar-transform.js';

// Makes the dark pixels of a canvas transparent: field lines are drawn black.
export function clearDark(canvas) {
    const ctx = canvas.getContext('2d'), image = ctx.getImageData(0, 0, canvas.width, canvas.height), pixels = image.data;
    for (let i = 0; i < pixels.length; i += 4) if (pixels[i] + pixels[i + 1] + pixels[i + 2] <= 90) pixels[i + 3] = 0;
    ctx.putImageData(image, 0, 0);
    return canvas;
}

/**
 * Apply Sobel edge detection to an image URL
 * Returns a canvas with white background and black edges
 * @param {string} url - Image URL
 * @returns {Promise<HTMLCanvasElement>} - Canvas with edge detection result
 */
export async function applySobelEdgeDetection(url, signal = null) {
    const sourceUrl = signal ? await loadImageDataUrl(url, signal) : url;
    return new Promise((resolve, reject) => {
        const img = new Image();
        img.crossOrigin = 'Anonymous';

        img.onload = function() {
            const width = img.width;
            const height = img.height;

            // Create canvases
            const srcCanvas = document.createElement('canvas');
            srcCanvas.width = width;
            srcCanvas.height = height;
            const srcCtx = srcCanvas.getContext('2d');

            const dstCanvas = document.createElement('canvas');
            dstCanvas.width = width;
            dstCanvas.height = height;
            const dstCtx = dstCanvas.getContext('2d');

            // Draw source image
            srcCtx.drawImage(img, 0, 0);
            const srcData = srcCtx.getImageData(0, 0, width, height);
            const src = srcData.data;

            // Prepare output with white background
            const dstData = dstCtx.createImageData(width, height);
            const dst = dstData.data;

            // Convert to grayscale first (inline)
            const gray = new Float32Array(width * height);
            for (let i = 0; i < width * height; i++) {
                const idx = i * 4;
                gray[i] = 0.299 * src[idx] + 0.587 * src[idx + 1] + 0.114 * src[idx + 2];
            }

            // Sobel kernels
            const sobelX = [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]];
            const sobelY = [[-1, -2, -1], [0, 0, 0], [1, 2, 1]];

            // Apply Sobel filter
            for (let y = 1; y < height - 1; y++) {
                for (let x = 1; x < width - 1; x++) {
                    let gx = 0, gy = 0;

                    for (let ky = -1; ky <= 1; ky++) {
                        for (let kx = -1; kx <= 1; kx++) {
                            const pixel = gray[(y + ky) * width + (x + kx)];
                            gx += pixel * sobelX[ky + 1][kx + 1];
                            gy += pixel * sobelY[ky + 1][kx + 1];
                        }
                    }

                    // Calculate gradient magnitude
                    const magnitude = Math.sqrt(gx * gx + gy * gy);

                    const dstIdx = (y * width + x) * 4;
                    const srcIdx = (y * width + x) * 4;
                    const threshold = 30;

                    if (magnitude > threshold) {
                        // Edge: keep original pixel color
                        dst[dstIdx] = src[srcIdx];          // R
                        dst[dstIdx + 1] = src[srcIdx + 1];  // G
                        dst[dstIdx + 2] = src[srcIdx + 2];  // B
                    } else {
                        // Uniform area: white background
                        dst[dstIdx] = 255;      // R
                        dst[dstIdx + 1] = 255;  // G
                        dst[dstIdx + 2] = 255;  // B
                    }
                    dst[dstIdx + 3] = 255;  // A (opaque)
                }
            }

            // Handle edges (set to white)
            for (let x = 0; x < width; x++) {
                // Top row
                let idx = x * 4;
                dst[idx] = dst[idx + 1] = dst[idx + 2] = 255;
                dst[idx + 3] = 255;
                // Bottom row
                idx = ((height - 1) * width + x) * 4;
                dst[idx] = dst[idx + 1] = dst[idx + 2] = 255;
                dst[idx + 3] = 255;
            }
            for (let y = 0; y < height; y++) {
                // Left column
                let idx = (y * width) * 4;
                dst[idx] = dst[idx + 1] = dst[idx + 2] = 255;
                dst[idx + 3] = 255;
                // Right column
                idx = (y * width + width - 1) * 4;
                dst[idx] = dst[idx + 1] = dst[idx + 2] = 255;
                dst[idx + 3] = 255;
            }

            dstCtx.putImageData(dstData, 0, 0);
            resolve(dstCanvas);
        };

        img.onerror = function() {
            reject(new Error('Failed to load image for edge detection'));
        };

        img.src = sourceUrl;
    });
}

/**
 * Calculate appropriate number of contour lines based on image size
 * @param {number} width - Image width
 * @param {number} height - Image height
 * @returns {number} - Number of contour lines
 */
export function calculateContourLineCount(width, height) {
    // Target: approximately one line per 20-30 pixels (diagonal)
    const diagonal = Math.sqrt(width * width + height * height);
    const lineCount = Math.floor(diagonal / 25);
    // Clamp between 10 and 40 lines
    return Math.max(10, Math.min(40, lineCount));
}

/**
 * The picture of a polar grid as it lies in the plane, transparent outside the model
 * @param {HTMLCanvasElement} polarCanvas - A pixel per cell, the last row at θ (r_orientation horizontal) or r (vertical) of the start
 * @param {object} conditions - Analysis conditions
 * @param {number} repeats - Copies of the sector in the full machine
 * @returns {HTMLCanvasElement} - From -r_end to r_end on both sides, y upwards
 */
export function transformPolarImageToCartesian(polarCanvas, conditions, repeats = 1) {
    const { width, height } = polarCanvas, vertical = conditions.polar?.r_orientation === 'vertical';
    const nr = vertical ? height : width, ntheta = vertical ? width : height, at = polarLookup(conditions, nr, ntheta, repeats);
    const resolution = Math.min(Math.max(width, height) * 2, 4096), step = 2 * at.radius / resolution; // browsers draw no larger canvas than 16384 x 16384
    const canvas = document.createElement('canvas');
    canvas.width = canvas.height = resolution;
    const ctx = canvas.getContext('2d'), output = ctx.createImageData(resolution, resolution);
    const from = new Uint32Array(polarCanvas.getContext('2d').getImageData(0, 0, width, height).data.buffer), to = new Uint32Array(output.data.buffer);
    for (let y = 0; y < resolution; y++) {
        for (let x = 0; x < resolution; x++) {
            if (!at.find(-at.radius + (x + 0.5) * step, at.radius - (y + 0.5) * step)) continue;
            const i = Math.round(at.r), nearest = Math.round(at.theta), j = nearest < ntheta ? nearest : at.periodic ? 0 : ntheta - 1;
            to[y * resolution + x] = vertical ? from[(height - 1 - i) * width + j] : from[(height - 1 - j) * width + i];
        }
    }
    ctx.putImageData(output, 0, 0);
    return canvas;
}

/**
 * Dilate image (8-connectivity morphological dilation)
 * @param {HTMLCanvasElement} canvas - Input canvas (white lines on black background)
 * @param {number} iterations - Number of dilation iterations
 * @returns {HTMLCanvasElement} - Dilated canvas
 */
export function dilateImage(canvas, iterations = 1) {
    const width = canvas.width;
    const height = canvas.height;
    const ctx = canvas.getContext('2d');

    for (let iter = 0; iter < iterations; iter++) {
        const imageData = ctx.getImageData(0, 0, width, height);
        const pixels = imageData.data;
        const output = new Uint8ClampedArray(pixels);

        for (let y = 1; y < height - 1; y++) {
            for (let x = 1; x < width - 1; x++) {
                const idx = (y * width + x) * 4;

                // Check if current pixel is WHITE (contour line)
                if (pixels[idx] > 128) {
                    // Dilate white to 8 neighbors
                    for (let dy = -1; dy <= 1; dy++) {
                        for (let dx = -1; dx <= 1; dx++) {
                            const nIdx = ((y + dy) * width + (x + dx)) * 4;
                            output[nIdx] = 255;
                            output[nIdx + 1] = 255;
                            output[nIdx + 2] = 255;
                            output[nIdx + 3] = 255;
                        }
                    }
                }
            }
        }

        for (let i = 0; i < pixels.length; i++) {
            pixels[i] = output[i];
        }
        ctx.putImageData(imageData, 0, 0);
    }

    return canvas;
}

/**
 * Merge two images (overlay contour lines on boundary)
 * @param {HTMLCanvasElement} contourCanvas - Contour lines canvas (white lines on black/transparent background)
 * @param {HTMLCanvasElement} boundaryCanvas - Boundary image canvas (after transformation, black→transparent)
 * @returns {HTMLCanvasElement} - Merged canvas (white background, black contour and boundary lines)
 */
export function mergeImages(contourCanvas, boundaryCanvas) {
    const width = Math.max(contourCanvas.width, boundaryCanvas.width);
    const height = Math.max(contourCanvas.height, boundaryCanvas.height);

    const outputCanvas = document.createElement('canvas');
    outputCanvas.width = width;
    outputCanvas.height = height;
    const ctx = outputCanvas.getContext('2d');

    // Fill white background for final output
    ctx.fillStyle = 'white';
    ctx.fillRect(0, 0, width, height);

    // Get boundary image data
    const boundaryCtx = boundaryCanvas.getContext('2d');
    const boundaryData = boundaryCtx.getImageData(0, 0, boundaryCanvas.width, boundaryCanvas.height);
    const boundaryPixels = boundaryData.data;

    // Get contour image data
    const contourCtx = contourCanvas.getContext('2d');
    const contourData = contourCtx.getImageData(0, 0, contourCanvas.width, contourCanvas.height);
    const contourPixels = contourData.data;

    // Create output image with both images merged
    const outputData = ctx.createImageData(width, height);
    const outputPixels = outputData.data;

    // Initialize with white background
    for (let i = 0; i < outputPixels.length; i += 4) {
        outputPixels[i] = 255;
        outputPixels[i + 1] = 255;
        outputPixels[i + 2] = 255;
        outputPixels[i + 3] = 255;
    }

    for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
            const outIdx = (y * width + x) * 4;

            // Get corresponding boundary pixel (scale if needed)
            const boundaryX = Math.floor(x * boundaryCanvas.width / width);
            const boundaryY = Math.floor(y * boundaryCanvas.height / height);

            if (boundaryX < boundaryCanvas.width && boundaryY < boundaryCanvas.height) {
                const boundaryIdx = (boundaryY * boundaryCanvas.width + boundaryX) * 4;
                const boundaryAlpha = boundaryPixels[boundaryIdx + 3];

                // If boundary pixel is NOT transparent, draw it with original color
                if (boundaryAlpha > 128) {
                    outputPixels[outIdx] = boundaryPixels[boundaryIdx];
                    outputPixels[outIdx + 1] = boundaryPixels[boundaryIdx + 1];
                    outputPixels[outIdx + 2] = boundaryPixels[boundaryIdx + 2];
                    outputPixels[outIdx + 3] = 255;
                }
            }

            // Get corresponding contour pixel (scale if needed)
            const contourX = Math.floor(x * contourCanvas.width / width);
            const contourY = Math.floor(y * contourCanvas.height / height);

            if (contourX < contourCanvas.width && contourY < contourCanvas.height) {
                const contourIdx = (contourY * contourCanvas.width + contourX) * 4;
                const isWhite = contourPixels[contourIdx] > 128;

                if (isWhite) {
                    // Draw contour line as BLACK
                    outputPixels[outIdx] = 0;
                    outputPixels[outIdx + 1] = 0;
                    outputPixels[outIdx + 2] = 0;
                    outputPixels[outIdx + 3] = 255;
                }
            }
        }
    }

    ctx.putImageData(outputData, 0, 0);
    return outputCanvas;
}

/**
 * Load image to canvas
 * @param {string} url - Image URL
 * @returns {Promise<HTMLCanvasElement>} - Canvas with loaded image
 */
export async function loadImageToCanvas(url, signal = null) {
    const sourceUrl = signal ? await loadImageDataUrl(url, signal) : url;
    return new Promise((resolve, reject) => {
        const img = new Image();
        img.crossOrigin = 'Anonymous';

        img.onload = function() {
            const canvas = document.createElement('canvas');
            canvas.width = img.width;
            canvas.height = img.height;
            const ctx = canvas.getContext('2d');
            ctx.drawImage(img, 0, 0);
            resolve(canvas);
        };

        img.onerror = function() {
            reject(new Error(`Failed to load image: ${url}`));
        };

        img.src = sourceUrl;
    });
}

// Helper function to load an image and return a promise
export async function loadImage(url, signal = null) {
    if (signal?.aborted) throw createAbortError('Image load aborted');
    const response = await fetch(url, signal ? { signal } : undefined);
    if (!response.ok) throw new Error(`Failed to load image (HTTP ${response.status}): ${url}`);
    const blob = await response.blob();
    if (signal?.aborted) throw createAbortError('Image load aborted');

    const objectUrl = URL.createObjectURL(blob);
    try {
        return await new Promise((resolve, reject) => {
            const img = new Image();
            let settled = false;
            const cleanup = () => {
                img.onload = null;
                img.onerror = null;
                signal?.removeEventListener('abort', onAbort);
            };
            const onAbort = () => {
                if (settled) return;
                settled = true;
                img.src = '';
                cleanup();
                reject(createAbortError('Image decode aborted'));
            };
            img.onload = () => {
                if (settled) return;
                settled = true;
                cleanup();
                resolve(img);
            };
            img.onerror = () => {
                if (settled) return;
                settled = true;
                cleanup();
                reject(new Error('Failed to decode image: ' + url));
            };
            signal?.addEventListener('abort', onAbort, { once: true });
            img.src = objectUrl;
        });
    } finally {
        URL.revokeObjectURL(objectUrl);
    }
}

export async function loadImageDataUrl(url, signal = null) {
    if (signal?.aborted) throw createAbortError('Image load aborted');
    const response = await fetch(url, signal ? { signal } : undefined);
    if (!response.ok) throw new Error(`Failed to load image (HTTP ${response.status}): ${url}`);
    const blob = await response.blob();
    if (signal?.aborted) throw createAbortError('Image load aborted');
    return await new Promise((resolve, reject) => {
        const reader = new FileReader();
        const onAbort = () => {
            reader.abort();
            reject(createAbortError('Image conversion aborted'));
        };
        reader.onload = () => {
            signal?.removeEventListener('abort', onAbort);
            resolve(reader.result);
        };
        reader.onerror = () => {
            signal?.removeEventListener('abort', onAbort);
            reject(reader.error || new Error('Failed to convert image'));
        };
        signal?.addEventListener('abort', onAbort, { once: true });
        reader.readAsDataURL(blob);
    });
}
