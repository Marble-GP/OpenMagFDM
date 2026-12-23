// Image loading and filters for plot backgrounds.
import { createAbortError } from '../core/abort.js';
import { AppState } from '../core/state.js';

// Helper: Convert black pixels in image to transparent
export async function makeBlackTransparent(url, threshold = 30, signal = null) {
    const sourceUrl = signal ? await loadImageDataUrl(url, signal) : url;
    return new Promise((resolve, reject) => {
        const img = new Image();
        img.crossOrigin = 'Anonymous';

        img.onload = function() {
            const canvas = document.createElement('canvas');
            canvas.width = img.width;
            canvas.height = img.height;
            const ctx = canvas.getContext('2d');

            // Draw image
            ctx.drawImage(img, 0, 0);

            // Get pixel data
            const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);
            const pixels = imageData.data;

            // Convert black pixels (RGB values below threshold) to transparent
            for (let i = 0; i < pixels.length; i += 4) {
                const r = pixels[i];
                const g = pixels[i + 1];
                const b = pixels[i + 2];

                // If RGB sum is below threshold, make transparent
                if (r + g + b <= threshold * 3) {
                    pixels[i + 3] = 0;  // Set alpha channel to 0 (transparent)
                }
            }

            // Put modified pixel data back
            ctx.putImageData(imageData, 0, 0);

            // Return as Data URL
            resolve(canvas.toDataURL('image/png'));
        };

        img.onerror = function() {
            reject(new Error('Failed to load boundary image for transparency conversion'));
        };

        img.src = sourceUrl;
    });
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
 * Transform polar coordinate image to cartesian
 * @param {HTMLCanvasElement} polarCanvas - Canvas with polar image (image coordinate: y-down)
 * @param {object} conditions - Analysis conditions
 * @param {boolean} fullModel - If true, expand to full model
 * @param {boolean} preserveColors - If true, preserve original colors (for boundary images); if false, convert black to transparent (for contour lines)
 * @returns {HTMLCanvasElement} - Canvas with cartesian image (image coordinate: y-down, black→transparent)
 */
export function transformPolarImageToCartesian(polarCanvas, conditions, fullModel = false, preserveColors = false) {
    const r_i = conditions.polar?.r_start || conditions.r_i || 0;
    const r_o = conditions.polar?.r_end || conditions.r_o || 1;
    const thetaRange = conditions.polar?.theta_range || conditions.theta_range || 0;
    const r_orientation = conditions.polar?.r_orientation || 'horizontal';

    const polarWidth = polarCanvas.width;
    const polarHeight = polarCanvas.height;

    // Determine nr and ntheta based on r_orientation
    // r_orientation: 'horizontal' means r is horizontal (cols), theta is vertical (rows)
    // r_orientation: 'vertical' means r is vertical (rows), theta is horizontal (cols)
    let nr, ntheta;
    if (r_orientation === 'horizontal') {
        nr = polarWidth;
        ntheta = polarHeight;
    } else {
        nr = polarHeight;
        ntheta = polarWidth;
    }

    // Determine repetitions for full model
    const N = fullModel ? AppState.polarFullModelMultiplier : 1;

    // Create output canvas
    const resolution = Math.max(polarWidth, polarHeight) * 2;
    const outputCanvas = document.createElement('canvas');
    outputCanvas.width = resolution;
    outputCanvas.height = resolution;
    const ctx = outputCanvas.getContext('2d');

    // Fill black background (will be converted to transparent)
    ctx.fillStyle = 'black';
    ctx.fillRect(0, 0, resolution, resolution);

    // Get polar image data
    const polarCtx = polarCanvas.getContext('2d');
    const polarImageData = polarCtx.getImageData(0, 0, polarWidth, polarHeight);
    const polarPixels = polarImageData.data;

    // Create output image data
    const outputImageData = ctx.createImageData(resolution, resolution);
    const outputPixels = outputImageData.data;

    // Initialize with black (transparent background)
    for (let i = 0; i < outputPixels.length; i += 4) {
        outputPixels[i] = 0;
        outputPixels[i + 1] = 0;
        outputPixels[i + 2] = 0;
        outputPixels[i + 3] = 255;
    }

    // Transform: for each output pixel, find corresponding polar pixel
    const centerX = resolution / 2;
    const centerY = resolution / 2;
    const scale = resolution / (2 * r_o);

    for (let y = 0; y < resolution; y++) {
        for (let x = 0; x < resolution; x++) {
            // Convert image coordinate (y-down) to physical coordinate (y-up)
            // Image: y=0 is top, y=resolution is bottom
            // Physical: py>0 is up, py<0 is down
            const px = (x - centerX) / scale;
            const py = (centerY - y) / scale;  // Y-axis flip: image y-down → physical y-up

            // Convert to polar
            const r = Math.sqrt(px * px + py * py);
            let theta = Math.atan2(py, px);
            if (theta < 0) theta += 2 * Math.PI;

            // Check if within valid range
            if (r < r_i || r > r_o) {
                // Outside domain - keep black (transparent)
                continue;
            }

            // Map theta to sector for full model
            if (fullModel) {
                const sectorAngle = 2 * Math.PI / N;
                theta = theta % sectorAngle;
            } else {
                if (theta > thetaRange) {
                    // Outside sector - keep black (transparent)
                    continue;
                }
            }

            // Calculate fractional indices for r and theta
            const r_frac = (r - r_i) / (r_o - r_i) * (nr - 1);
            const theta_frac = theta / thetaRange * (ntheta - 1);

            // Map to polar image coordinates based on r_orientation
            let polarX, polarY;
            if (r_orientation === 'horizontal') {
                // r is horizontal (x), theta is vertical (y)
                polarX = Math.floor(r_frac);
                polarY = Math.floor(theta_frac);
            } else {
                // r is vertical (y), theta is horizontal (x)
                polarX = Math.floor(theta_frac);
                polarY = Math.floor(r_frac);
            }

            if (polarX >= 0 && polarX < polarWidth && polarY >= 0 && polarY < polarHeight) {
                const polarIdx = (polarY * polarWidth + polarX) * 4;
                const outIdx = (y * resolution + x) * 4;

                outputPixels[outIdx] = polarPixels[polarIdx];
                outputPixels[outIdx + 1] = polarPixels[polarIdx + 1];
                outputPixels[outIdx + 2] = polarPixels[polarIdx + 2];
                outputPixels[outIdx + 3] = polarPixels[polarIdx + 3];
            }
        }
    }

    ctx.putImageData(outputImageData, 0, 0);

    // Convert black pixels to transparent (preserve colors if requested)
    const finalImageData = ctx.getImageData(0, 0, resolution, resolution);
    const finalPixels = finalImageData.data;
    const threshold = 30;  // Black threshold

    if (preserveColors) {
        // For boundary images: preserve original colors, only make black transparent
        for (let i = 0; i < finalPixels.length; i += 4) {
            const r = finalPixels[i];
            const g = finalPixels[i + 1];
            const b = finalPixels[i + 2];

            // If RGB sum is below threshold (black background), make transparent
            if (r + g + b <= threshold * 3) {
                finalPixels[i + 3] = 0;  // Set alpha to transparent
            }
            // Otherwise keep original color and alpha
        }
    } else {
        // For contour lines: convert all black to transparent
        for (let i = 0; i < finalPixels.length; i += 4) {
            const r = finalPixels[i];
            const g = finalPixels[i + 1];
            const b = finalPixels[i + 2];

            // If RGB sum is below threshold, make transparent
            if (r + g + b <= threshold * 3) {
                finalPixels[i + 3] = 0;  // Set alpha to transparent
            }
        }
    }

    ctx.putImageData(finalImageData, 0, 0);
    return outputCanvas;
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
