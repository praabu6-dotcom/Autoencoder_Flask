import {
  ALLOWED_UPLOAD_TYPES,
  IMAGE_SIZE,
  MAX_UPLOAD_BYTES,
  PIXEL_COUNT,
  type UploadOptions,
} from '../types';
import { clamp } from './noise';

export interface FileValidationResult {
  valid: boolean;
  error?: string;
}

/** Validate uploaded file type and size before decoding. */
export function validateImageFile(file: { type: string; size: number; name?: string }): FileValidationResult {
  const mimeOk = ALLOWED_UPLOAD_TYPES.includes(file.type.toLowerCase() as (typeof ALLOWED_UPLOAD_TYPES)[number]);
  const extOk = file.name ? /\.(png|jpe?g)$/i.test(file.name) : false;

  if (!mimeOk && !extOk) {
    return {
      valid: false,
      error: 'Unsupported file type. Please upload a PNG, JPG, or JPEG image.',
    };
  }

  if (file.size <= 0) {
    return {
      valid: false,
      error: 'The selected file is empty. Please choose a valid image.',
    };
  }

  if (file.size > MAX_UPLOAD_BYTES) {
    const mb = (file.size / (1024 * 1024)).toFixed(1);
    return {
      valid: false,
      error: `Image is too large (${mb} MB). Maximum allowed size is 10 MB.`,
    };
  }

  return { valid: true };
}

/**
 * Convert raw RGBA pixel bytes (0-255) into normalized grayscale floats in [0, 1].
 * Transparent pixels are composited against white before inversion or black otherwise,
 * matching standard image viewers when a PNG carries alpha.
 */
export function rgbaToGrayscale(
  rgba: Uint8ClampedArray | number[],
  width: number,
  height: number,
  options: { invert?: boolean; compositeBackground?: number } = {},
): Float32Array {
  const count = width * height;
  if (rgba.length < count * 4) {
    throw new Error(`RGBA buffer too short: expected ${count * 4} bytes, got ${rgba.length}.`);
  }

  const invert = Boolean(options.invert);
  // Default background for transparent PNGs: 255 (white) if inverting, 0 (black) otherwise.
  const bg = options.compositeBackground ?? (invert ? 255 : 0);
  const out = new Float32Array(count);

  for (let i = 0; i < count; i++) {
    const offset = i * 4;
    const alpha = clamp(rgba[offset + 3] / 255, 0, 1);
    const r = rgba[offset] * alpha + bg * (1 - alpha);
    const g = rgba[offset + 1] * alpha + bg * (1 - alpha);
    const b = rgba[offset + 2] * alpha + bg * (1 - alpha);
    // ITU-R BT.709 perceptual luminance weighting
    const lum = (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255;
    out[i] = clamp(invert ? 1 - lum : lum, 0, 1);
  }

  return out;
}

/**
 * Invert normalized grayscale pixels in place into a new Float32Array.
 */
export function invertPixels(pixels: Float32Array): Float32Array {
  const out = new Float32Array(pixels.length);
  for (let i = 0; i < pixels.length; i++) {
    out[i] = clamp(1 - clamp(pixels[i], 0, 1), 0, 1);
  }
  return out;
}

/**
 * Bilinearly resize a single-channel grayscale image to (dstW x dstH).
 * Used by pure unit-tested preprocessing and Node-friendly pipelines.
 */
export function resizeGrayscaleBilinear(
  src: Float32Array,
  srcW: number,
  srcH: number,
  dstW: number,
  dstH: number,
): Float32Array {
  if (srcW <= 0 || srcH <= 0 || dstW <= 0 || dstH <= 0) {
    throw new Error('Image dimensions must be positive.');
  }
  if (srcW === dstW && srcH === dstH) {
    return new Float32Array(src);
  }

  const out = new Float32Array(dstW * dstH);
  const scaleX = srcW / dstW;
  const scaleY = srcH / dstH;

  for (let y = 0; y < dstH; y++) {
    const sy = (y + 0.5) * scaleY - 0.5;
    const y0 = clamp(Math.floor(sy), 0, srcH - 1);
    const y1 = Math.min(y0 + 1, srcH - 1);
    const fy = clamp(sy - y0, 0, 1);

    for (let x = 0; x < dstW; x++) {
      const sx = (x + 0.5) * scaleX - 0.5;
      const x0 = clamp(Math.floor(sx), 0, srcW - 1);
      const x1 = Math.min(x0 + 1, srcW - 1);
      const fx = clamp(sx - x0, 0, 1);

      const top = src[y0 * srcW + x0] * (1 - fx) + src[y0 * srcW + x1] * fx;
      const bot = src[y1 * srcW + x0] * (1 - fx) + src[y1 * srcW + x1] * fx;
      out[y * dstW + x] = clamp(top * (1 - fy) + bot * fy, 0, 1);
    }
  }

  return out;
}

export interface BoundingBox {
  minX: number;
  minY: number;
  maxX: number;
  maxY: number;
}

/**
 * Find the tight bounding box around non-background pixels above `threshold`.
 * Returns null if the image is blank/nearly blank.
 */
export function findForegroundBoundingBox(
  pixels: Float32Array,
  width: number,
  height: number,
  threshold = 0.08,
): BoundingBox | null {
  let minX = width;
  let minY = height;
  let maxX = -1;
  let maxY = -1;

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      if (pixels[y * width + x] > threshold) {
        if (x < minX) minX = x;
        if (y < minY) minY = y;
        if (x > maxX) maxX = x;
        if (y > maxY) maxY = y;
      }
    }
  }

  if (maxX < minX || maxY < minY) {
    return null;
  }

  return { minX, minY, maxX, maxY };
}

/**
 * Fit a grayscale image into a square canvas of `targetSize x targetSize`
 * without distorting aspect ratio, centering the content on a black (0) background.
 *
 * When `centerDigit` is enabled, the non-background bounding box is detected and
 * placed inside a padded inner box (similar to MNIST's 20x20-in-28x28 layout).
 * If no clear foreground exists, it falls back cleanly to plain aspect-ratio contain.
 */
export function normalizeToModelInput(
  src: Float32Array,
  srcW: number,
  srcH: number,
  options: { targetSize?: number; centerDigit?: boolean; marginRatio?: number } = {},
): Float32Array {
  const targetSize = options.targetSize ?? IMAGE_SIZE;
  const centerDigit = options.centerDigit ?? false;
  const marginRatio = options.marginRatio ?? 0.14;

  let cropX = 0;
  let cropY = 0;
  let cropW = srcW;
  let cropH = srcH;
  let innerSize = targetSize;

  if (centerDigit) {
    const bbox = findForegroundBoundingBox(src, srcW, srcH, 0.1);
    if (bbox) {
      const boxW = bbox.maxX - bbox.minX + 1;
      const boxH = bbox.maxY - bbox.minY + 1;
      // Avoid zooming in excessively on tiny 1px noise specs
      if (boxW >= 2 && boxH >= 2) {
        cropX = bbox.minX;
        cropY = bbox.minY;
        cropW = boxW;
        cropH = boxH;
        innerSize = Math.max(4, Math.round(targetSize * (1 - marginRatio * 2)));
      }
    }
  }

  // Extract cropped region
  const cropped = new Float32Array(cropW * cropH);
  for (let y = 0; y < cropH; y++) {
    for (let x = 0; x < cropW; x++) {
      cropped[y * cropW + x] = clamp(src[(cropY + y) * srcW + (cropX + x)], 0, 1);
    }
  }

  // Preserve aspect ratio while fitting inside innerSize x innerSize
  const scale = innerSize / Math.max(cropW, cropH);
  const fitW = Math.max(1, Math.min(innerSize, Math.round(cropW * scale)));
  const fitH = Math.max(1, Math.min(innerSize, Math.round(cropH * scale)));

  const resized = resizeGrayscaleBilinear(cropped, cropW, cropH, fitW, fitH);
  const out = new Float32Array(targetSize * targetSize);

  const offsetX = Math.floor((targetSize - fitW) / 2);
  const offsetY = Math.floor((targetSize - fitH) / 2);

  for (let y = 0; y < fitH; y++) {
    for (let x = 0; x < fitW; x++) {
      out[(offsetY + y) * targetSize + (offsetX + x)] = clamp(resized[y * fitW + x], 0, 1);
    }
  }

  return out;
}

/** Heuristic to suggest inverting bright-background uploaded images (e.g. dark ink on paper). */
export function estimateIsLightBackground(pixels: Float32Array, width: number, height: number): boolean {
  let borderSum = 0;
  let borderCount = 0;
  for (let x = 0; x < width; x++) {
    borderSum += pixels[x] + pixels[(height - 1) * width + x];
    borderCount += 2;
  }
  for (let y = 1; y < height - 1; y++) {
    borderSum += pixels[y * width] + pixels[y * width + (width - 1)];
    borderCount += 2;
  }
  const avgBorder = borderCount > 0 ? borderSum / borderCount : 0;
  return avgBorder > 0.6;
}

/** Assert that a pixel array is valid canonical 28x28 model input in [0, 1]. */
export function assertCanonicalPixels(pixels: Float32Array): void {
  if (pixels.length !== PIXEL_COUNT) {
    throw new Error(`Expected ${PIXEL_COUNT} pixels (28×28), received ${pixels.length}.`);
  }
  for (let i = 0; i < pixels.length; i++) {
    if (!Number.isFinite(pixels[i])) {
      throw new Error(`Pixel at index ${i} is not finite (${pixels[i]}).`);
    }
  }
}

/** Check whether a pixel array contains any meaningful drawn foreground signal. */
export function hasVisibleSignal(pixels: Float32Array, threshold = 0.03): boolean {
  for (let i = 0; i < pixels.length; i++) {
    if (pixels[i] > threshold) return true;
  }
  return false;
}

/** Decode an image File into an HTMLImageElement using browser APIs. */
export function loadHtmlImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error('Could not decode the image file. It may be corrupted or unsupported.'));
    img.src = src;
  });
}

/**
 * Preprocess an already-decoded HTMLImageElement entirely in the browser into
 * a canonical 28x28 Float32Array in [0, 1].
 */
export function preprocessImageElement(
  img: HTMLImageElement,
  options: UploadOptions,
): Float32Array {
  const maxWorkDim = 256;
  const naturalW = img.naturalWidth || img.width;
  const naturalH = img.naturalHeight || img.height;
  if (!naturalW || !naturalH) {
    throw new Error('Image has invalid dimensions (0×0).');
  }

  // Downscale very large photos cleanly before pixel-level bounding-box analysis
  const workScale = Math.min(1, maxWorkDim / Math.max(naturalW, naturalH));
  const workW = Math.max(1, Math.round(naturalW * workScale));
  const workH = Math.max(1, Math.round(naturalH * workScale));

  const workCanvas = document.createElement('canvas');
  workCanvas.width = workW;
  workCanvas.height = workH;
  const ctx = workCanvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) {
    throw new Error('Unable to initialize 2D canvas context for image preprocessing.');
  }

  // Composite transparent regions against white when inverting (dark digit on transparent),
  // otherwise black (white digit on transparent).
  ctx.fillStyle = options.invert ? '#ffffff' : '#000000';
  ctx.fillRect(0, 0, workW, workH);
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(img, 0, 0, workW, workH);

  const imageData = ctx.getImageData(0, 0, workW, workH);
  const gray = rgbaToGrayscale(imageData.data, workW, workH, {
    invert: options.invert,
    compositeBackground: options.invert ? 255 : 0,
  });

  const normalized = normalizeToModelInput(gray, workW, workH, {
    targetSize: IMAGE_SIZE,
    centerDigit: options.centerDigit,
    marginRatio: 0.14,
  });
  assertCanonicalPixels(normalized);
  return normalized;
}
