import { IMAGE_SIZE, PIXEL_COUNT } from '../types';
import {
  assertCanonicalPixels,
  loadHtmlImage,
  normalizeToModelInput,
  rgbaToGrayscale,
} from './imagePreprocessing';
import { clamp } from './noise';

/**
 * Draw a canonical 28x28 normalized Float32Array onto a target HTMLCanvasElement
 * using exact grayscale values clamped to [0, 1].
 */
export function renderPixelsToCanvas(
  canvas: HTMLCanvasElement,
  pixels: Float32Array,
  size = IMAGE_SIZE,
): void {
  if (pixels.length !== size * size) {
    throw new Error(`Expected ${size * size} pixels for ${size}×${size} canvas, got ${pixels.length}.`);
  }

  if (canvas.width !== size) canvas.width = size;
  if (canvas.height !== size) canvas.height = size;

  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  const imageData = ctx.createImageData(size, size);
  const data = imageData.data;

  for (let i = 0; i < pixels.length; i++) {
    const byte = Math.round(clamp(pixels[i], 0, 1) * 255);
    const offset = i * 4;
    data[offset] = byte;
    data[offset + 1] = byte;
    data[offset + 2] = byte;
    data[offset + 3] = 255;
  }

  ctx.putImageData(imageData, 0, 0);
}

/**
 * Convert a 28x28 normalized Float32Array into a PNG data URL scaled cleanly with
 * nearest-neighbour rendering so individual pixels stay crisp when downloaded.
 */
export function pixelsToPngDataUrl(
  pixels: Float32Array,
  size = IMAGE_SIZE,
  scale = 1,
): string {
  const srcCanvas = document.createElement('canvas');
  renderPixelsToCanvas(srcCanvas, pixels, size);
  if (scale <= 1) {
    return srcCanvas.toDataURL('image/png');
  }

  const outCanvas = document.createElement('canvas');
  outCanvas.width = size * scale;
  outCanvas.height = size * scale;
  const ctx = outCanvas.getContext('2d');
  if (!ctx) return srcCanvas.toDataURL('image/png');
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(srcCanvas, 0, 0, outCanvas.width, outCanvas.height);
  return outCanvas.toDataURL('image/png');
}

/** Trigger a browser download of a canonical 28x28 grayscale image as a crisp PNG. */
export function downloadPixelsAsPng(pixels: Float32Array, filename: string, scale = 10): void {
  const dataUrl = pixelsToPngDataUrl(pixels, IMAGE_SIZE, scale);
  const link = document.createElement('a');
  link.href = dataUrl;
  link.download = filename.endsWith('.png') ? filename : `${filename}.png`;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
}

/**
 * Load a built-in 28x28 sample digit PNG from `public/samples/` and return its
 * exact normalized grayscale Float32Array in [0, 1].
 */
export async function loadSampleDigitPixels(src: string): Promise<Float32Array> {
  const img = await loadHtmlImage(src);
  const canvas = document.createElement('canvas');
  canvas.width = IMAGE_SIZE;
  canvas.height = IMAGE_SIZE;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) {
    throw new Error('Could not create canvas context to decode sample digit.');
  }

  ctx.fillStyle = '#000000';
  ctx.fillRect(0, 0, IMAGE_SIZE, IMAGE_SIZE);
  ctx.drawImage(img, 0, 0, IMAGE_SIZE, IMAGE_SIZE);
  const rgba = ctx.getImageData(0, 0, IMAGE_SIZE, IMAGE_SIZE).data;
  const pixels = rgbaToGrayscale(rgba, IMAGE_SIZE, IMAGE_SIZE, {
    invert: false,
    compositeBackground: 0,
  });
  assertCanonicalPixels(pixels);
  return pixels;
}

/**
 * Extract canonical 28x28 grayscale pixels from the high-resolution drawing pad canvas.
 * Downsamples cleanly while keeping white strokes on black background (MNIST convention).
 */
export function drawingCanvasToPixels(
  canvas: HTMLCanvasElement,
  centerDigit = false,
): Float32Array {
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) {
    return new Float32Array(PIXEL_COUNT);
  }

  const w = canvas.width;
  const h = canvas.height;
  const rgba = ctx.getImageData(0, 0, w, h).data;
  const gray = rgbaToGrayscale(rgba, w, h, {
    invert: false,
    compositeBackground: 0,
  });

  if (centerDigit) {
    const centered = normalizeToModelInput(gray, w, h, {
      targetSize: IMAGE_SIZE,
      centerDigit: true,
      marginRatio: 0.14,
    });
    assertCanonicalPixels(centered);
    return centered;
  }

  // Fast direct downsample for live 28x28 preview matching exact canvas composition
  const smallCanvas = document.createElement('canvas');
  smallCanvas.width = IMAGE_SIZE;
  smallCanvas.height = IMAGE_SIZE;
  const sCtx = smallCanvas.getContext('2d', { willReadFrequently: true });
  if (!sCtx) {
    return new Float32Array(PIXEL_COUNT);
  }
  sCtx.fillStyle = '#000000';
  sCtx.fillRect(0, 0, IMAGE_SIZE, IMAGE_SIZE);
  sCtx.imageSmoothingEnabled = true;
  sCtx.imageSmoothingQuality = 'high';
  sCtx.drawImage(canvas, 0, 0, IMAGE_SIZE, IMAGE_SIZE);

  const smallRgba = sCtx.getImageData(0, 0, IMAGE_SIZE, IMAGE_SIZE).data;
  const pixels = rgbaToGrayscale(smallRgba, IMAGE_SIZE, IMAGE_SIZE, {
    invert: false,
    compositeBackground: 0,
  });
  assertCanonicalPixels(pixels);
  return pixels;
}
