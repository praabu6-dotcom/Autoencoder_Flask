import { describe, expect, it } from 'vitest';
import {
  assertCanonicalPixels,
  estimateIsLightBackground,
  findForegroundBoundingBox,
  hasVisibleSignal,
  invertPixels,
  normalizeToModelInput,
  resizeGrayscaleBilinear,
  rgbaToGrayscale,
  validateImageFile,
} from '../src/lib/imagePreprocessing';
import { IMAGE_SIZE, MAX_UPLOAD_BYTES, PIXEL_COUNT } from '../src/types';

describe('imagePreprocessing utilities', () => {
  it('validates supported image types and rejects invalid or oversized files', () => {
    expect(validateImageFile({ type: 'image/png', size: 1024, name: 'digit.png' }).valid).toBe(true);
    expect(validateImageFile({ type: 'image/jpeg', size: 5000, name: 'digit.jpg' }).valid).toBe(true);
    expect(validateImageFile({ type: '', size: 5000, name: 'digit.JPEG' }).valid).toBe(true);

    expect(validateImageFile({ type: 'image/gif', size: 1024, name: 'anim.gif' }).valid).toBe(false);
    expect(validateImageFile({ type: 'text/plain', size: 100, name: 'notes.txt' }).valid).toBe(false);
    expect(validateImageFile({ type: 'image/png', size: 0, name: 'empty.png' }).valid).toBe(false);
    expect(
      validateImageFile({ type: 'image/png', size: MAX_UPLOAD_BYTES + 1, name: 'huge.png' }).valid,
    ).toBe(false);
  });

  it('converts RGBA pixels to normalized grayscale with optional inversion', () => {
    // 2x1: pure white opaque, pure black opaque
    const rgba = new Uint8ClampedArray([
      255, 255, 255, 255,
      0, 0, 0, 255,
    ]);
    const normal = rgbaToGrayscale(rgba, 2, 1, { invert: false });
    expect(normal[0]).toBeCloseTo(1, 5);
    expect(normal[1]).toBeCloseTo(0, 5);

    const inverted = rgbaToGrayscale(rgba, 2, 1, { invert: true });
    expect(inverted[0]).toBeCloseTo(0, 5);
    expect(inverted[1]).toBeCloseTo(1, 5);
  });

  it('inverts normalized pixels without mutating the source array', () => {
    const src = new Float32Array([0, 0.25, 1]);
    const inv = invertPixels(src);
    expect(Array.from(src)).toEqual([0, 0.25, 1]);
    expect(inv[0]).toBeCloseTo(1, 6);
    expect(inv[1]).toBeCloseTo(0.75, 6);
    expect(inv[2]).toBeCloseTo(0, 6);
  });

  it('resizes grayscale arrays cleanly to target dimensions', () => {
    const src = new Float32Array(4 * 4).fill(0.8);
    const out = resizeGrayscaleBilinear(src, 4, 4, IMAGE_SIZE, IMAGE_SIZE);
    expect(out.length).toBe(PIXEL_COUNT);
    expect(out[0]).toBeCloseTo(0.8, 5);
    expect(out[PIXEL_COUNT - 1]).toBeCloseTo(0.8, 5);
  });

  it('detects foreground bounding box and centers digit into 28x28 canonical input', () => {
    // Put a bright 6x6 square in the top-left corner of a 20x20 image
    const src = new Float32Array(20 * 20);
    for (let y = 1; y < 7; y++) {
      for (let x = 1; x < 7; x++) {
        src[y * 20 + x] = 1.0;
      }
    }

    const bbox = findForegroundBoundingBox(src, 20, 20, 0.1);
    expect(bbox).toEqual({ minX: 1, minY: 1, maxX: 6, maxY: 6 });

    const normalized = normalizeToModelInput(src, 20, 20, {
      targetSize: IMAGE_SIZE,
      centerDigit: true,
      marginRatio: 0.14,
    });
    assertCanonicalPixels(normalized);
    expect(hasVisibleSignal(normalized)).toBe(true);

    // Center pixel should be bright after auto-centering
    const center = normalized[14 * IMAGE_SIZE + 14];
    expect(center).toBeGreaterThan(0.9);
    // Corners should remain dark background
    expect(normalized[0]).toBe(0);
    expect(normalized[PIXEL_COUNT - 1]).toBe(0);
  });

  it('falls back cleanly on blank images and detects light backgrounds', () => {
    const blank = new Float32Array(16 * 16);
    expect(findForegroundBoundingBox(blank, 16, 16)).toBeNull();
    const out = normalizeToModelInput(blank, 16, 16, { centerDigit: true });
    assertCanonicalPixels(out);
    expect(hasVisibleSignal(out)).toBe(false);

    const whiteBg = new Float32Array(16 * 16).fill(0.95);
    expect(estimateIsLightBackground(whiteBg, 16, 16)).toBe(true);
    expect(estimateIsLightBackground(blank, 16, 16)).toBe(false);
  });
});
