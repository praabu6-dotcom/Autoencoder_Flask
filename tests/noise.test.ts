import { describe, expect, it } from 'vitest';
import {
  addGaussianNoise,
  clamp,
  computeMse,
  computePsnr,
  createSeededRng,
  gaussianRandom,
} from '../src/lib/noise';
import { PIXEL_COUNT } from '../src/types';

describe('noise utilities', () => {
  it('clamps out-of-range and non-finite values cleanly', () => {
    expect(clamp(-0.5, 0, 1)).toBe(0);
    expect(clamp(1.7, 0, 1)).toBe(1);
    expect(clamp(0.42, 0, 1)).toBeCloseTo(0.42, 6);
    expect(clamp(Number.NaN, 0, 1)).toBe(0);
    expect(clamp(Number.POSITIVE_INFINITY, 0, 1)).toBe(0);
  });

  it('produces zero-mean Gaussian samples with expected variance', () => {
    const rng = createSeededRng(12345);
    const n = 5000;
    const sigma = 0.25;
    let sum = 0;
    let sqSum = 0;
    for (let i = 0; i < n; i++) {
      const s = gaussianRandom(0, sigma, rng);
      sum += s;
      sqSum += s * s;
    }
    const mean = sum / n;
    const std = Math.sqrt(sqSum / n - mean * mean);
    expect(Math.abs(mean)).toBeLessThan(0.02);
    expect(std).toBeGreaterThan(0.22);
    expect(std).toBeLessThan(0.28);
  });

  it('returns an unchanged copy when sigma is 0', () => {
    const clean = new Float32Array(PIXEL_COUNT).fill(0.5);
    const noisy = addGaussianNoise(clean, 0, 99);
    expect(noisy).not.toBe(clean);
    expect(Array.from(noisy)).toEqual(Array.from(clean));
  });

  it('does not mutate the input array and clamps every output pixel to [0, 1]', () => {
    const clean = new Float32Array(PIXEL_COUNT);
    for (let i = 0; i < PIXEL_COUNT; i++) {
      clean[i] = i % 2 === 0 ? 0.0 : 1.0;
    }
    const snapshot = new Float32Array(clean);
    const noisy = addGaussianNoise(clean, 0.8, 42);

    expect(Array.from(clean)).toEqual(Array.from(snapshot));
    for (let i = 0; i < noisy.length; i++) {
      expect(Number.isFinite(noisy[i])).toBe(true);
      expect(noisy[i]).toBeGreaterThanOrEqual(0);
      expect(noisy[i]).toBeLessThanOrEqual(1);
    }
  });

  it('produces deterministic output for identical seeds and different output for different seeds', () => {
    const clean = new Float32Array(PIXEL_COUNT).fill(0.5);
    const a = addGaussianNoise(clean, 0.25, 7);
    const b = addGaussianNoise(clean, 0.25, 7);
    const c = addGaussianNoise(clean, 0.25, 8);

    expect(Array.from(a)).toEqual(Array.from(b));
    expect(Array.from(a)).not.toEqual(Array.from(c));
  });

  it('computes MSE and PSNR accurately', () => {
    const a = new Float32Array([0, 0.5, 1]);
    const b = new Float32Array([0, 0.5, 1]);
    expect(computeMse(a, b)).toBe(0);
    expect(computePsnr(0)).toBe(99.9);

    const c = new Float32Array([0.1, 0.5, 0.9]);
    const mse = computeMse(a, c);
    expect(mse).toBeCloseTo((0.01 + 0 + 0.01) / 3, 6);
    expect(computePsnr(mse)).toBeGreaterThan(20);
  });
});
