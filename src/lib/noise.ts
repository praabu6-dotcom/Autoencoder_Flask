/**
 * Gaussian noise utilities using the Box-Muller transform.
 *
 * All functions leave input arrays untouched and clamp outputs strictly to [0, 1].
 */

/** Clamp a numeric value into [min, max]. Non-finite values map to min. */
export function clamp(value: number, min = 0, max = 1): number {
  if (!Number.isFinite(value)) return min;
  if (value < min) return min;
  if (value > max) return max;
  return value;
}

/**
 * Deterministic mulberry32 PRNG returning values in [0, 1).
 * Used when reproducible noise is requested (for testing or comparisons).
 */
export function createSeededRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Sample a single value from N(mean, sigma^2) using the Box-Muller transform.
 */
export function gaussianRandom(
  mean = 0,
  sigma = 1,
  rng: () => number = Math.random,
): number {
  if (sigma <= 0) return mean;
  // Avoid log(0) by forcing u1 strictly inside (0, 1].
  let u1 = rng();
  while (u1 <= Number.EPSILON) {
    u1 = rng();
  }
  const u2 = rng();
  const z0 = Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
  return mean + z0 * sigma;
}

/**
 * Add zero-mean Gaussian noise with standard deviation `sigma` to a normalized
 * grayscale image array, clamping each output pixel to [0, 1].
 *
 * Returns a brand-new Float32Array; the input array is never mutated.
 */
export function addGaussianNoise(
  pixels: Float32Array,
  sigma: number,
  seed?: number,
): Float32Array {
  const safeSigma = clamp(sigma, 0, 2);
  const rng = seed !== undefined ? createSeededRng(seed) : Math.random;
  const output = new Float32Array(pixels.length);

  for (let i = 0; i < pixels.length; i++) {
    const clean = clamp(pixels[i], 0, 1);
    const noise = safeSigma === 0 ? 0 : gaussianRandom(0, safeSigma, rng);
    output[i] = clamp(clean + noise, 0, 1);
  }

  return output;
}

/** Compute Mean Squared Error between two equally sized pixel arrays. */
export function computeMse(a: Float32Array, b: Float32Array): number {
  if (a.length !== b.length || a.length === 0) {
    throw new Error(`Cannot compute MSE for arrays of length ${a.length} and ${b.length}.`);
  }
  let sum = 0;
  for (let i = 0; i < a.length; i++) {
    const diff = clamp(a[i], 0, 1) - clamp(b[i], 0, 1);
    sum += diff * diff;
  }
  return sum / a.length;
}

/** Compute PSNR (in dB) for normalized [0, 1] images; caps at 99.9 dB for MSE = 0. */
export function computePsnr(mse: number): number {
  if (!Number.isFinite(mse) || mse <= 1e-10) return 99.9;
  return 10 * Math.log10(1.0 / mse);
}
