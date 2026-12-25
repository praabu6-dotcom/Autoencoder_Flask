export type InputSource = 'sample' | 'drawing' | 'upload';

export type ModelStatus = 'loading' | 'ready' | 'error';

export type InferenceStatus = 'idle' | 'processing' | 'success' | 'error';

export interface ReconstructionMetrics {
  /** Mean Squared Error between original and noisy input (0 to 1 scale). */
  noisyMse: number;
  /** Mean Squared Error between original and reconstructed output (0 to 1 scale). */
  reconstructedMse: number;
  /** Approximate PSNR in dB for noisy input vs original. */
  noisyPsnr: number;
  /** Approximate PSNR in dB for reconstructed output vs original. */
  reconstructedPsnr: number;
  /** Inference duration in milliseconds. */
  inferenceMs: number;
  /** Active TensorFlow.js backend name (e.g. 'webgl' or 'cpu'). */
  backend: string;
}

export interface UploadOptions {
  invert: boolean;
  centerDigit: boolean;
}

export interface SampleDigit {
  digit: number;
  label: string;
  src: string;
}

export const IMAGE_SIZE = 28;
export const PIXEL_COUNT = IMAGE_SIZE * IMAGE_SIZE;
export const DEFAULT_NOISE_SIGMA = 0.25;
export const MIN_NOISE_SIGMA = 0.0;
export const MAX_NOISE_SIGMA = 0.8;
export const MAX_UPLOAD_BYTES = 10 * 1024 * 1024; // 10 MB
export const ALLOWED_UPLOAD_TYPES = ['image/png', 'image/jpeg', 'image/jpg'] as const;
export const DEFAULT_MODEL_URL = '/models/denoising-autoencoder/model.json';

export const SAMPLE_DIGITS: readonly SampleDigit[] = Array.from({ length: 10 }, (_, digit) => ({
  digit,
  label: `Digit ${digit}`,
  src: `/samples/digit-${digit}.png`,
}));
