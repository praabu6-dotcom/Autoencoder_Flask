import * as tf from '@tensorflow/tfjs';
import { DEFAULT_MODEL_URL, IMAGE_SIZE, PIXEL_COUNT } from '../types';
import { assertCanonicalPixels } from './imagePreprocessing';
import { clamp } from './noise';

export function getModelUrl(): string {
  const configured = import.meta.env.VITE_MODEL_URL;
  return typeof configured === 'string' && configured.trim().length > 0
    ? configured.trim()
    : DEFAULT_MODEL_URL;
}

let cachedModel: tf.LayersModel | null = null;
let loadPromise: Promise<tf.LayersModel> | null = null;
let activeBackend = 'unknown';

async function ensureBackend(): Promise<string> {
  try {
    await tf.ready();
    // Prefer WebGL for speed; fall back seamlessly to CPU if unavailable
    if (tf.getBackend() !== 'webgl') {
      try {
        await tf.setBackend('webgl');
      } catch {
        await tf.setBackend('cpu');
      }
    }
    activeBackend = tf.getBackend() || 'cpu';
  } catch {
    await tf.setBackend('cpu');
    await tf.ready();
    activeBackend = tf.getBackend() || 'cpu';
  }
  return activeBackend;
}

export function getActiveBackend(): string {
  return activeBackend;
}

/**
 * Load and cache the converted TensorFlow.js LayersModel.
 * Runs a lightweight shape check against the expected [null, 28, 28, 1] signature.
 */
export async function loadAutoencoderModel(url = getModelUrl()): Promise<tf.LayersModel> {
  if (cachedModel) return cachedModel;
  if (loadPromise) return loadPromise;

  loadPromise = (async () => {
    await ensureBackend();

    let model: tf.LayersModel;
    try {
      model = await tf.loadLayersModel(url);
    } catch (err) {
      const detail = err instanceof Error ? err.message : String(err);
      throw new Error(
        `Could not load the TensorFlow.js model from "${url}". Verify that model.json and its weight shard (.bin) exist in public/models/denoising-autoencoder/. (${detail})`,
      );
    }

    // Verify expected 28x28x1 input/output shapes without hard-failing on null batch dim
    const inputShape = model.inputs[0]?.shape;
    const outputShape = model.outputs[0]?.shape;
    if (
      !inputShape ||
      inputShape.length !== 4 ||
      inputShape[1] !== IMAGE_SIZE ||
      inputShape[2] !== IMAGE_SIZE ||
      inputShape[3] !== 1
    ) {
      model.dispose();
      throw new Error(
        `Unexpected model input shape: ${JSON.stringify(inputShape)}. Expected [null, 28, 28, 1].`,
      );
    }

    if (
      !outputShape ||
      outputShape.length !== 4 ||
      outputShape[1] !== IMAGE_SIZE ||
      outputShape[2] !== IMAGE_SIZE ||
      outputShape[3] !== 1
    ) {
      model.dispose();
      throw new Error(
        `Unexpected model output shape: ${JSON.stringify(outputShape)}. Expected [null, 28, 28, 1].`,
      );
    }

    // Warm up with a single zero tensor to avoid first-click shader compilation lag
    tf.tidy(() => {
      const warmup = tf.zeros([1, IMAGE_SIZE, IMAGE_SIZE, 1], 'float32');
      model.predict(warmup);
    });

    cachedModel = model;
    return model;
  })().catch((err) => {
    loadPromise = null;
    throw err;
  });

  return loadPromise;
}

export interface DenoisePrediction {
  pixels: Float32Array;
  inferenceMs: number;
  backend: string;
}

/**
 * Run real TensorFlow.js autoencoder inference on a canonical noisy 28x28 input.
 * No post-processing filter is applied — the returned pixels are the model's exact
 * output clamped to [0, 1].
 */
export async function runDenoisingInference(noisyPixels: Float32Array): Promise<DenoisePrediction> {
  assertCanonicalPixels(noisyPixels);
  const model = await loadAutoencoderModel();

  const start = performance.now();
  let inputTensor: tf.Tensor4D | null = null;
  let outputTensor: tf.Tensor | null = null;

  try {
    inputTensor = tf.tensor4d(noisyPixels, [1, IMAGE_SIZE, IMAGE_SIZE, 1], 'float32');
    const prediction = model.predict(inputTensor);
    if (Array.isArray(prediction)) {
      throw new Error('Expected a single output tensor from the autoencoder, received an array.');
    }
    outputTensor = prediction;

    const shape = outputTensor.shape;
    if (
      shape.length !== 4 ||
      shape[0] !== 1 ||
      shape[1] !== IMAGE_SIZE ||
      shape[2] !== IMAGE_SIZE ||
      shape[3] !== 1
    ) {
      throw new Error(
        `Model returned unexpected output shape ${JSON.stringify(shape)}. Expected [1, 28, 28, 1].`,
      );
    }

    const rawOutput = await outputTensor.data();
    if (rawOutput.length !== PIXEL_COUNT) {
      throw new Error(`Expected ${PIXEL_COUNT} output values, received ${rawOutput.length}.`);
    }

    const reconstructed = new Float32Array(PIXEL_COUNT);
    for (let i = 0; i < PIXEL_COUNT; i++) {
      reconstructed[i] = clamp(rawOutput[i], 0, 1);
    }

    const inferenceMs = Math.max(0, performance.now() - start);
    return {
      pixels: reconstructed,
      inferenceMs,
      backend: tf.getBackend() || activeBackend,
    };
  } finally {
    inputTensor?.dispose();
    outputTensor?.dispose();
  }
}

/** Dispose cached model (useful for cleanup/retry). */
export function resetModelCache(): void {
  if (cachedModel) {
    cachedModel.dispose();
    cachedModel = null;
  }
  loadPromise = null;
}
