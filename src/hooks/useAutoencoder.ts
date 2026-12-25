import { useCallback, useEffect, useRef, useState } from 'react';
import {
  DEFAULT_NOISE_SIGMA,
  type InferenceStatus,
  type ModelStatus,
  type ReconstructionMetrics,
} from '../types';
import {
  getActiveBackend,
  loadAutoencoderModel,
  resetModelCache,
  runDenoisingInference,
} from '../lib/model';
import { addGaussianNoise, computeMse, computePsnr } from '../lib/noise';

export interface AutoencoderState {
  modelStatus: ModelStatus;
  modelError: string | null;
  backend: string;
  inferenceStatus: InferenceStatus;
  inferenceError: string | null;
  noisyPixels: Float32Array | null;
  reconstructedPixels: Float32Array | null;
  metrics: ReconstructionMetrics | null;
  noiseSigma: number;
  lastRunSigma: number | null;
  setNoiseSigma: (sigma: number) => void;
  runDenoise: (originalPixels: Float32Array, overrideNoisy?: Float32Array) => Promise<void>;
  regenerateNoise: (originalPixels: Float32Array) => Float32Array;
  clearResults: () => void;
  retryLoadModel: () => void;
}

export function useAutoencoder(): AutoencoderState {
  const [modelStatus, setModelStatus] = useState<ModelStatus>('loading');
  const [modelError, setModelError] = useState<string | null>(null);
  const [backend, setBackend] = useState<string>('loading');

  const [inferenceStatus, setInferenceStatus] = useState<InferenceStatus>('idle');
  const [inferenceError, setInferenceError] = useState<string | null>(null);

  const [noiseSigma, setNoiseSigma] = useState<number>(DEFAULT_NOISE_SIGMA);
  const [lastRunSigma, setLastRunSigma] = useState<number | null>(null);
  const [noisyPixels, setNoisyPixels] = useState<Float32Array | null>(null);
  const [reconstructedPixels, setReconstructedPixels] = useState<Float32Array | null>(null);
  const [metrics, setMetrics] = useState<ReconstructionMetrics | null>(null);

  // Guard against stale async predictions overwriting newer runs or cleared results
  const runIdRef = useRef(0);

  const initModel = useCallback(async () => {
    setModelStatus('loading');
    setModelError(null);
    try {
      await loadAutoencoderModel();
      setBackend(getActiveBackend());
      setModelStatus('ready');
    } catch (err) {
      setModelStatus('error');
      setModelError(err instanceof Error ? err.message : String(err));
    }
  }, []);

  useEffect(() => {
    void initModel();
  }, [initModel]);

  const retryLoadModel = useCallback(() => {
    resetModelCache();
    void initModel();
  }, [initModel]);

  const clearResults = useCallback(() => {
    runIdRef.current += 1;
    setNoisyPixels(null);
    setReconstructedPixels(null);
    setMetrics(null);
    setLastRunSigma(null);
    setInferenceError(null);
    setInferenceStatus('idle');
  }, []);

  const regenerateNoise = useCallback(
    (originalPixels: Float32Array): Float32Array => {
      const nextNoisy = addGaussianNoise(originalPixels, noiseSigma);
      setNoisyPixels(nextNoisy);
      setLastRunSigma(noiseSigma);
      return nextNoisy;
    },
    [noiseSigma],
  );

  const runDenoise = useCallback(
    async (originalPixels: Float32Array, overrideNoisy?: Float32Array) => {
      const currentRun = ++runIdRef.current;
      const noisy = overrideNoisy ?? addGaussianNoise(originalPixels, noiseSigma);

      // Persist the exact noisy tensor fed into the model so the UI matches inference 1:1
      setNoisyPixels(noisy);
      setLastRunSigma(noiseSigma);
      setInferenceError(null);
      setInferenceStatus('processing');

      if (modelStatus !== 'ready') {
        try {
          await loadAutoencoderModel();
          if (currentRun !== runIdRef.current) return;
          setBackend(getActiveBackend());
          setModelStatus('ready');
          setModelError(null);
        } catch (err) {
          if (currentRun !== runIdRef.current) return;
          const message = err instanceof Error ? err.message : String(err);
          setModelStatus('error');
          setModelError(message);
          setInferenceStatus('error');
          setInferenceError(message);
          return;
        }
      }

      try {
        const result = await runDenoisingInference(noisy);
        if (currentRun !== runIdRef.current) return;

        const noisyMse = computeMse(originalPixels, noisy);
        const reconstructedMse = computeMse(originalPixels, result.pixels);

        setReconstructedPixels(result.pixels);
        setBackend(result.backend);
        setMetrics({
          noisyMse,
          reconstructedMse,
          noisyPsnr: computePsnr(noisyMse),
          reconstructedPsnr: computePsnr(reconstructedMse),
          inferenceMs: result.inferenceMs,
          backend: result.backend,
        });
        setInferenceStatus('success');
      } catch (err) {
        if (currentRun !== runIdRef.current) return;
        setReconstructedPixels(null);
        setMetrics(null);
        setInferenceStatus('error');
        setInferenceError(
          err instanceof Error
            ? err.message
            : 'Inference failed unexpectedly. Please try again.',
        );
      }
    },
    [modelStatus, noiseSigma],
  );

  return {
    modelStatus,
    modelError,
    backend,
    inferenceStatus,
    inferenceError,
    noisyPixels,
    reconstructedPixels,
    metrics,
    noiseSigma,
    lastRunSigma,
    setNoiseSigma,
    runDenoise,
    regenerateNoise,
    clearResults,
    retryLoadModel,
  };
}
